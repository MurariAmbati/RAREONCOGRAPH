"""
Explainable surrogate models for GNN interpretation.

Trains interpretable models (decision trees, rule lists, linear) to
mimic a complex GNN, then extracts human-readable rules, decision
paths, and fidelity measurements.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier, export_text

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class FidelityReport:
    """Fidelity between a surrogate and the reference GNN."""
    agreement_rate: float = 0.0
    disagreement_indices: list[int] = field(default_factory=list)
    surrogate_accuracy_vs_labels: float = 0.0
    gnn_accuracy_vs_labels: float = 0.0
    fidelity_per_class: dict[int, float] = field(default_factory=dict)


@dataclass
class ExtractedRule:
    """A single interpretable rule extracted from a surrogate."""
    condition: str
    prediction: int
    confidence: float = 0.0
    support: int = 0
    feature_indices: list[int] = field(default_factory=list)


@dataclass
class SurrogateResult:
    """Outcome of surrogate training."""
    surrogate: Any = None
    surrogate_type: str = ""
    fidelity: FidelityReport = field(default_factory=FidelityReport)
    rules: list[ExtractedRule] = field(default_factory=list)
    feature_importances: dict[int, float] = field(default_factory=dict)


@dataclass
class ComparisonEntry:
    """One row of a multi-surrogate comparison table."""
    surrogate_type: str = ""
    fidelity_agreement: float = 0.0
    accuracy_vs_labels: float = 0.0
    n_rules: int = 0
    complexity: float = 0.0  # e.g. tree depth, n_features in linear


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_gnn_predictions(gnn: nn.Module, x: torch.Tensor) -> np.ndarray:
    """Get hard predictions from the GNN on input *x*."""
    gnn.eval()
    with torch.no_grad():
        logits = gnn(x)
        preds = logits.argmax(dim=-1).cpu().numpy()
    return preds


class _RuleListClassifier:
    """Minimal ordered-rule-list classifier built from a fitted decision tree.

    This is a lightweight implementation: we extract rules from a shallow
    decision tree and evaluate them in order.
    """

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 10) -> None:
        self._tree = DecisionTreeClassifier(
            max_depth=max_depth, min_samples_leaf=min_samples_leaf
        )
        self.rules: list[dict[str, Any]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_RuleListClassifier":
        self._tree.fit(X, y)
        self.rules = self._extract(self._tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._tree.predict(X)

    # ------------------------------------------------------------------

    @staticmethod
    def _extract(tree: DecisionTreeClassifier) -> list[dict[str, Any]]:
        """Walk the fitted tree and produce ordered rules."""
        t = tree.tree_
        rules: list[dict[str, Any]] = []

        def _recurse(node: int, conditions: list[str], feat_ids: list[int]) -> None:
            if t.children_left[node] == t.children_right[node]:
                # leaf
                cls = int(np.argmax(t.value[node][0]))
                support = int(t.n_node_samples[node])
                total = t.value[node][0].sum()
                confidence = float(t.value[node][0][cls] / total) if total else 0.0
                rules.append({
                    "condition": " AND ".join(conditions) if conditions else "TRUE",
                    "prediction": cls,
                    "confidence": confidence,
                    "support": support,
                    "feature_indices": list(set(feat_ids)),
                })
                return

            feat = t.feature[node]
            thresh = t.threshold[node]
            left_cond = f"x[{feat}] <= {thresh:.4f}"
            right_cond = f"x[{feat}] > {thresh:.4f}"

            _recurse(t.children_left[node], conditions + [left_cond], feat_ids + [feat])
            _recurse(t.children_right[node], conditions + [right_cond], feat_ids + [feat])

        _recurse(0, [], [])
        return rules


# ---------------------------------------------------------------------------
# ExplainableSurrogate
# ---------------------------------------------------------------------------

class ExplainableSurrogate:
    """Train interpretable surrogates that mimic a complex GNN.

    Parameters
    ----------
    max_tree_depth : int
        Maximum depth for decision-tree / rule-list surrogates.
    min_samples_leaf : int
        Minimum samples per leaf for tree surrogates.
    feature_names : list[str], optional
        Human-readable feature names for rule extraction.
    """

    SUPPORTED_TYPES = ("decision_tree", "rule_list", "linear")

    def __init__(
        self,
        max_tree_depth: int = 8,
        min_samples_leaf: int = 5,
        feature_names: Optional[list[str]] = None,
    ) -> None:
        self.max_tree_depth = max_tree_depth
        self.min_samples_leaf = min_samples_leaf
        self.feature_names = feature_names

    # -- train surrogate ---------------------------------------------------

    def train_surrogate(
        self,
        gnn: nn.Module,
        data: dict[str, torch.Tensor],
        surrogate_type: str = "decision_tree",
    ) -> SurrogateResult:
        """Train an interpretable surrogate to mimic *gnn*.

        Parameters
        ----------
        gnn : nn.Module
            The complex model to approximate.
        data : dict
            Must contain ``"x"`` (features) and ``"y"`` (true labels).
        surrogate_type : str
            One of ``"decision_tree"``, ``"rule_list"``, ``"linear"``.
        """
        if surrogate_type not in self.SUPPORTED_TYPES:
            raise RareOncoGraphError(
                f"Unsupported surrogate type: {surrogate_type}. "
                f"Choose from {self.SUPPORTED_TYPES}"
            )

        x_np = data["x"].cpu().numpy()
        y_true = data["y"].cpu().numpy()
        gnn_preds = _get_gnn_predictions(gnn, data["x"])

        result = SurrogateResult(surrogate_type=surrogate_type)

        if surrogate_type == "decision_tree":
            clf = DecisionTreeClassifier(
                max_depth=self.max_tree_depth,
                min_samples_leaf=self.min_samples_leaf,
            )
            clf.fit(x_np, gnn_preds)
            result.surrogate = clf
            result.feature_importances = {
                i: float(v) for i, v in enumerate(clf.feature_importances_) if v > 0
            }

        elif surrogate_type == "rule_list":
            clf = _RuleListClassifier(
                max_depth=min(self.max_tree_depth, 5),
                min_samples_leaf=self.min_samples_leaf,
            )
            clf.fit(x_np, gnn_preds)
            result.surrogate = clf

        elif surrogate_type == "linear":
            clf = LogisticRegression(max_iter=1000, multi_class="multinomial")
            clf.fit(x_np, gnn_preds)
            result.surrogate = clf
            # feature importance = mean |coeff| per feature across classes
            coefs = np.abs(clf.coef_)
            mean_imp = coefs.mean(axis=0) if coefs.ndim > 1 else coefs.flatten()
            result.feature_importances = {
                i: float(v) for i, v in enumerate(mean_imp) if v > 0
            }

        # measure fidelity
        result.fidelity = self.measure_fidelity(result.surrogate, gnn, data)

        # extract rules
        result.rules = self.extract_rules(result.surrogate, surrogate_type)

        logger.info(
            "Surrogate '%s' trained – fidelity=%.4f  rules=%d",
            surrogate_type, result.fidelity.agreement_rate, len(result.rules),
        )
        return result

    # -- fidelity measurement ----------------------------------------------

    def measure_fidelity(
        self,
        surrogate: Any,
        gnn: nn.Module,
        data: dict[str, torch.Tensor],
    ) -> FidelityReport:
        """Measure agreement between surrogate and GNN predictions."""
        x_np = data["x"].cpu().numpy()
        y_true = data["y"].cpu().numpy()
        gnn_preds = _get_gnn_predictions(gnn, data["x"])
        surr_preds = surrogate.predict(x_np)

        agreement = (surr_preds == gnn_preds).astype(float)
        report = FidelityReport(
            agreement_rate=float(agreement.mean()),
            disagreement_indices=[int(i) for i in np.where(~agreement.astype(bool))[0]],
            surrogate_accuracy_vs_labels=float(accuracy_score(y_true, surr_preds)),
            gnn_accuracy_vs_labels=float(accuracy_score(y_true, gnn_preds)),
        )

        # fidelity per class
        classes = np.unique(gnn_preds)
        for cls in classes:
            mask = gnn_preds == cls
            if mask.sum() > 0:
                report.fidelity_per_class[int(cls)] = float(
                    (surr_preds[mask] == gnn_preds[mask]).mean()
                )

        return report

    # -- rule extraction ---------------------------------------------------

    def extract_rules(
        self,
        surrogate: Any,
        surrogate_type: str = "decision_tree",
    ) -> list[ExtractedRule]:
        """Extract human-readable rules from a fitted surrogate."""
        rules: list[ExtractedRule] = []

        if surrogate_type == "decision_tree" and isinstance(surrogate, DecisionTreeClassifier):
            tree = surrogate.tree_
            self._walk_tree(tree, 0, [], [], rules)

        elif surrogate_type == "rule_list" and isinstance(surrogate, _RuleListClassifier):
            for r in surrogate.rules:
                cond = self._rename_features(r["condition"])
                rules.append(ExtractedRule(
                    condition=cond,
                    prediction=r["prediction"],
                    confidence=r["confidence"],
                    support=r["support"],
                    feature_indices=r["feature_indices"],
                ))

        elif surrogate_type == "linear" and isinstance(surrogate, LogisticRegression):
            coefs = surrogate.coef_
            intercepts = surrogate.intercept_
            for cls_idx in range(coefs.shape[0]):
                top_feats = np.argsort(np.abs(coefs[cls_idx]))[::-1][:5]
                parts: list[str] = []
                for fi in top_feats:
                    fname = self.feature_names[fi] if self.feature_names and fi < len(self.feature_names) else f"x[{fi}]"
                    parts.append(f"{coefs[cls_idx, fi]:+.4f}*{fname}")
                cond = " + ".join(parts) + f" + {intercepts[cls_idx]:+.4f} > 0"
                rules.append(ExtractedRule(
                    condition=cond,
                    prediction=int(cls_idx),
                    confidence=1.0,
                    support=0,
                    feature_indices=[int(f) for f in top_feats],
                ))

        return rules

    # -- decision path ----------------------------------------------------

    def generate_decision_path(
        self,
        surrogate: Any,
        sample: np.ndarray,
    ) -> list[str]:
        """Generate the decision path for a single sample.

        Returns a list of human-readable condition strings from root to leaf.
        """
        if isinstance(surrogate, DecisionTreeClassifier):
            tree = surrogate.tree_
            node = 0
            path: list[str] = []
            while tree.children_left[node] != tree.children_right[node]:
                feat = tree.feature[node]
                thresh = tree.threshold[node]
                fname = self.feature_names[feat] if self.feature_names and feat < len(self.feature_names) else f"x[{feat}]"
                val = sample[feat] if sample.ndim == 1 else sample[0, feat]
                if val <= thresh:
                    path.append(f"{fname} ({val:.4f}) <= {thresh:.4f} -> LEFT")
                    node = tree.children_left[node]
                else:
                    path.append(f"{fname} ({val:.4f}) > {thresh:.4f} -> RIGHT")
                    node = tree.children_right[node]
            cls = int(np.argmax(tree.value[node][0]))
            path.append(f"LEAF: predict class {cls}")
            return path

        elif isinstance(surrogate, _RuleListClassifier):
            return self.generate_decision_path(surrogate._tree, sample)

        elif isinstance(surrogate, LogisticRegression):
            scores = surrogate.decision_function(sample.reshape(1, -1))
            pred = surrogate.predict(sample.reshape(1, -1))[0]
            return [f"Linear score → class {pred} (scores={scores.tolist()})"]

        return ["Decision path not available for this surrogate type."]

    # -- compare surrogates -----------------------------------------------

    def compare_surrogates(
        self,
        gnn: nn.Module,
        data: dict[str, torch.Tensor],
    ) -> list[ComparisonEntry]:
        """Train all supported surrogate types and compare them."""
        results: list[ComparisonEntry] = []
        for stype in self.SUPPORTED_TYPES:
            sr = self.train_surrogate(gnn, data, surrogate_type=stype)
            complexity = 0.0
            if stype == "decision_tree" and isinstance(sr.surrogate, DecisionTreeClassifier):
                complexity = float(sr.surrogate.get_depth())
            elif stype == "rule_list":
                complexity = float(len(sr.rules))
            elif stype == "linear" and isinstance(sr.surrogate, LogisticRegression):
                complexity = float(np.count_nonzero(sr.surrogate.coef_))

            results.append(ComparisonEntry(
                surrogate_type=stype,
                fidelity_agreement=sr.fidelity.agreement_rate,
                accuracy_vs_labels=sr.fidelity.surrogate_accuracy_vs_labels,
                n_rules=len(sr.rules),
                complexity=complexity,
            ))
            logger.info(
                "Compare %s: fidelity=%.4f  acc=%.4f  rules=%d",
                stype, sr.fidelity.agreement_rate,
                sr.fidelity.surrogate_accuracy_vs_labels, len(sr.rules),
            )
        return results

    # -- internal helpers --------------------------------------------------

    def _walk_tree(
        self,
        tree: Any,
        node: int,
        conditions: list[str],
        feat_ids: list[int],
        out: list[ExtractedRule],
    ) -> None:
        if tree.children_left[node] == tree.children_right[node]:
            cls = int(np.argmax(tree.value[node][0]))
            total = tree.value[node][0].sum()
            conf = float(tree.value[node][0][cls] / total) if total else 0.0
            cond_str = " AND ".join(conditions) if conditions else "TRUE"
            cond_str = self._rename_features(cond_str)
            out.append(ExtractedRule(
                condition=cond_str,
                prediction=cls,
                confidence=conf,
                support=int(tree.n_node_samples[node]),
                feature_indices=list(set(feat_ids)),
            ))
            return

        feat = tree.feature[node]
        thresh = tree.threshold[node]
        self._walk_tree(
            tree, tree.children_left[node],
            conditions + [f"x[{feat}] <= {thresh:.4f}"],
            feat_ids + [feat], out,
        )
        self._walk_tree(
            tree, tree.children_right[node],
            conditions + [f"x[{feat}] > {thresh:.4f}"],
            feat_ids + [feat], out,
        )

    def _rename_features(self, condition: str) -> str:
        if not self.feature_names:
            return condition
        out = condition
        for i, name in enumerate(self.feature_names):
            out = out.replace(f"x[{i}]", name)
        return out
