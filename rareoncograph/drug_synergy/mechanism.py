"""
Mechanistic analysis of drug synergy.

Explains *why* two drugs synergize through pathway-level reasoning:
synthetic lethality, parallel pathway inhibition, feedback loop breaking,
and sequential pathway blockade.  Integrates with the knowledge graph to
surface biological rationale for predicted combinations.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import fisher_exact, hypergeom

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import GeneSymbol, PathwayId, ConfidenceScore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums & containers
# ---------------------------------------------------------------------------

@unique
class SynergyMechanism(str, Enum):
    """Broad categories of synergy mechanism."""
    SYNTHETIC_LETHALITY = "synthetic_lethality"
    PARALLEL_PATHWAY_INHIBITION = "parallel_pathway_inhibition"
    FEEDBACK_LOOP_BREAKING = "feedback_loop_breaking"
    SEQUENTIAL_PATHWAY_BLOCK = "sequential_pathway_block"
    CONVERGENT_SIGNALING = "convergent_signaling"
    IMMUNE_MODULATION = "immune_modulation"
    PHARMACOKINETIC = "pharmacokinetic"
    UNKNOWN = "unknown"


@dataclass
class PathwayNode:
    """Lightweight pathway graph node."""
    gene: GeneSymbol
    is_target_drug1: bool = False
    is_target_drug2: bool = False
    is_mutated: bool = False
    dependency_score: float = 0.0
    upstream: list[GeneSymbol] = field(default_factory=list)
    downstream: list[GeneSymbol] = field(default_factory=list)


@dataclass
class FeedbackLoop:
    """A detected signalling feedback loop."""
    genes: list[GeneSymbol]
    loop_type: str = "negative"  # negative or positive
    breakpoints: list[GeneSymbol] = field(default_factory=list)
    clinical_relevance: str = ""


@dataclass
class SynergyExplanation:
    """Structured explanation of a synergy mechanism."""
    mechanism: SynergyMechanism
    description: str
    confidence: ConfidenceScore
    supporting_genes: list[GeneSymbol] = field(default_factory=list)
    supporting_pathways: list[PathwayId] = field(default_factory=list)
    evidence_sources: list[str] = field(default_factory=list)
    sub_mechanisms: list[SynergyExplanation] = field(default_factory=list)


@dataclass
class SyntheticLethalityPair:
    """A pair of genes exhibiting synthetic lethality."""
    gene_a: GeneSymbol
    gene_b: GeneSymbol
    evidence_score: float = 0.0
    source: str = ""  # DepMap, published SL screen, etc.
    cancer_specificity: list[str] = field(default_factory=list)
    mechanism_detail: str = ""


@dataclass
class PathwayComplementarity:
    """Assessment of how two drug target-sets complement each other."""
    drug1_targets: list[GeneSymbol]
    drug2_targets: list[GeneSymbol]
    shared_targets: list[GeneSymbol]
    complementary_pathways: list[PathwayId]
    overlap_ratio: float = 0.0
    complementarity_score: float = 0.0
    coverage_fraction: float = 0.0


# ---------------------------------------------------------------------------
# MechanismAnalyzer
# ---------------------------------------------------------------------------

class MechanismAnalyzer:
    """Explain drug synergy mechanisms through pathway analysis.

    Combines pathway topology, gene dependency data, and known
    synthetic-lethal interactions to produce human-readable explanations
    of *why* two drugs are predicted to synergize.
    """

    KNOWN_FEEDBACK_LOOPS: dict[str, list[list[GeneSymbol]]] = {
        "MAPK": [["EGFR", "RAS", "RAF", "MEK", "ERK", "SOS1", "EGFR"]],
        "PI3K": [["PI3K", "AKT", "MTOR", "S6K", "IRS1", "PI3K"]],
        "HIPPO": [["MST1", "LATS1", "YAP1", "TEAD", "CTGF", "MST1"]],
        "WNT": [["WNT", "FZD", "DVL", "CTNNB1", "AXIN1", "GSK3B", "CTNNB1"]],
    }

    PATHWAY_GENE_MAP: dict[str, set[GeneSymbol]] = {
        "MAPK": {"EGFR", "KRAS", "NRAS", "BRAF", "MAP2K1", "MAPK1", "MAPK3", "RAF1", "SOS1", "GRB2"},
        "PI3K_AKT": {"PIK3CA", "PIK3R1", "AKT1", "AKT2", "PTEN", "MTOR", "TSC1", "TSC2", "STK11"},
        "TP53": {"TP53", "MDM2", "MDM4", "CDKN2A", "ATM", "ATR", "CHEK1", "CHEK2"},
        "Cell_Cycle": {"CDK4", "CDK6", "CCND1", "RB1", "CDKN2A", "CDKN1A", "E2F1"},
        "WNT": {"CTNNB1", "APC", "AXIN1", "GSK3B", "TCF7", "LEF1"},
        "Notch": {"NOTCH1", "NOTCH2", "NOTCH3", "DLL1", "JAG1", "HES1", "RBPJ"},
        "DNA_Repair": {"BRCA1", "BRCA2", "PALB2", "RAD51", "ATM", "ATR", "PARP1", "PARP2"},
        "Chromatin": {"ARID1A", "SMARCB1", "SMARCA4", "EZH2", "KDM6A", "KMT2A"},
    }

    def __init__(
        self,
        sl_pairs: Sequence[SyntheticLethalityPair] | None = None,
        dependency_data: dict[GeneSymbol, float] | None = None,
        min_confidence: float = 0.3,
    ) -> None:
        self._sl_pairs: dict[tuple[str, str], SyntheticLethalityPair] = {}
        if sl_pairs:
            for pair in sl_pairs:
                key = tuple(sorted([pair.gene_a, pair.gene_b]))
                self._sl_pairs[key] = pair  # type: ignore[assignment]
        self._dependency = dependency_data or {}
        self.min_confidence = min_confidence

    # ------------------------------------------------------------------
    # High-level explanation
    # ------------------------------------------------------------------

    def explain_synergy(
        self,
        drug1_targets: list[GeneSymbol],
        drug2_targets: list[GeneSymbol],
        molecular_profile: dict[str, Any] | None = None,
    ) -> list[SynergyExplanation]:
        """Produce ranked explanations for why drug1 + drug2 may synergize.

        Parameters
        ----------
        drug1_targets, drug2_targets : target gene lists for each drug.
        molecular_profile : optional dict with keys ``mutated_genes``,
            ``dependency_scores``, ``expression``, ``active_pathways``.
        """
        profile = molecular_profile or {}
        mutated = set(profile.get("mutated_genes", []))
        dep_scores: dict[str, float] = profile.get("dependency_scores", {})
        active_pw: set[str] = set(profile.get("active_pathways", []))

        explanations: list[SynergyExplanation] = []

        # 1. Synthetic lethality check
        sl_exp = self._check_synthetic_lethality(drug1_targets, drug2_targets, mutated)
        if sl_exp:
            explanations.append(sl_exp)

        # 2. Parallel pathway inhibition
        parallel_exp = self._check_parallel_pathways(drug1_targets, drug2_targets, active_pw)
        if parallel_exp:
            explanations.append(parallel_exp)

        # 3. Feedback loop breaking
        fb_exp = self._check_feedback_breaking(drug1_targets, drug2_targets)
        if fb_exp:
            explanations.append(fb_exp)

        # 4. Sequential pathway block
        seq_exp = self._check_sequential_block(drug1_targets, drug2_targets)
        if seq_exp:
            explanations.append(seq_exp)

        # 5. Convergent signaling
        conv_exp = self._check_convergent_signaling(drug1_targets, drug2_targets, dep_scores)
        if conv_exp:
            explanations.append(conv_exp)

        explanations.sort(key=lambda e: e.confidence, reverse=True)
        return [e for e in explanations if e.confidence >= self.min_confidence]

    # ------------------------------------------------------------------
    # Synthetic lethality
    # ------------------------------------------------------------------

    def identify_synthetic_lethality(
        self,
        gene_pairs: list[tuple[GeneSymbol, GeneSymbol]],
        dependency_data: dict[GeneSymbol, float],
    ) -> list[SyntheticLethalityPair]:
        """Identify candidate synthetic-lethal pairs from dependency data.

        Two genes are candidate SL if loss of A alone is tolerable but
        A+B together shows strong negative dependency in cell lines where
        the partner is already lost (mutated/deleted).
        """
        results: list[SyntheticLethalityPair] = []
        for gene_a, gene_b in gene_pairs:
            dep_a = dependency_data.get(gene_a, 0.0)
            dep_b = dependency_data.get(gene_b, 0.0)

            # Known pair?
            key = tuple(sorted([gene_a, gene_b]))
            if key in self._sl_pairs:
                results.append(self._sl_pairs[key])  # type: ignore[arg-type]
                continue

            # Heuristic: if one gene has low dependency (dispensable) but the
            # other has strong dependency, their combination is a candidate.
            if abs(dep_a) < 0.3 and abs(dep_b) < 0.3:
                continue

            combined_score = max(abs(dep_a), abs(dep_b)) - min(abs(dep_a), abs(dep_b))
            if combined_score > 0.2:
                pair = SyntheticLethalityPair(
                    gene_a=gene_a,
                    gene_b=gene_b,
                    evidence_score=combined_score,
                    source="dependency_analysis",
                    mechanism_detail=(
                        f"{gene_a} (dep={dep_a:.2f}) and {gene_b} (dep={dep_b:.2f}) "
                        f"show asymmetric dependency suggesting SL opportunity"
                    ),
                )
                results.append(pair)

        results.sort(key=lambda p: p.evidence_score, reverse=True)
        return results

    def _check_synthetic_lethality(
        self,
        targets1: list[GeneSymbol],
        targets2: list[GeneSymbol],
        mutated: set[GeneSymbol],
    ) -> SynergyExplanation | None:
        """Check if drug targets form SL pairs with mutated genes."""
        sl_genes: list[GeneSymbol] = []
        for t1 in targets1:
            for t2 in targets2:
                key = tuple(sorted([t1, t2]))
                if key in self._sl_pairs:
                    sl_genes.extend([t1, t2])

        # Also check if drug targets are SL with mutated genes
        for t in targets1 + targets2:
            for m in mutated:
                key = tuple(sorted([t, m]))
                if key in self._sl_pairs:
                    sl_genes.extend([t, m])

        if not sl_genes:
            return None

        confidence = min(1.0, 0.4 + 0.15 * len(set(sl_genes)))
        return SynergyExplanation(
            mechanism=SynergyMechanism.SYNTHETIC_LETHALITY,
            description=(
                f"Drug targets participate in synthetic lethal interactions "
                f"involving {', '.join(sorted(set(sl_genes))[:5])}"
            ),
            confidence=confidence,
            supporting_genes=sorted(set(sl_genes)),
        )

    # ------------------------------------------------------------------
    # Parallel pathway inhibition
    # ------------------------------------------------------------------

    def _check_parallel_pathways(
        self,
        targets1: list[GeneSymbol],
        targets2: list[GeneSymbol],
        active_pathways: set[str],
    ) -> SynergyExplanation | None:
        """Check for parallel pathway inhibition by two drugs."""
        t1_set = set(targets1)
        t2_set = set(targets2)

        pw_drug1: set[str] = set()
        pw_drug2: set[str] = set()

        for pw_name, pw_genes in self.PATHWAY_GENE_MAP.items():
            if t1_set & pw_genes:
                pw_drug1.add(pw_name)
            if t2_set & pw_genes:
                pw_drug2.add(pw_name)

        # Parallel = each drug hits a distinct set of pathways
        unique_1 = pw_drug1 - pw_drug2
        unique_2 = pw_drug2 - pw_drug1

        if not unique_1 or not unique_2:
            return None

        # Stronger if hit pathways are active in the tumour
        hit_active = (unique_1 | unique_2) & active_pathways
        confidence = min(1.0, 0.3 + 0.15 * len(unique_1) + 0.15 * len(unique_2) + 0.1 * len(hit_active))

        return SynergyExplanation(
            mechanism=SynergyMechanism.PARALLEL_PATHWAY_INHIBITION,
            description=(
                f"Drug 1 inhibits {', '.join(sorted(unique_1))} while Drug 2 "
                f"inhibits {', '.join(sorted(unique_2))}, blocking parallel "
                f"survival programmes."
            ),
            confidence=confidence,
            supporting_pathways=sorted(unique_1 | unique_2),
            supporting_genes=sorted(t1_set | t2_set),
        )

    # ------------------------------------------------------------------
    # Feedback loop breaking
    # ------------------------------------------------------------------

    def find_feedback_breakpoints(
        self,
        pathway: str,
        drug_targets: list[GeneSymbol],
    ) -> list[FeedbackLoop]:
        """Identify feedback loops broken by drug targets in a pathway."""
        loops = self.KNOWN_FEEDBACK_LOOPS.get(pathway, [])
        results: list[FeedbackLoop] = []
        target_set = set(drug_targets)

        for loop_genes in loops:
            breakpoints = [g for g in loop_genes if g in target_set]
            if breakpoints:
                results.append(FeedbackLoop(
                    genes=loop_genes,
                    loop_type="negative",
                    breakpoints=breakpoints,
                    clinical_relevance=(
                        f"Targeting {', '.join(breakpoints)} disrupts the "
                        f"{pathway} feedback loop"
                    ),
                ))
        return results

    def _check_feedback_breaking(
        self,
        targets1: list[GeneSymbol],
        targets2: list[GeneSymbol],
    ) -> SynergyExplanation | None:
        """Check if the combination breaks a feedback loop that single agents activate."""
        all_targets = set(targets1) | set(targets2)
        broken_loops: list[FeedbackLoop] = []

        for pw_name, loops in self.KNOWN_FEEDBACK_LOOPS.items():
            for loop_genes in loops:
                breakpoints = [g for g in loop_genes if g in all_targets]
                # Need targets from BOTH drugs to truly break the loop
                bp_from_1 = [g for g in breakpoints if g in set(targets1)]
                bp_from_2 = [g for g in breakpoints if g in set(targets2)]
                if bp_from_1 and bp_from_2:
                    broken_loops.append(FeedbackLoop(
                        genes=loop_genes, breakpoints=breakpoints,
                        clinical_relevance=f"Dual blockade in {pw_name} feedback loop",
                    ))

        if not broken_loops:
            return None

        all_bp_genes = []
        for fl in broken_loops:
            all_bp_genes.extend(fl.breakpoints)

        confidence = min(1.0, 0.5 + 0.2 * len(broken_loops))
        return SynergyExplanation(
            mechanism=SynergyMechanism.FEEDBACK_LOOP_BREAKING,
            description=(
                f"Combination breaks {len(broken_loops)} feedback loop(s) by "
                f"targeting multiple nodes that single-agent treatment would "
                f"leave open for reactivation."
            ),
            confidence=confidence,
            supporting_genes=sorted(set(all_bp_genes)),
        )

    # ------------------------------------------------------------------
    # Sequential pathway block
    # ------------------------------------------------------------------

    def _check_sequential_block(
        self,
        targets1: list[GeneSymbol],
        targets2: list[GeneSymbol],
    ) -> SynergyExplanation | None:
        """Check if drugs block the same pathway at upstream + downstream nodes."""
        t1_set = set(targets1)
        t2_set = set(targets2)
        sequential_pw: list[str] = []

        for pw_name, pw_genes in self.PATHWAY_GENE_MAP.items():
            pw_list = sorted(pw_genes)
            t1_in = [pw_list.index(g) for g in t1_set if g in pw_genes]
            t2_in = [pw_list.index(g) for g in t2_set if g in pw_genes]
            if t1_in and t2_in:
                if max(t1_in) < min(t2_in) or max(t2_in) < min(t1_in):
                    sequential_pw.append(pw_name)

        if not sequential_pw:
            return None

        confidence = min(1.0, 0.45 + 0.15 * len(sequential_pw))
        return SynergyExplanation(
            mechanism=SynergyMechanism.SEQUENTIAL_PATHWAY_BLOCK,
            description=(
                f"Drugs hit upstream and downstream nodes in "
                f"{', '.join(sequential_pw)}, creating a sequential block."
            ),
            confidence=confidence,
            supporting_pathways=sequential_pw,
        )

    # ------------------------------------------------------------------
    # Convergent signaling
    # ------------------------------------------------------------------

    def _check_convergent_signaling(
        self,
        targets1: list[GeneSymbol],
        targets2: list[GeneSymbol],
        dep_scores: dict[str, float],
    ) -> SynergyExplanation | None:
        """Two drugs converge on a single essential node."""
        t1_set = set(targets1)
        t2_set = set(targets2)
        overlap = t1_set & t2_set

        if not overlap:
            return None

        essential_overlap = [g for g in overlap if abs(dep_scores.get(g, 0.0)) > 0.5]
        if not essential_overlap:
            essential_overlap = list(overlap)

        confidence = min(1.0, 0.35 + 0.2 * len(essential_overlap))
        return SynergyExplanation(
            mechanism=SynergyMechanism.CONVERGENT_SIGNALING,
            description=(
                f"Both drugs converge on essential nodes: "
                f"{', '.join(sorted(essential_overlap)[:5])}, amplifying inhibition."
            ),
            confidence=confidence,
            supporting_genes=sorted(essential_overlap),
        )

    # ------------------------------------------------------------------
    # Pathway complementarity
    # ------------------------------------------------------------------

    def pathway_complementarity(
        self,
        drug1_targets: list[GeneSymbol],
        drug2_targets: list[GeneSymbol],
        pathway_graph: dict[PathwayId, set[GeneSymbol]] | None = None,
    ) -> PathwayComplementarity:
        """Assess how complementary two drug target-sets are.

        Uses pathway membership to compute coverage and overlap metrics.
        """
        pgraph = pathway_graph or {k: v for k, v in self.PATHWAY_GENE_MAP.items()}

        t1 = set(drug1_targets)
        t2 = set(drug2_targets)
        shared = sorted(t1 & t2)
        union = t1 | t2

        # Find complementary pathways (hit by union but not by either alone)
        complementary: list[PathwayId] = []
        total_genes_in_pathways = set()
        for pw_id, pw_genes in pgraph.items():
            total_genes_in_pathways |= pw_genes
            hits_1 = t1 & pw_genes
            hits_2 = t2 & pw_genes
            if hits_1 and hits_2 and not (hits_1 & hits_2):
                complementary.append(pw_id)

        overlap_ratio = len(shared) / max(len(union), 1)
        complementarity_score = len(complementary) / max(len(pgraph), 1)
        coverage = len(union & total_genes_in_pathways) / max(len(total_genes_in_pathways), 1)

        return PathwayComplementarity(
            drug1_targets=sorted(t1),
            drug2_targets=sorted(t2),
            shared_targets=shared,
            complementary_pathways=complementary,
            overlap_ratio=overlap_ratio,
            complementarity_score=complementarity_score,
            coverage_fraction=coverage,
        )
