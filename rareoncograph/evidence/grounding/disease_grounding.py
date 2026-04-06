"""
Disease-level evidence grounding via ontology matching.

Grounds evidence according to disease hierarchy: evidence curated for a
parent disease is *partially* applicable to its children, and evidence
from the same tissue-of-origin clade can be inherited with appropriate
confidence down-weighting.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional, Sequence

from rareoncograph.constants import (
    DataSource,
    EvidenceTier,
    OntologySource,
)
from rareoncograph.types import (
    ConfidenceScore,
    DiseaseCode,
    DiseaseIdentity,
    EvidenceStatement,
    OntologyMapping,
    OntologyNode,
)

logger = logging.getLogger(__name__)


# ── Confidence decay for hierarchical distance ──────────────────────────────

_EXACT_MATCH_CONFIDENCE = 1.0
_PARENT_DECAY_PER_HOP = 0.15       # lose 15% per hop up
_SIBLING_PENALTY = 0.25            # siblings cost 25%
_TISSUE_MATCH_BONUS = 0.10         # same tissue-of-origin adds 10%
_MIN_HIERARCHY_CONFIDENCE = 0.10   # floor

_TIER_PROMOTION_MAP: dict[str, EvidenceTier] = {
    "exact": EvidenceTier.CURATED_DIRECT,
    "parent": EvidenceTier.CURATED_TRANSFERRED,
    "sibling": EvidenceTier.CURATED_TRANSFERRED,
    "tissue": EvidenceTier.LITERATURE_DONOR,
    "broad": EvidenceTier.MECHANISTIC,
}


# ── Data structures ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DiseaseMatch:
    """Result of matching a query disease to an evidence disease."""
    query_code: str
    evidence_code: str
    evidence_label: str
    match_type: str          # exact | parent | sibling | tissue | broad | none
    hop_distance: int = 0
    confidence: float = 0.0
    ontology_source: OntologySource = OntologySource.ONCOTREE


@dataclass
class GroundedDiseaseEvidence:
    """Evidence linked to a target disease via ontology matching."""
    disease_match: DiseaseMatch
    statement: EvidenceStatement
    adjusted_tier: EvidenceTier
    adjusted_confidence: float
    inheritance_chain: list[str] = field(default_factory=list)
    description: str = ""


@dataclass
class DiseaseGroundingResult:
    """Full disease grounding result for a query."""
    query_disease: DiseaseIdentity
    exact_matches: list[GroundedDiseaseEvidence] = field(default_factory=list)
    hierarchical_matches: list[GroundedDiseaseEvidence] = field(default_factory=list)
    tissue_matches: list[GroundedDiseaseEvidence] = field(default_factory=list)
    all_grounded: list[GroundedDiseaseEvidence] = field(default_factory=list)
    total_evidence_count: int = 0
    best_confidence: float = 0.0


# ── Ontology tree ────────────────────────────────────────────────────────────

class OntologyTree:
    """In-memory ontology tree for hierarchy traversal."""

    def __init__(self) -> None:
        self._nodes: dict[str, OntologyNode] = {}
        self._parent_map: dict[str, str] = {}
        self._children_map: dict[str, list[str]] = defaultdict(list)
        self._tissue_map: dict[str, str] = {}   # code -> tissue-of-origin

    def add_node(self, node: OntologyNode, tissue: str = "") -> None:
        self._nodes[node.code] = node
        if node.parent_code:
            self._parent_map[node.code] = node.parent_code
            self._children_map[node.parent_code].append(node.code)
        if tissue:
            self._tissue_map[node.code] = tissue.lower()

    def get_node(self, code: str) -> Optional[OntologyNode]:
        return self._nodes.get(code)

    def ancestors(self, code: str, max_hops: int = 10) -> list[tuple[str, int]]:
        """Return (ancestor_code, hop_distance) up to max_hops."""
        result: list[tuple[str, int]] = []
        current = code
        for hop in range(1, max_hops + 1):
            parent = self._parent_map.get(current)
            if not parent:
                break
            result.append((parent, hop))
            current = parent
        return result

    def siblings(self, code: str) -> list[str]:
        parent = self._parent_map.get(code)
        if not parent:
            return []
        return [c for c in self._children_map.get(parent, []) if c != code]

    def descendants(self, code: str, max_depth: int = 5) -> list[tuple[str, int]]:
        result: list[tuple[str, int]] = []
        queue: list[tuple[str, int]] = [(code, 0)]
        while queue:
            current, depth = queue.pop(0)
            if depth > 0:
                result.append((current, depth))
            if depth < max_depth:
                for child in self._children_map.get(current, []):
                    queue.append((child, depth + 1))
        return result

    def tissue_of_origin(self, code: str) -> Optional[str]:
        """Walk up the tree until we find a tissue annotation."""
        current = code
        for _ in range(15):
            tissue = self._tissue_map.get(current)
            if tissue:
                return tissue
            parent = self._parent_map.get(current)
            if not parent:
                break
            current = parent
        return None

    def same_tissue_codes(self, code: str) -> list[str]:
        """Return all codes with the same tissue-of-origin."""
        tissue = self.tissue_of_origin(code)
        if not tissue:
            return []
        return [c for c, t in self._tissue_map.items() if t == tissue and c != code]

    @property
    def size(self) -> int:
        return len(self._nodes)


# ── Disease matcher ──────────────────────────────────────────────────────────

class DiseaseMatcher:
    """Match a query disease against evidence diseases using ontology."""

    def __init__(self, tree: OntologyTree) -> None:
        self._tree = tree

    def match(
        self,
        query_code: str,
        evidence_codes: Sequence[str],
        *,
        max_hops: int = 4,
    ) -> list[DiseaseMatch]:
        """Match a query disease code against a list of evidence codes."""
        results: list[DiseaseMatch] = []

        evidence_set = set(evidence_codes)

        # 1. Exact match
        if query_code in evidence_set:
            node = self._tree.get_node(query_code)
            results.append(DiseaseMatch(
                query_code=query_code,
                evidence_code=query_code,
                evidence_label=node.label if node else query_code,
                match_type="exact",
                hop_distance=0,
                confidence=_EXACT_MATCH_CONFIDENCE,
            ))

        # 2. Ancestor (parent, grandparent, …) matches
        for ancestor_code, hops in self._tree.ancestors(query_code, max_hops=max_hops):
            if ancestor_code in evidence_set:
                conf = max(
                    _MIN_HIERARCHY_CONFIDENCE,
                    _EXACT_MATCH_CONFIDENCE - _PARENT_DECAY_PER_HOP * hops,
                )
                node = self._tree.get_node(ancestor_code)
                results.append(DiseaseMatch(
                    query_code=query_code,
                    evidence_code=ancestor_code,
                    evidence_label=node.label if node else ancestor_code,
                    match_type="parent",
                    hop_distance=hops,
                    confidence=conf,
                ))

        # 3. Sibling matches (share same parent)
        for sib_code in self._tree.siblings(query_code):
            if sib_code in evidence_set:
                conf = max(
                    _MIN_HIERARCHY_CONFIDENCE,
                    _EXACT_MATCH_CONFIDENCE - _SIBLING_PENALTY,
                )
                node = self._tree.get_node(sib_code)
                results.append(DiseaseMatch(
                    query_code=query_code,
                    evidence_code=sib_code,
                    evidence_label=node.label if node else sib_code,
                    match_type="sibling",
                    hop_distance=1,
                    confidence=conf,
                ))

        # 4. Tissue-of-origin matches
        tissue_codes = self._tree.same_tissue_codes(query_code)
        for tc in tissue_codes:
            if tc in evidence_set and not any(r.evidence_code == tc for r in results):
                node = self._tree.get_node(tc)
                results.append(DiseaseMatch(
                    query_code=query_code,
                    evidence_code=tc,
                    evidence_label=node.label if node else tc,
                    match_type="tissue",
                    hop_distance=2,
                    confidence=_TISSUE_MATCH_BONUS + _MIN_HIERARCHY_CONFIDENCE,
                ))

        results.sort(key=lambda m: m.confidence, reverse=True)
        return results

    def fuzzy_name_match(
        self,
        query_name: str,
        candidate_names: dict[str, str],
        threshold: float = 0.6,
    ) -> list[DiseaseMatch]:
        """Fall-back: fuzzy string matching on disease names."""
        results: list[DiseaseMatch] = []
        q_lower = query_name.lower()
        for code, name in candidate_names.items():
            ratio = SequenceMatcher(None, q_lower, name.lower()).ratio()
            if ratio >= threshold:
                results.append(DiseaseMatch(
                    query_code="",
                    evidence_code=code,
                    evidence_label=name,
                    match_type="broad",
                    hop_distance=0,
                    confidence=ratio * 0.8,
                ))
        results.sort(key=lambda m: m.confidence, reverse=True)
        return results


# ── Main class ───────────────────────────────────────────────────────────────

class DiseaseGrounding:
    """Ground disease-level evidence via ontology hierarchy.

    Evidence curated for a parent disease is partially applicable to
    children; tissue-of-origin can further expand evidence reach.

    Usage:
        dg = DiseaseGrounding()
        dg.load_ontology(nodes)
        dg.register_evidence(statements)
        result = dg.ground(query_disease)
    """

    def __init__(self, *, max_hops: int = 4, min_confidence: float = 0.1) -> None:
        self._tree = OntologyTree()
        self._matcher = DiseaseMatcher(self._tree)
        self._max_hops = max_hops
        self._min_confidence = min_confidence
        self._evidence_by_disease: dict[str, list[EvidenceStatement]] = defaultdict(list)
        self._disease_labels: dict[str, str] = {}

    # -- Setup ----------------------------------------------------------------

    def load_ontology(
        self,
        nodes: Sequence[OntologyNode],
        tissue_map: Optional[dict[str, str]] = None,
    ) -> int:
        """Load ontology nodes into the hierarchy tree."""
        tissue_map = tissue_map or {}
        for node in nodes:
            tissue = tissue_map.get(node.code, "")
            self._tree.add_node(node, tissue=tissue)
            self._disease_labels[node.code] = node.label
        logger.info("Loaded %d ontology nodes", len(nodes))
        return len(nodes)

    def register_evidence(self, statements: Sequence[EvidenceStatement]) -> int:
        count = 0
        for stmt in statements:
            code = (stmt.disease_code or "").strip()
            if code:
                self._evidence_by_disease[code].append(stmt)
                count += 1
            # Also index by disease name for fuzzy fall-back
            name_key = stmt.disease.strip().lower()
            if name_key:
                self._evidence_by_disease[f"name:{name_key}"].append(stmt)
                count += 1
        return count

    # -- Public API -----------------------------------------------------------

    def ground(self, query: DiseaseIdentity) -> DiseaseGroundingResult:
        """Ground all available evidence for a query disease."""
        query_code = self._resolve_query_code(query)
        evidence_codes = list(self._evidence_by_disease.keys())

        matches = self._matcher.match(query_code, evidence_codes, max_hops=self._max_hops)

        # Fuzzy name fall-back
        if not matches:
            matches = self._matcher.fuzzy_name_match(
                query.primary_name, self._disease_labels
            )

        exact: list[GroundedDiseaseEvidence] = []
        hierarchical: list[GroundedDiseaseEvidence] = []
        tissue: list[GroundedDiseaseEvidence] = []
        all_grounded: list[GroundedDiseaseEvidence] = []

        for dm in matches:
            stmts = self._evidence_by_disease.get(dm.evidence_code, [])
            for stmt in stmts:
                tier = _TIER_PROMOTION_MAP.get(dm.match_type, EvidenceTier.INSUFFICIENT)
                adj_conf = dm.confidence * self._source_weight(stmt.source)

                chain = self._build_inheritance_chain(query_code, dm)

                ge = GroundedDiseaseEvidence(
                    disease_match=dm,
                    statement=stmt,
                    adjusted_tier=tier,
                    adjusted_confidence=adj_conf,
                    inheritance_chain=chain,
                    description=(
                        f"Evidence from {dm.evidence_label} ({dm.match_type} match, "
                        f"{dm.hop_distance} hop(s), confidence={adj_conf:.2f})"
                    ),
                )
                all_grounded.append(ge)

                if dm.match_type == "exact":
                    exact.append(ge)
                elif dm.match_type in ("parent", "sibling"):
                    hierarchical.append(ge)
                elif dm.match_type == "tissue":
                    tissue.append(ge)

        all_grounded.sort(key=lambda g: g.adjusted_confidence, reverse=True)
        best_conf = all_grounded[0].adjusted_confidence if all_grounded else 0.0

        return DiseaseGroundingResult(
            query_disease=query,
            exact_matches=exact,
            hierarchical_matches=hierarchical,
            tissue_matches=tissue,
            all_grounded=all_grounded,
            total_evidence_count=len(all_grounded),
            best_confidence=best_conf,
        )

    def find_related_diseases(
        self,
        query: DiseaseIdentity,
        *,
        include_tissue: bool = True,
        max_results: int = 20,
    ) -> list[DiseaseMatch]:
        """Find diseases related to the query via ontology hierarchy."""
        query_code = self._resolve_query_code(query)
        all_codes = list(self._disease_labels.keys())
        matches = self._matcher.match(query_code, all_codes, max_hops=self._max_hops)
        if not include_tissue:
            matches = [m for m in matches if m.match_type != "tissue"]
        return matches[:max_results]

    # -- Helpers --------------------------------------------------------------

    def _resolve_query_code(self, query: DiseaseIdentity) -> str:
        """Pick the best available disease code from the identity."""
        if query.oncotree_code and self._tree.get_node(query.oncotree_code):
            return query.oncotree_code
        if query.ncit_code and self._tree.get_node(query.ncit_code):
            return query.ncit_code
        if query.orphacode and self._tree.get_node(query.orphacode):
            return query.orphacode
        # Construct a pseudo-code from the name for fuzzy matching
        return query.primary_name.strip().lower().replace(" ", "_")

    @staticmethod
    def _source_weight(source: DataSource) -> float:
        weights: dict[DataSource, float] = {
            DataSource.CIVIC: 1.0,
            DataSource.CLINGEN: 1.0,
            DataSource.CLINVAR: 0.9,
            DataSource.METAKB: 0.85,
            DataSource.PUBMED: 0.7,
            DataSource.EUROPEPMC: 0.7,
        }
        return weights.get(source, 0.5)

    def _build_inheritance_chain(
        self,
        query_code: str,
        dm: DiseaseMatch,
    ) -> list[str]:
        """Build the ontology path from evidence disease to query disease."""
        chain: list[str] = [query_code]
        if dm.match_type == "exact":
            return chain
        if dm.match_type == "parent":
            for ancestor_code, _ in self._tree.ancestors(query_code, max_hops=dm.hop_distance):
                node = self._tree.get_node(ancestor_code)
                chain.append(node.label if node else ancestor_code)
                if ancestor_code == dm.evidence_code:
                    break
        elif dm.match_type == "sibling":
            parent = self._tree.ancestors(query_code, max_hops=1)
            if parent:
                p_node = self._tree.get_node(parent[0][0])
                chain.append(p_node.label if p_node else parent[0][0])
            chain.append(dm.evidence_label)
        else:
            chain.append(dm.evidence_label)
        return chain

    @property
    def ontology_size(self) -> int:
        return self._tree.size

    @property
    def evidence_disease_count(self) -> int:
        return len(self._evidence_by_disease)
