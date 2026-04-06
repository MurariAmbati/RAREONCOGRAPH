"""
Composite evidence grounder.

Orchestrates variant, pathway, disease, and literature grounding strategies,
combines the results, resolves conflicts, assigns unified evidence tiers,
and produces grounded evidence chains.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

from rareoncograph.constants import DataSource, EvidenceDirection, EvidenceTier
from rareoncograph.types import (
    ConfidenceScore,
    DiseaseIdentity,
    EvidenceStatement,
    GeneSymbol,
    OntologyNode,
    PaperReference,
    PathwayInfo,
    VariantInfo,
    VariantName,
)

from rareoncograph.evidence.grounding.variant_grounding import (
    VariantGrounding,
    VariantGroundingResult,
)
from rareoncograph.evidence.grounding.pathway_grounding import (
    PathwayGrounding,
    PathwayGroundingResult,
)
from rareoncograph.evidence.grounding.disease_grounding import (
    DiseaseGrounding,
    DiseaseGroundingResult,
)
from rareoncograph.evidence.grounding.literature_grounding import (
    LiteratureGrounding,
    LiteratureGroundingResult,
)

logger = logging.getLogger(__name__)


# ── Tier ordering for merge ──────────────────────────────────────────────────

_TIER_RANK: dict[EvidenceTier, int] = {
    EvidenceTier.CURATED_DIRECT: 0,
    EvidenceTier.CURATED_TRANSFERRED: 1,
    EvidenceTier.LITERATURE_DIRECT: 2,
    EvidenceTier.LITERATURE_DONOR: 3,
    EvidenceTier.MECHANISTIC: 4,
    EvidenceTier.PRECLINICAL_DIRECT: 5,
    EvidenceTier.PRECLINICAL_ANALOG: 6,
    EvidenceTier.COMPUTATIONAL: 7,
    EvidenceTier.INSUFFICIENT: 8,
}


class GroundingSource(str, Enum):
    VARIANT = "variant"
    PATHWAY = "pathway"
    DISEASE = "disease"
    LITERATURE = "literature"


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class EvidenceChainLink:
    """One link in a grounded evidence chain."""
    source: GroundingSource
    gene: str = ""
    variant: str = ""
    disease: str = ""
    drug: str = ""
    tier: EvidenceTier = EvidenceTier.INSUFFICIENT
    confidence: float = 0.0
    description: str = ""
    statement_ids: list[str] = field(default_factory=list)


@dataclass
class GroundedEvidenceChain:
    """A fully grounded evidence chain combining multiple strategies."""
    chain_id: str
    gene: str
    variant: str
    disease: str
    drugs: list[str] = field(default_factory=list)
    direction: Optional[EvidenceDirection] = None
    unified_tier: EvidenceTier = EvidenceTier.INSUFFICIENT
    unified_confidence: float = 0.0
    links: list[EvidenceChainLink] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    summary: str = ""


@dataclass
class CompositeGroundingResult:
    """Full output of composite grounding."""
    variant_result: Optional[VariantGroundingResult] = None
    pathway_result: Optional[PathwayGroundingResult] = None
    disease_result: Optional[DiseaseGroundingResult] = None
    literature_result: Optional[LiteratureGroundingResult] = None
    chains: list[GroundedEvidenceChain] = field(default_factory=list)
    total_evidence_items: int = 0
    grounding_sources_used: list[str] = field(default_factory=list)


# ── Conflict detection ───────────────────────────────────────────────────────

_OPPOSING_DIRECTIONS: dict[EvidenceDirection, EvidenceDirection] = {
    EvidenceDirection.SUPPORTS_SENSITIVITY: EvidenceDirection.SUPPORTS_RESISTANCE,
    EvidenceDirection.SUPPORTS_RESISTANCE: EvidenceDirection.SUPPORTS_SENSITIVITY,
    EvidenceDirection.PROGNOSTIC_GOOD: EvidenceDirection.PROGNOSTIC_POOR,
    EvidenceDirection.PROGNOSTIC_POOR: EvidenceDirection.PROGNOSTIC_GOOD,
}


def _directions_conflict(a: Optional[EvidenceDirection], b: Optional[EvidenceDirection]) -> bool:
    if a is None or b is None:
        return False
    return _OPPOSING_DIRECTIONS.get(a) == b


# ── Composite grounder ───────────────────────────────────────────────────────

class CompositeGrounder:
    """Orchestrate all grounding strategies into unified evidence chains.

    Usage::

        grounder = CompositeGrounder()
        grounder.configure(evidence_statements, papers, ontology_nodes, ...)
        result = grounder.ground(
            variants=[...],
            disease=disease_identity,
            query_genes=["BRAF", "KRAS"],
        )
    """

    def __init__(
        self,
        *,
        min_confidence: float = 0.1,
        max_chains: int = 50,
    ) -> None:
        self._min_confidence = min_confidence
        self._max_chains = max_chains
        self._variant_grounder = VariantGrounding()
        self._pathway_grounder = PathwayGrounding(min_confidence=min_confidence)
        self._disease_grounder = DiseaseGrounding(min_confidence=min_confidence)
        self._literature_grounder = LiteratureGrounding()
        self._configured = False

    # -- Configuration --------------------------------------------------------

    def configure(
        self,
        evidence_statements: Optional[Sequence[EvidenceStatement]] = None,
        papers: Optional[Sequence[PaperReference]] = None,
        ontology_nodes: Optional[Sequence[OntologyNode]] = None,
        tissue_map: Optional[dict[str, str]] = None,
        pathways: Optional[Sequence[PathwayInfo]] = None,
    ) -> None:
        """Load all reference data into the sub-grounders."""
        if evidence_statements:
            self._variant_grounder.register_evidence(evidence_statements)
            self._pathway_grounder.register_evidence(evidence_statements)
            self._disease_grounder.register_evidence(evidence_statements)

        if papers:
            self._literature_grounder.register_papers(papers)

        if ontology_nodes:
            self._disease_grounder.load_ontology(ontology_nodes, tissue_map=tissue_map)

        if pathways:
            for pw in pathways:
                self._pathway_grounder.register_pathway(pw)

        self._configured = True
        logger.info("CompositeGrounder configured")

    # -- Public API -----------------------------------------------------------

    def ground(
        self,
        variants: Optional[Sequence[VariantInfo]] = None,
        disease: Optional[DiseaseIdentity] = None,
        query_genes: Optional[Sequence[GeneSymbol]] = None,
        query_variants: Optional[Sequence[VariantName]] = None,
    ) -> CompositeGroundingResult:
        """Run all grounding strategies and merge into evidence chains.

        Parameters
        ----------
        variants:
            Variant objects from a patient case.
        disease:
            The resolved disease identity for the case.
        query_genes:
            Additional gene symbols to include (beyond those in variants).
        query_variants:
            Variant name strings for literature grounding.
        """
        sources_used: list[str] = []
        total_items = 0

        # Collect all query genes
        all_genes: list[str] = list(query_genes or [])
        if variants:
            all_genes.extend(v.gene.upper() for v in variants)
        all_genes = sorted(set(all_genes))

        # 1. Variant grounding
        vr: Optional[VariantGroundingResult] = None
        if variants:
            vr_list = self._variant_grounder.ground(variants, min_confidence=self._min_confidence)
            vr = vr_list[0] if vr_list else None
            total_items += sum(len(r.grounded_evidence) for r in vr_list)
            sources_used.append("variant")

        # 2. Pathway grounding
        pr: Optional[PathwayGroundingResult] = None
        if all_genes:
            pr = self._pathway_grounder.ground(all_genes, variants)
            total_items += len(pr.grounded_evidence)
            sources_used.append("pathway")

        # 3. Disease grounding
        dr: Optional[DiseaseGroundingResult] = None
        if disease:
            dr = self._disease_grounder.ground(disease)
            total_items += dr.total_evidence_count
            sources_used.append("disease")

        # 4. Literature grounding
        lr: Optional[LiteratureGroundingResult] = None
        var_names = list(query_variants or [])
        if variants and not var_names:
            var_names = [v.name for v in variants if v.name]
        if all_genes or var_names:
            lr = self._literature_grounder.ground(
                all_genes,
                var_names or None,
                disease.primary_name if disease else "",
                min_confidence=self._min_confidence,
            )
            total_items += len(lr.grounded)
            sources_used.append("literature")

        # 5. Merge into chains
        chains = self._build_chains(vr, pr, dr, lr, all_genes, disease)

        return CompositeGroundingResult(
            variant_result=vr,
            pathway_result=pr,
            disease_result=dr,
            literature_result=lr,
            chains=chains,
            total_evidence_items=total_items,
            grounding_sources_used=sources_used,
        )

    # -- Chain construction ---------------------------------------------------

    def _build_chains(
        self,
        vr: Optional[VariantGroundingResult],
        pr: Optional[PathwayGroundingResult],
        dr: Optional[DiseaseGroundingResult],
        lr: Optional[LiteratureGroundingResult],
        genes: list[str],
        disease: Optional[DiseaseIdentity],
    ) -> list[GroundedEvidenceChain]:
        """Merge evidence from all sources into cohesive chains."""
        # Key: (gene, variant, drug)
        chain_map: dict[str, list[EvidenceChainLink]] = defaultdict(list)

        # Variant links
        if vr:
            for ge in vr.grounded_evidence:
                gene = ge.variant.gene
                var_name = ge.variant.protein_change_short or ge.variant.canonical_key
                for drug in ge.statement.drugs or [""]:
                    key = f"{gene}|{var_name}|{drug}"
                    chain_map[key].append(EvidenceChainLink(
                        source=GroundingSource.VARIANT,
                        gene=gene,
                        variant=var_name,
                        drug=drug,
                        tier=ge.statement.tier,
                        confidence=ge.match_confidence,
                        description=f"Variant evidence: {ge.match_type} match",
                        statement_ids=[str(ge.statement.id)],
                    ))

        # Pathway links
        if pr:
            for pe in pr.grounded_evidence:
                for gene in pe.matched_genes:
                    for drug in pe.drugs or [""]:
                        key = f"{gene}||{drug}"
                        chain_map[key].append(EvidenceChainLink(
                            source=GroundingSource.PATHWAY,
                            gene=gene,
                            drug=drug,
                            tier=pe.tier,
                            confidence=pe.confidence,
                            description=f"Pathway: {pe.pathway_name}",
                        ))

        # Disease links
        if dr:
            for de in dr.all_grounded:
                stmt = de.statement
                gene = stmt.gene
                var_name = stmt.variant
                for drug in stmt.drugs or [""]:
                    key = f"{gene}|{var_name}|{drug}"
                    chain_map[key].append(EvidenceChainLink(
                        source=GroundingSource.DISEASE,
                        gene=gene,
                        variant=var_name,
                        disease=de.disease_match.evidence_label,
                        drug=drug,
                        tier=de.adjusted_tier,
                        confidence=de.adjusted_confidence,
                        description=de.description,
                        statement_ids=[str(stmt.id)],
                    ))

        # Literature links
        if lr:
            for le in lr.grounded:
                gene = le.matched_gene
                var_name = le.matched_variant
                drug = le.matched_drug
                key = f"{gene}|{var_name}|{drug}"
                chain_map[key].append(EvidenceChainLink(
                    source=GroundingSource.LITERATURE,
                    gene=gene,
                    variant=var_name,
                    drug=drug,
                    tier=le.tier,
                    confidence=le.strength.composite,
                    description=f"Literature: {le.paper.title[:80]}" if le.paper.title else "Literature evidence",
                ))

        # Assemble chains
        chains: list[GroundedEvidenceChain] = []
        for idx, (key, links) in enumerate(chain_map.items()):
            parts = key.split("|")
            gene = parts[0] if len(parts) > 0 else ""
            variant = parts[1] if len(parts) > 1 else ""
            drug = parts[2] if len(parts) > 2 else ""

            # Unified tier = best among links
            best_tier = min(
                (link.tier for link in links),
                key=lambda t: _TIER_RANK.get(t, 99),
            )
            unified_conf = max(link.confidence for link in links)

            # Detect direction conflicts
            directions = [
                link for link in links
                if hasattr(link, "direction") and link.description
            ]
            conflict_descs: list[str] = []
            link_directions = self._extract_link_directions(links)
            for i, d1 in enumerate(link_directions):
                for d2 in link_directions[i + 1:]:
                    if _directions_conflict(d1, d2):
                        conflict_descs.append(
                            f"Conflict: {d1.value if d1 else '?'} vs {d2.value if d2 else '?'}"
                        )

            disease_name = disease.primary_name if disease else ""
            drugs_list = [drug] if drug else []

            chains.append(GroundedEvidenceChain(
                chain_id=f"chain_{idx:04d}",
                gene=gene,
                variant=variant,
                disease=disease_name,
                drugs=drugs_list,
                unified_tier=best_tier,
                unified_confidence=unified_conf,
                links=links,
                conflicts=conflict_descs,
                summary=self._generate_chain_summary(gene, variant, disease_name, drugs_list, best_tier, links),
            ))

        chains.sort(key=lambda c: _TIER_RANK.get(c.unified_tier, 99))
        return chains[: self._max_chains]

    @staticmethod
    def _extract_link_directions(links: list[EvidenceChainLink]) -> list[Optional[EvidenceDirection]]:
        """Infer direction from link descriptions and context."""
        dirs: list[Optional[EvidenceDirection]] = []
        for link in links:
            desc_lower = link.description.lower()
            if "sensitivity" in desc_lower:
                dirs.append(EvidenceDirection.SUPPORTS_SENSITIVITY)
            elif "resistance" in desc_lower:
                dirs.append(EvidenceDirection.SUPPORTS_RESISTANCE)
            elif "prognostic" in desc_lower and "poor" in desc_lower:
                dirs.append(EvidenceDirection.PROGNOSTIC_POOR)
            elif "prognostic" in desc_lower and "good" in desc_lower:
                dirs.append(EvidenceDirection.PROGNOSTIC_GOOD)
            else:
                dirs.append(None)
        return dirs

    @staticmethod
    def _generate_chain_summary(
        gene: str,
        variant: str,
        disease: str,
        drugs: list[str],
        tier: EvidenceTier,
        links: list[EvidenceChainLink],
    ) -> str:
        parts: list[str] = []
        if gene:
            parts.append(f"{gene}")
        if variant:
            parts.append(variant)
        if disease:
            parts.append(f"in {disease}")
        if drugs and drugs[0]:
            parts.append(f"→ {', '.join(drugs)}")
        parts.append(f"[{tier.value}]")
        parts.append(f"({len(links)} evidence link(s))")
        return " ".join(parts)
