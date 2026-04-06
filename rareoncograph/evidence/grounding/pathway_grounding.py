"""
Pathway-level evidence grounding.

Links pathway alterations to therapeutic implications by leveraging
KEGG / Reactome pathway knowledge to infer drug sensitivity from pathway
activation status. When a query gene has no direct drug evidence,
PathwayGrounding checks whether a *pathway-level* actionability signal
exists and transfers it.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

from rareoncograph.constants import (
    DataSource,
    EvidenceDirection,
    EvidenceTier,
    PathwayDatabase,
)
from rareoncograph.types import (
    ConfidenceScore,
    EvidenceStatement,
    GeneSymbol,
    PathwayInfo,
    VariantInfo,
)

logger = logging.getLogger(__name__)


# ── Configuration ────────────────────────────────────────────────────────────

# Canonical oncogenic pathway sets with known therapeutic implications.
# Keys are pathway names; values are dict(target_drugs, activation_genes,
# suppression_genes, sensitivity_direction).

@dataclass(frozen=True)
class PathwayDrugRule:
    """A rule linking a pathway state to a drug-sensitivity signal."""
    pathway_name: str
    pathway_ids: tuple[str, ...] = ()
    activation_genes: tuple[str, ...] = ()
    loss_of_function_genes: tuple[str, ...] = ()
    target_drugs: tuple[str, ...] = ()
    direction: EvidenceDirection = EvidenceDirection.SUPPORTS_SENSITIVITY
    evidence_tier: EvidenceTier = EvidenceTier.MECHANISTIC
    confidence: float = 0.6
    description: str = ""


# Built-in oncology pathway rules
_DEFAULT_PATHWAY_RULES: list[PathwayDrugRule] = [
    PathwayDrugRule(
        pathway_name="MAPK/ERK Signaling",
        pathway_ids=("R-HSA-5684996", "hsa04010"),
        activation_genes=("BRAF", "KRAS", "NRAS", "HRAS", "MAP2K1", "MAP2K2"),
        target_drugs=("Trametinib", "Binimetinib", "Cobimetinib", "Selumetinib"),
        direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
        confidence=0.75,
        description="Activating MAPK pathway mutations may predict MEK inhibitor sensitivity.",
    ),
    PathwayDrugRule(
        pathway_name="PI3K/AKT/mTOR Signaling",
        pathway_ids=("R-HSA-2219528", "hsa04151"),
        activation_genes=("PIK3CA", "AKT1", "AKT2", "MTOR"),
        loss_of_function_genes=("PTEN", "TSC1", "TSC2"),
        target_drugs=("Alpelisib", "Everolimus", "Temsirolimus", "Capivasertib"),
        direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
        confidence=0.70,
        description="PI3K/AKT/mTOR activation may predict mTOR or PI3K inhibitor sensitivity.",
    ),
    PathwayDrugRule(
        pathway_name="RTK Signaling",
        pathway_ids=("R-HSA-9006934",),
        activation_genes=("EGFR", "ERBB2", "ERBB3", "FGFR1", "FGFR2", "FGFR3",
                          "MET", "ALK", "ROS1", "RET", "NTRK1", "NTRK2", "NTRK3"),
        target_drugs=("Larotrectinib", "Entrectinib", "Crizotinib", "Selpercatinib"),
        direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
        confidence=0.80,
        description="RTK fusions/activations are druggable across tumor types.",
    ),
    PathwayDrugRule(
        pathway_name="DNA Damage Repair",
        pathway_ids=("R-HSA-73894", "hsa03440"),
        loss_of_function_genes=("BRCA1", "BRCA2", "PALB2", "ATM", "CHEK2",
                                "RAD51C", "RAD51D", "BARD1"),
        target_drugs=("Olaparib", "Rucaparib", "Niraparib", "Talazoparib"),
        direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
        confidence=0.80,
        description="Homologous recombination deficiency predicts PARP inhibitor sensitivity.",
    ),
    PathwayDrugRule(
        pathway_name="Cell Cycle Control",
        pathway_ids=("R-HSA-69278", "hsa04110"),
        activation_genes=("CDK4", "CDK6", "CCND1", "CCND2", "CCND3"),
        loss_of_function_genes=("RB1", "CDKN2A", "CDKN2B"),
        target_drugs=("Palbociclib", "Ribociclib", "Abemaciclib"),
        direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
        confidence=0.65,
        description="CDK4/6 pathway alterations may predict CDK4/6 inhibitor response.",
    ),
    PathwayDrugRule(
        pathway_name="Hedgehog Signaling",
        pathway_ids=("R-HSA-5358351", "hsa04340"),
        activation_genes=("SMO", "PTCH1", "GLI1", "GLI2"),
        target_drugs=("Vismodegib", "Sonidegib"),
        direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
        confidence=0.70,
        description="Hedgehog pathway activation implies Smoothened inhibitor sensitivity.",
    ),
    PathwayDrugRule(
        pathway_name="WNT/Beta-Catenin Signaling",
        pathway_ids=("R-HSA-195721", "hsa04310"),
        activation_genes=("CTNNB1", "APC", "AXIN1", "RNF43"),
        target_drugs=(),
        direction=EvidenceDirection.ONCOGENIC,
        confidence=0.50,
        description="WNT activation is oncogenic; targeted therapies are in development.",
    ),
    PathwayDrugRule(
        pathway_name="Chromatin Remodeling / Epigenetic",
        pathway_ids=("R-HSA-3247509",),
        loss_of_function_genes=("SMARCB1", "SMARCA4", "ARID1A", "ARID1B",
                                "EZH2", "KDM6A", "KMT2A"),
        target_drugs=("Tazemetostat",),
        direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
        confidence=0.60,
        description="SWI/SNF loss may predict EZH2 inhibitor sensitivity.",
    ),
]


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class PathwayMatch:
    """Match between a query gene/variant and a pathway rule."""
    rule: PathwayDrugRule
    matched_gene: str
    match_reason: str           # activation_mutation | loss_of_function | member
    pathway_coverage: float     # fraction of pathway genes altered in the query
    confidence: float = 0.0


@dataclass
class GroundedPathwayEvidence:
    """Pathway-level evidence grounding result."""
    pathway_name: str
    pathway_ids: tuple[str, ...]
    matched_genes: list[str]
    drugs: list[str]
    direction: EvidenceDirection
    tier: EvidenceTier
    confidence: float
    supporting_statements: list[EvidenceStatement] = field(default_factory=list)
    description: str = ""


@dataclass
class PathwayGroundingResult:
    """Aggregated result of pathway grounding for a case."""
    query_genes: list[str]
    pathway_matches: list[PathwayMatch] = field(default_factory=list)
    grounded_evidence: list[GroundedPathwayEvidence] = field(default_factory=list)
    total_pathways_hit: int = 0
    total_drugs_inferred: int = 0


# ── Pathway grounding engine ─────────────────────────────────────────────────

class PathwayGrounding:
    """Ground pathway-level evidence and infer drug sensitivity.

    Works in three phases:
    1. Match query genes against known pathway rules.
    2. Cross-reference matched pathways with registered evidence.
    3. Produce grounded pathway evidence with inferred drug sensitivity.
    """

    def __init__(
        self,
        *,
        custom_rules: Optional[Sequence[PathwayDrugRule]] = None,
        min_confidence: float = 0.3,
    ) -> None:
        self._rules: list[PathwayDrugRule] = list(custom_rules or _DEFAULT_PATHWAY_RULES)
        self._min_confidence = min_confidence
        self._evidence_index: dict[str, list[EvidenceStatement]] = defaultdict(list)
        self._pathway_db: dict[str, PathwayInfo] = {}

    # -- Configuration --------------------------------------------------------

    def add_rule(self, rule: PathwayDrugRule) -> None:
        self._rules.append(rule)

    def register_pathway(self, pathway: PathwayInfo) -> None:
        """Register a pathway definition from KEGG/Reactome."""
        self._pathway_db[pathway.pathway_id] = pathway
        for gene in pathway.genes:
            self._evidence_index.setdefault(gene.upper(), [])

    def register_evidence(self, statements: Sequence[EvidenceStatement]) -> int:
        count = 0
        for stmt in statements:
            gene = stmt.gene.upper()
            self._evidence_index[gene].append(stmt)
            count += 1
        return count

    # -- Public API -----------------------------------------------------------

    def ground(
        self,
        query_genes: Sequence[GeneSymbol],
        query_variants: Optional[Sequence[VariantInfo]] = None,
    ) -> PathwayGroundingResult:
        """Ground pathway evidence for a set of altered genes.

        Parameters
        ----------
        query_genes:
            Genes altered in the patient case.
        query_variants:
            Optional variant details for more specific matching.

        Returns
        -------
        PathwayGroundingResult
        """
        gene_set = {g.upper() for g in query_genes}
        variant_genes = self._extract_variant_gene_set(query_variants)
        all_genes = gene_set | variant_genes

        matches = self._match_pathways(all_genes, query_variants)
        grounded = self._build_grounded_evidence(matches, all_genes)

        drugs_inferred: set[str] = set()
        for g in grounded:
            drugs_inferred.update(g.drugs)

        return PathwayGroundingResult(
            query_genes=sorted(all_genes),
            pathway_matches=matches,
            grounded_evidence=grounded,
            total_pathways_hit=len(grounded),
            total_drugs_inferred=len(drugs_inferred),
        )

    def infer_sensitivity(
        self,
        gene: GeneSymbol,
        variant_type: str = "",
    ) -> list[GroundedPathwayEvidence]:
        """Quick check: does this gene's pathway imply any drug sensitivity?"""
        result = self.ground([gene])
        return result.grounded_evidence

    # -- Internal logic -------------------------------------------------------

    @staticmethod
    def _extract_variant_gene_set(
        variants: Optional[Sequence[VariantInfo]],
    ) -> set[str]:
        if not variants:
            return set()
        return {v.gene.upper() for v in variants}

    def _match_pathways(
        self,
        gene_set: set[str],
        variants: Optional[Sequence[VariantInfo]] = None,
    ) -> list[PathwayMatch]:
        """Match altered genes against pathway drug rules."""
        matches: list[PathwayMatch] = []
        variant_type_map: dict[str, str] = {}
        if variants:
            for v in variants:
                variant_type_map[v.gene.upper()] = v.variant_type.lower()

        for rule in self._rules:
            activation_overlap = gene_set & {g.upper() for g in rule.activation_genes}
            lof_overlap = gene_set & {g.upper() for g in rule.loss_of_function_genes}
            all_rule_genes = (
                {g.upper() for g in rule.activation_genes}
                | {g.upper() for g in rule.loss_of_function_genes}
            )
            total_rule_genes = len(all_rule_genes) or 1
            coverage = len(activation_overlap | lof_overlap) / total_rule_genes

            for gene in activation_overlap:
                vtype = variant_type_map.get(gene, "")
                is_activating = vtype in ("", "missense", "amplification", "gain", "fusion")
                conf = rule.confidence * (1.0 if is_activating else 0.6) * min(1.0, coverage + 0.3)
                if conf >= self._min_confidence:
                    matches.append(PathwayMatch(
                        rule=rule,
                        matched_gene=gene,
                        match_reason="activation_mutation",
                        pathway_coverage=coverage,
                        confidence=conf,
                    ))

            for gene in lof_overlap:
                vtype = variant_type_map.get(gene, "")
                is_lof = vtype in ("", "nonsense", "frameshift", "deletion", "splice")
                conf = rule.confidence * (1.0 if is_lof else 0.5) * min(1.0, coverage + 0.3)
                if conf >= self._min_confidence:
                    matches.append(PathwayMatch(
                        rule=rule,
                        matched_gene=gene,
                        match_reason="loss_of_function",
                        pathway_coverage=coverage,
                        confidence=conf,
                    ))

        matches.sort(key=lambda m: m.confidence, reverse=True)
        return matches

    def _build_grounded_evidence(
        self,
        matches: list[PathwayMatch],
        gene_set: set[str],
    ) -> list[GroundedPathwayEvidence]:
        """Build grounded pathway evidence from matches."""
        # Group matches by pathway rule
        by_pathway: dict[str, list[PathwayMatch]] = defaultdict(list)
        for m in matches:
            by_pathway[m.rule.pathway_name].append(m)

        results: list[GroundedPathwayEvidence] = []
        for pathway_name, pmatches in by_pathway.items():
            rule = pmatches[0].rule
            genes = sorted({m.matched_gene for m in pmatches})
            max_conf = max(m.confidence for m in pmatches)

            # Collect supporting evidence statements from the gene index
            supporting: list[EvidenceStatement] = []
            for gene in genes:
                stmts = self._evidence_index.get(gene, [])
                for s in stmts:
                    if any(d.lower() in [x.lower() for x in rule.target_drugs] for d in s.drugs):
                        supporting.append(s)

            # Boost confidence if we have direct evidence
            adj_confidence = min(1.0, max_conf + 0.1 * len(supporting))

            desc_parts = [rule.description]
            if len(genes) > 1:
                desc_parts.append(
                    f"Multiple pathway genes altered: {', '.join(genes)}."
                )

            results.append(GroundedPathwayEvidence(
                pathway_name=pathway_name,
                pathway_ids=rule.pathway_ids,
                matched_genes=genes,
                drugs=list(rule.target_drugs),
                direction=rule.direction,
                tier=rule.evidence_tier if not supporting else EvidenceTier.LITERATURE_DIRECT,
                confidence=adj_confidence,
                supporting_statements=supporting,
                description=" ".join(desc_parts),
            ))

        results.sort(key=lambda r: r.confidence, reverse=True)
        return results

    # -- Utilities ------------------------------------------------------------

    def get_pathway_for_gene(self, gene: str) -> list[str]:
        """Return pathway names that include the given gene."""
        gene_up = gene.upper()
        names: list[str] = []
        for rule in self._rules:
            all_genes = {g.upper() for g in rule.activation_genes} | {
                g.upper() for g in rule.loss_of_function_genes
            }
            if gene_up in all_genes:
                names.append(rule.pathway_name)
        return names

    @property
    def rule_count(self) -> int:
        return len(self._rules)

    @property
    def pathway_count(self) -> int:
        return len(self._pathway_db)
