"""
Variant-level evidence grounding.

Matches raw variant evidence from CIViC, ClinVar, and MetaKB to a
canonical variant representation using HGVS notation, gene + protein
change, and genomic coordinates. Handles variant normalization so that
*BRAF V600E*, *BRAF p.Val600Glu*, and *chr7:g.140453136A>T* all resolve
to the same entity.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

from rareoncograph.constants import DataSource, EvidenceTier
from rareoncograph.types import (
    ConfidenceScore,
    EvidenceStatement,
    GeneSymbol,
    VariantInfo,
    VariantName,
)

logger = logging.getLogger(__name__)

# ── Amino-acid 3→1 letter mapping ───────────────────────────────────────────

_AA3_TO_1: dict[str, str] = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}
_AA1_TO_3: dict[str, str] = {v: k for k, v in _AA3_TO_1.items()}

_PROTEIN_CHANGE_RE = re.compile(
    r"p\.?([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|[*]|=|del|ins|dup|fs)",
    re.IGNORECASE,
)
_SHORT_PROTEIN_RE = re.compile(
    r"([A-Z])(\d+)([A-Z*]|del|ins|dup|fs)",
)
_GENOMIC_COORD_RE = re.compile(
    r"(?:chr)?(\d{1,2}|[XY]):(?:g\.)?(\d+)([ACGT]+)>([ACGT]+)",
    re.IGNORECASE,
)
_HGVS_CODING_RE = re.compile(
    r"(NM_\d+(?:\.\d+)?):c\.(\S+)",
    re.IGNORECASE,
)


# ── Normalised form ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class NormalizedVariant:
    """Canonical representation of a variant for matching."""
    gene: str
    protein_change_short: Optional[str] = None   # e.g. "V600E"
    protein_change_long: Optional[str] = None     # e.g. "p.Val600Glu"
    hgvs_coding: Optional[str] = None
    hgvs_genomic: Optional[str] = None
    chromosome: Optional[str] = None
    position: Optional[int] = None
    ref: Optional[str] = None
    alt: Optional[str] = None

    @property
    def canonical_key(self) -> str:
        """Deterministic string key for dedup/matching."""
        if self.protein_change_short:
            return f"{self.gene.upper()}:{self.protein_change_short.upper()}"
        if self.hgvs_coding:
            return f"{self.gene.upper()}:{self.hgvs_coding}"
        if self.chromosome and self.position:
            return f"chr{self.chromosome}:{self.position}{self.ref or ''}>{self.alt or ''}"
        return self.gene.upper()


@dataclass
class GroundedVariantEvidence:
    """Evidence statement linked to a normalized variant."""
    variant: NormalizedVariant
    statement: EvidenceStatement
    match_type: str           # exact_hgvs | protein_change | genomic_coord | gene_only
    match_confidence: float   # 0.0 – 1.0
    source: DataSource = DataSource.CIVIC


@dataclass
class VariantGroundingResult:
    """Aggregated grounding result for one query variant."""
    query_variant: VariantInfo
    normalized: NormalizedVariant
    grounded_evidence: list[GroundedVariantEvidence] = field(default_factory=list)
    total_sources: int = 0
    best_match_type: str = "none"
    best_confidence: float = 0.0


# ── Normaliser helpers ───────────────────────────────────────────────────────

def _three_to_one(aa: str) -> str:
    return _AA3_TO_1.get(aa.capitalize(), aa.upper())


def _one_to_three(aa: str) -> str:
    return _AA1_TO_3.get(aa.upper(), aa)


def _parse_protein_short(text: str) -> Optional[str]:
    """Extract a short protein change like V600E from various formats."""
    m = _PROTEIN_CHANGE_RE.search(text)
    if m:
        ref = _three_to_one(m.group(1))
        pos = m.group(2)
        alt = _three_to_one(m.group(3))
        return f"{ref}{pos}{alt}"
    m2 = _SHORT_PROTEIN_RE.search(text)
    if m2:
        return m2.group(0).upper()
    return None


def _parse_protein_long(text: str) -> Optional[str]:
    """Extract long protein notation like p.Val600Glu."""
    m = _PROTEIN_CHANGE_RE.search(text)
    if m:
        return f"p.{m.group(1).capitalize()}{m.group(2)}{m.group(3).capitalize()}"
    return None


def _parse_genomic_coordinates(text: str) -> tuple[Optional[str], Optional[int], Optional[str], Optional[str]]:
    """Parse genomic coordinate string."""
    m = _GENOMIC_COORD_RE.search(text)
    if m:
        return m.group(1), int(m.group(2)), m.group(3).upper(), m.group(4).upper()
    return None, None, None, None


class VariantNormalizer:
    """Normalize variant descriptions to a canonical form."""

    def normalize(self, variant: VariantInfo) -> NormalizedVariant:
        """Convert a VariantInfo into a NormalizedVariant."""
        gene = variant.gene.upper()

        protein_short: Optional[str] = None
        protein_long: Optional[str] = None
        hgvs_c: Optional[str] = None
        hgvs_g: Optional[str] = None
        chrom: Optional[str] = variant.chromosome
        pos: Optional[int] = variant.position
        ref: Optional[str] = variant.reference
        alt: Optional[str] = variant.alternate

        # Try protein from hgvs_protein
        if variant.hgvs_protein:
            protein_short = _parse_protein_short(variant.hgvs_protein)
            protein_long = _parse_protein_long(variant.hgvs_protein)

        # Try protein from variant name
        if not protein_short and variant.name:
            protein_short = _parse_protein_short(variant.name)
            protein_long = _parse_protein_long(variant.name)

        # HGVS coding
        if variant.hgvs_coding:
            hgvs_c = variant.hgvs_coding
        elif variant.name:
            m = _HGVS_CODING_RE.search(variant.name)
            if m:
                hgvs_c = variant.name

        # HGVS genomic
        if variant.hgvs_genomic:
            hgvs_g = variant.hgvs_genomic

        # Genomic coords from name if not already set
        if not chrom and variant.name:
            chrom, pos, ref, alt = _parse_genomic_coordinates(variant.name)

        return NormalizedVariant(
            gene=gene,
            protein_change_short=protein_short,
            protein_change_long=protein_long,
            hgvs_coding=hgvs_c,
            hgvs_genomic=hgvs_g,
            chromosome=chrom,
            position=pos,
            ref=ref,
            alt=alt,
        )

    def normalize_name(self, gene: str, name: str) -> NormalizedVariant:
        """Quick normalizer from gene + free-text variant name."""
        info = VariantInfo(name=name, gene=gene)
        return self.normalize(info)


# ── Matching engine ──────────────────────────────────────────────────────────

_MATCH_CONFIDENCE: dict[str, float] = {
    "exact_hgvs": 1.0,
    "protein_change": 0.95,
    "genomic_coord": 0.90,
    "gene_only": 0.30,
}


class VariantMatcher:
    """Compare a NormalizedVariant against evidence-statement variants."""

    def match(
        self,
        query: NormalizedVariant,
        evidence_stmts: Sequence[EvidenceStatement],
    ) -> list[GroundedVariantEvidence]:
        """Return all matching evidence, annotated with match type."""
        results: list[GroundedVariantEvidence] = []
        for stmt in evidence_stmts:
            match_type = self._compute_match(query, stmt)
            if match_type is None:
                continue
            results.append(GroundedVariantEvidence(
                variant=query,
                statement=stmt,
                match_type=match_type,
                match_confidence=_MATCH_CONFIDENCE.get(match_type, 0.0),
                source=stmt.source,
            ))
        results.sort(key=lambda r: r.match_confidence, reverse=True)
        return results

    def _compute_match(
        self,
        query: NormalizedVariant,
        stmt: EvidenceStatement,
    ) -> Optional[str]:
        """Determine match type between query and an evidence statement."""
        stmt_gene = stmt.gene.upper()
        q_gene = query.gene.upper()

        if q_gene != stmt_gene:
            return None

        stmt_variant_upper = stmt.variant.upper().strip()

        # Exact HGVS match
        if query.hgvs_coding and query.hgvs_coding.upper() in stmt_variant_upper:
            return "exact_hgvs"
        if query.hgvs_genomic and query.hgvs_genomic.upper() in stmt_variant_upper:
            return "exact_hgvs"

        # Protein-change match (short or long)
        if query.protein_change_short:
            short_up = query.protein_change_short.upper()
            if short_up in stmt_variant_upper:
                return "protein_change"
            # Also try reconstructing from stmt name
            stmt_short = _parse_protein_short(stmt.variant)
            if stmt_short and stmt_short.upper() == short_up:
                return "protein_change"

        if query.protein_change_long:
            long_up = query.protein_change_long.upper()
            if long_up in stmt_variant_upper:
                return "protein_change"

        # Genomic coordinate match
        if query.chromosome and query.position:
            coord_prefix = f"CHR{query.chromosome}:{query.position}"
            if coord_prefix in stmt_variant_upper.replace(" ", ""):
                return "genomic_coord"
            stmt_chr, stmt_pos, _, _ = _parse_genomic_coordinates(stmt.variant)
            if (
                stmt_chr
                and stmt_pos
                and stmt_chr == query.chromosome
                and stmt_pos == query.position
            ):
                return "genomic_coord"

        # Gene-level only (weakest)
        return "gene_only"


# ── Main class ───────────────────────────────────────────────────────────────

class VariantGrounding:
    """Ground variant-level evidence from CIViC, ClinVar, and MetaKB.

    Workflow:
    1. Normalize each query variant to canonical form.
    2. For every available evidence statement, attempt to match via
       HGVS, gene+protein change, or genomic coordinates.
    3. Score and rank matches, returning structured grounding results.
    """

    def __init__(self) -> None:
        self._normalizer = VariantNormalizer()
        self._matcher = VariantMatcher()
        self._evidence_store: dict[str, list[EvidenceStatement]] = defaultdict(list)

    # -- Evidence registration ------------------------------------------------

    def register_evidence(
        self,
        statements: Sequence[EvidenceStatement],
        source: Optional[DataSource] = None,
    ) -> int:
        """Load evidence statements into the internal store.

        Returns the number of statements accepted.
        """
        count = 0
        for stmt in statements:
            key = stmt.gene.upper()
            if source and stmt.source != source:
                continue
            self._evidence_store[key].append(stmt)
            count += 1
        logger.info("Registered %d variant evidence statements", count)
        return count

    def clear_evidence(self) -> None:
        self._evidence_store.clear()

    # -- Public grounding API -------------------------------------------------

    def ground(
        self,
        variants: Sequence[VariantInfo],
        *,
        min_confidence: float = 0.0,
    ) -> list[VariantGroundingResult]:
        """Ground a list of query variants against registered evidence.

        Parameters
        ----------
        variants:
            Variants from a patient case or query.
        min_confidence:
            Filter out matches below this confidence threshold.

        Returns
        -------
        list[VariantGroundingResult]
            One result per query variant, sorted by best match confidence
            descending.
        """
        results: list[VariantGroundingResult] = []
        for var in variants:
            normalized = self._normalizer.normalize(var)
            gene_stmts = self._evidence_store.get(normalized.gene.upper(), [])
            grounded = self._matcher.match(normalized, gene_stmts)

            if min_confidence > 0:
                grounded = [g for g in grounded if g.match_confidence >= min_confidence]

            sources = {g.source for g in grounded}
            best_type = grounded[0].match_type if grounded else "none"
            best_conf = grounded[0].match_confidence if grounded else 0.0

            results.append(VariantGroundingResult(
                query_variant=var,
                normalized=normalized,
                grounded_evidence=grounded,
                total_sources=len(sources),
                best_match_type=best_type,
                best_confidence=best_conf,
            ))

        results.sort(key=lambda r: r.best_confidence, reverse=True)
        return results

    def ground_single(
        self,
        gene: str,
        variant_name: str,
        *,
        min_confidence: float = 0.0,
    ) -> VariantGroundingResult:
        """Convenience method to ground a single variant by gene + name."""
        info = VariantInfo(name=variant_name, gene=gene)
        res = self.ground([info], min_confidence=min_confidence)
        return res[0]

    # -- Batch dedup ----------------------------------------------------------

    def deduplicate_evidence(
        self,
        grounded: Sequence[VariantGroundingResult],
    ) -> list[VariantGroundingResult]:
        """Remove duplicate evidence entries across multiple grounding results.

        When the same evidence statement is matched by multiple query
        variants (e.g. different HGVS representations of the same
        mutation), keep only the highest-confidence match.
        """
        seen_ids: dict[str, float] = {}
        for result in grounded:
            deduped: list[GroundedVariantEvidence] = []
            for g in result.grounded_evidence:
                sid = str(g.statement.id)
                if sid not in seen_ids or g.match_confidence > seen_ids[sid]:
                    seen_ids[sid] = g.match_confidence
                    deduped.append(g)
            result.grounded_evidence = deduped
        return list(grounded)

    # -- Statistics -----------------------------------------------------------

    @property
    def registered_gene_count(self) -> int:
        return len(self._evidence_store)

    @property
    def registered_statement_count(self) -> int:
        return sum(len(v) for v in self._evidence_store.values())

    def coverage_for(self, gene: str) -> int:
        """Return how many evidence statements are available for a gene."""
        return len(self._evidence_store.get(gene.upper(), []))
