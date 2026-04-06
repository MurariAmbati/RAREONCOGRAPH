"""
ClinVar response parser.

Parses ClinVar JSON summary and XML responses into structured
:class:`ClinVarVariant` model objects. Extracts clinical significance,
review status, submitter info, and associated conditions.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence
from xml.etree import ElementTree

from rareoncograph.adapters.evidence.clinvar.models import (
    ClinicalSignificance,
    ClinVarAssertion,
    ClinVarCondition,
    ClinVarSubmission,
    ClinVarVariant,
    ReviewStatus,
    star_rating_for,
)
from rareoncograph.exceptions import DataTransformError

logger = logging.getLogger(__name__)


# ── String → Enum helpers ────────────────────────────────────────────────────

def _parse_significance(raw: str) -> ClinicalSignificance:
    """Parse a raw significance string to enum, case-insensitive."""
    cleaned = raw.strip().lower()
    for member in ClinicalSignificance:
        if member.value.lower() == cleaned:
            return member
    # Handle partial matches
    if "pathogenic" in cleaned and "likely" in cleaned:
        return ClinicalSignificance.LIKELY_PATHOGENIC
    if "pathogenic" in cleaned:
        return ClinicalSignificance.PATHOGENIC
    if "benign" in cleaned and "likely" in cleaned:
        return ClinicalSignificance.LIKELY_BENIGN
    if "benign" in cleaned:
        return ClinicalSignificance.BENIGN
    if "uncertain" in cleaned:
        return ClinicalSignificance.UNCERTAIN_SIGNIFICANCE
    if "conflicting" in cleaned:
        return ClinicalSignificance.CONFLICTING
    if "drug" in cleaned:
        return ClinicalSignificance.DRUG_RESPONSE
    if "risk" in cleaned:
        return ClinicalSignificance.RISK_FACTOR
    return ClinicalSignificance.NOT_PROVIDED


def _parse_review_status(raw: str) -> ReviewStatus:
    """Parse a raw review status string to enum."""
    cleaned = raw.strip().lower()
    for member in ReviewStatus:
        if member.value.lower() == cleaned:
            return member
    if "expert" in cleaned:
        return ReviewStatus.EXPERT_PANEL
    if "practice" in cleaned:
        return ReviewStatus.PRACTICE_GUIDELINE
    if "multiple" in cleaned:
        return ReviewStatus.CRITERIA_PROVIDED_MULTIPLE
    if "conflicting" in cleaned:
        return ReviewStatus.CRITERIA_PROVIDED_CONFLICTING
    if "single" in cleaned:
        return ReviewStatus.CRITERIA_PROVIDED_SINGLE
    if "no assertion criteria" in cleaned:
        return ReviewStatus.NO_ASSERTION_CRITERIA
    return ReviewStatus.NO_ASSERTION


# ── JSON summary parser ─────────────────────────────────────────────────────

class ClinVarParser:
    """Parse ClinVar API responses into structured model objects."""

    def parse_summary_record(self, record: dict[str, Any]) -> ClinVarVariant:
        """Parse a single ESummary record into a ClinVarVariant."""
        uid = int(record.get("uid", 0))

        # Gene info
        genes = record.get("genes", [])
        gene_symbol = genes[0].get("symbol") if genes else None
        gene_id = genes[0].get("geneid") if genes else None

        # Significance
        sig_raw = record.get("clinical_significance", record.get("germline_classification", ""))
        if isinstance(sig_raw, dict):
            sig_raw = sig_raw.get("description", "")
        review_raw = record.get("review_status", "")

        overall_sig = _parse_significance(str(sig_raw))
        overall_review = _parse_review_status(str(review_raw))
        stars = star_rating_for(overall_review)

        # Variant naming
        title = record.get("title", "")
        variant_type = record.get("obj_type", record.get("variant_type", ""))

        # Molecular
        hgvs_coding = None
        hgvs_protein = None
        variation_set = record.get("variation_set", [])
        if variation_set:
            vs = variation_set[0] if isinstance(variation_set, list) else variation_set
            hgvs_coding = vs.get("canonical_spdi") or vs.get("cdna_change")
            hgvs_protein = vs.get("protein_change")

        # Conditions
        conditions_raw = record.get("trait_set", record.get("conditions", []))
        conditions_list: list[dict] = []
        if isinstance(conditions_raw, list):
            conditions_list = conditions_raw
        elif isinstance(conditions_raw, dict):
            conditions_list = conditions_raw.get("traits", [])

        assertions = self._parse_assertions_from_summary(record, conditions_list)

        return ClinVarVariant(
            variation_id=uid,
            name=title,
            variant_type=variant_type,
            gene_symbol=gene_symbol,
            gene_id=int(gene_id) if gene_id else None,
            hgvs_coding=hgvs_coding,
            hgvs_protein=hgvs_protein,
            overall_significance=overall_sig,
            overall_review_status=overall_review,
            overall_star_rating=stars,
            assertions=assertions,
            total_submissions=len(assertions),
            last_updated=None,
        )

    def _parse_assertions_from_summary(
        self,
        record: dict[str, Any],
        conditions_list: list[dict],
    ) -> list[ClinVarAssertion]:
        """Extract assertions from a summary record's supporting submissions."""
        sig_raw = record.get("clinical_significance", record.get("germline_classification", ""))
        if isinstance(sig_raw, dict):
            sig_raw = sig_raw.get("description", "")
        review_raw = record.get("review_status", "")

        conditions = [self._parse_condition(c) for c in conditions_list]

        return [
            ClinVarAssertion(
                clinical_significance=_parse_significance(str(sig_raw)),
                review_status=_parse_review_status(str(review_raw)),
                star_rating=star_rating_for(_parse_review_status(str(review_raw))),
                conditions=conditions,
                num_submitters=record.get("submitter_count", 0),
            ),
        ]

    def _parse_condition(self, raw: dict) -> ClinVarCondition:
        """Parse a condition/trait from the summary."""
        name = raw.get("trait_name", raw.get("name", ""))

        ids_raw = raw.get("trait_xrefs", raw.get("identifiers", {}))
        identifiers: dict[str, str] = {}
        medgen_id, omim_id, orphanet_id = None, None, None

        if isinstance(ids_raw, list):
            for xref in ids_raw:
                db = xref.get("db_source", xref.get("db", "")).lower()
                acc = xref.get("db_id", xref.get("id", ""))
                if db and acc:
                    identifiers[db] = str(acc)
                    if "medgen" in db:
                        medgen_id = str(acc)
                    elif "omim" in db:
                        omim_id = str(acc)
                    elif "orphanet" in db:
                        orphanet_id = str(acc)
        elif isinstance(ids_raw, dict):
            identifiers = {k: str(v) for k, v in ids_raw.items()}
            medgen_id = identifiers.get("medgen")
            omim_id = identifiers.get("omim")
            orphanet_id = identifiers.get("orphanet")

        return ClinVarCondition(
            name=name,
            medgen_id=medgen_id,
            omim_id=omim_id,
            orphanet_id=orphanet_id,
            identifiers=identifiers,
        )

    def parse_summary_records(
        self,
        records: Sequence[dict[str, Any]],
    ) -> list[ClinVarVariant]:
        """Parse a batch of ESummary records."""
        results: list[ClinVarVariant] = []
        for record in records:
            try:
                results.append(self.parse_summary_record(record))
            except Exception:
                logger.warning(
                    "Failed to parse ClinVar record uid=%s",
                    record.get("uid", "?"),
                    exc_info=True,
                )
        return results

    # ------------------------------------------------------------------
    # XML parser (EFetch ClinVar XML)
    # ------------------------------------------------------------------

    def parse_xml(self, xml_text: str) -> list[ClinVarVariant]:
        """Parse ClinVar XML from EFetch into ClinVarVariant objects.

        Handles the VariationArchive XML format.
        """
        if not xml_text.strip():
            return []

        variants: list[ClinVarVariant] = []
        try:
            root = ElementTree.fromstring(xml_text)
        except ElementTree.ParseError:
            logger.warning("Failed to parse ClinVar XML", exc_info=True)
            return []

        for va_elem in root.iter("VariationArchive"):
            try:
                variants.append(self._parse_variation_archive(va_elem))
            except Exception:
                logger.warning("Failed to parse VariationArchive element", exc_info=True)

        return variants

    def _parse_variation_archive(self, elem: ElementTree.Element) -> ClinVarVariant:
        """Parse a single VariationArchive XML element."""
        variation_id = int(elem.get("VariationID", "0"))
        name = elem.get("VariationName", "")
        variant_type = elem.get("VariationType", "")

        gene_symbol = None
        gene_id = None
        for gene_elem in elem.iter("Gene"):
            gene_symbol = gene_elem.get("Symbol")
            gid = gene_elem.get("GeneID")
            gene_id = int(gid) if gid else None
            break

        # Aggregate review
        interp_record = elem.find(".//InterpretedRecord")
        classifications = interp_record.find("Classifications") if interp_record is not None else None

        overall_sig = ClinicalSignificance.NOT_PROVIDED
        overall_review = ReviewStatus.NO_ASSERTION
        if classifications is not None:
            gc = classifications.find("GermlineClassification")
            if gc is not None:
                desc = gc.findtext("Description", "")
                overall_sig = _parse_significance(desc)
                rs = gc.findtext("ReviewStatus", "")
                overall_review = _parse_review_status(rs)

        stars = star_rating_for(overall_review)

        # Submissions → assertions
        assertions: list[ClinVarAssertion] = []
        for sca in elem.iter("ClinicalAssertion"):
            assertions.append(self._parse_xml_assertion(sca))

        return ClinVarVariant(
            variation_id=variation_id,
            name=name,
            variant_type=variant_type,
            gene_symbol=gene_symbol,
            gene_id=gene_id,
            overall_significance=overall_sig,
            overall_review_status=overall_review,
            overall_star_rating=stars,
            assertions=assertions,
            total_submissions=len(assertions),
        )

    def _parse_xml_assertion(self, elem: ElementTree.Element) -> ClinVarAssertion:
        """Parse a ClinicalAssertion XML element."""
        sig_text = ""
        review_text = ""

        classification = elem.find("Classification")
        if classification is not None:
            gc = classification.find("GermlineClassification")
            if gc is not None:
                sig_text = gc.findtext("Description", "")
                review_text = gc.findtext("ReviewStatus", "")

        sig = _parse_significance(sig_text)
        review = _parse_review_status(review_text)

        conditions: list[ClinVarCondition] = []
        for trait_set in elem.iter("TraitSet"):
            for trait in trait_set.iter("Trait"):
                name_elem = trait.find("Name/ElementValue")
                cname = name_elem.text if name_elem is not None else ""
                conditions.append(ClinVarCondition(name=cname))

        submitter = ""
        submitter_elem = elem.find("ClinVarSubmissionID")
        if submitter_elem is not None:
            submitter = submitter_elem.get("submitter", "")

        submissions = [
            ClinVarSubmission(
                submitter=submitter,
                clinical_significance=sig,
                review_status=review,
                scv_accession=elem.get("ID", ""),
            ),
        ]

        return ClinVarAssertion(
            clinical_significance=sig,
            review_status=review,
            star_rating=star_rating_for(review),
            conditions=conditions,
            submissions=submissions,
            num_submitters=1,
            assertion_accession=elem.get("ID", ""),
        )
