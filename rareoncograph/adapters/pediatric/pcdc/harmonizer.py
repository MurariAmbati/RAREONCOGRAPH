"""
Harmonise PCDC terminology with RareOncoGraph ontologies.

Maps PCDC diagnosis terms, treatment types, and outcome events to the
RareOncoGraph ontology system (OncoTree, NCIt, ORPHANET), and converts
PCDC models to core RareOncoGraph types.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.pediatric.pcdc.models import (
    PCDCDiagnosis,
    PCDCOutcome,
    PCDCSubject,
    PCDCTreatment,
)
from rareoncograph.constants import DataSource, OntologySource
from rareoncograph.exceptions import DataTransformError
from rareoncograph.types import (
    CaseInput,
    DiseaseIdentity,
    OntologyMapping,
    VariantInfo,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
# Diagnosis term → OncoTree code mapping (common paediatric cancers)
# ─────────────────────────────────────────────────────────────────────
_DIAGNOSIS_TO_ONCOTREE: dict[str, str] = {
    "neuroblastoma": "NBL",
    "acute lymphoblastic leukemia": "ALL",
    "acute myeloid leukemia": "AML",
    "rhabdomyosarcoma": "RMS",
    "ewing sarcoma": "ES",
    "osteosarcoma": "OS",
    "wilms tumor": "WT",
    "medulloblastoma": "MBL",
    "ependymoma": "EPM",
    "retinoblastoma": "RBL",
    "hepatoblastoma": "HB",
    "hodgkin lymphoma": "HL",
    "non-hodgkin lymphoma": "NHL",
    "diffuse intrinsic pontine glioma": "DIPG",
    "high-grade glioma": "HGG",
    "low-grade glioma": "LGG",
    "atypical teratoid rhabdoid tumor": "ATRT",
    "craniopharyngioma": "CRANIO",
    "germ cell tumor": "GCT",
    "synovial sarcoma": "SYNS",
    "desmoplastic small round cell tumor": "DSRCT",
    "malignant peripheral nerve sheath tumor": "MPNST",
    "clear cell sarcoma of kidney": "CCSK",
    "rhabdoid tumor of kidney": "MRTK",
    "pleuropulmonary blastoma": "PPB",
    "adrenocortical carcinoma": "ACC",
    "infantile fibrosarcoma": "IFS",
    "langerhans cell histiocytosis": "LCH",
}

# PCDC diagnosis → NCIt code
_DIAGNOSIS_TO_NCIT: dict[str, str] = {
    "neuroblastoma": "C3270",
    "acute lymphoblastic leukemia": "C3167",
    "acute myeloid leukemia": "C3171",
    "rhabdomyosarcoma": "C3359",
    "ewing sarcoma": "C4817",
    "osteosarcoma": "C9145",
    "wilms tumor": "C3267",
    "medulloblastoma": "C3222",
    "ependymoma": "C3017",
    "retinoblastoma": "C7541",
    "hepatoblastoma": "C3728",
    "hodgkin lymphoma": "C9357",
    "non-hodgkin lymphoma": "C3211",
    "diffuse intrinsic pontine glioma": "C94764",
    "high-grade glioma": "C9094",
    "low-grade glioma": "C9092",
    "atypical teratoid rhabdoid tumor": "C6807",
    "germ cell tumor": "C3708",
}

# PCDC treatment types → canonical categories
_TREATMENT_TYPE_MAP: dict[str, str] = {
    "chemotherapy": "chemotherapy",
    "radiation": "radiation",
    "radiation therapy": "radiation",
    "surgery": "surgery",
    "surgical resection": "surgery",
    "immunotherapy": "immunotherapy",
    "stem cell transplant": "transplant",
    "bone marrow transplant": "transplant",
    "targeted therapy": "targeted_therapy",
    "car-t": "immunotherapy",
    "car t-cell therapy": "immunotherapy",
    "antibody therapy": "immunotherapy",
    "hormonal therapy": "hormonal_therapy",
    "biologic therapy": "biologic_therapy",
}


class PCDCHarmonizer:
    """Harmonise PCDC terminology with RareOncoGraph ontology systems.

    Maps diagnosis terms to OncoTree and NCIt codes, normalises
    treatment types, and converts PCDC models to RareOncoGraph core
    types for graph ingestion.
    """

    # ------------------------------------------------------------------
    # Diagnosis mapping
    # ------------------------------------------------------------------

    @staticmethod
    def map_diagnosis_to_oncotree(diagnosis: str) -> Optional[str]:
        """Map a PCDC diagnosis term to an OncoTree code."""
        key = diagnosis.strip().lower()
        return _DIAGNOSIS_TO_ONCOTREE.get(key)

    @staticmethod
    def map_diagnosis_to_ncit(diagnosis: str) -> Optional[str]:
        """Map a PCDC diagnosis term to an NCIt code."""
        key = diagnosis.strip().lower()
        return _DIAGNOSIS_TO_NCIT.get(key)

    @classmethod
    def build_ontology_mappings(cls, diagnosis: str) -> list[OntologyMapping]:
        """Build ontology mappings for a diagnosis term."""
        mappings: list[OntologyMapping] = []
        clean = diagnosis.strip()
        oncotree = cls.map_diagnosis_to_oncotree(clean)
        if oncotree:
            mappings.append(
                OntologyMapping(
                    source_system=OntologySource.ONCOTREE,
                    source_code=oncotree,
                    source_label=clean,
                    target_system=OntologySource.ONCOTREE,
                    target_code=oncotree,
                    target_label=clean,
                    confidence=0.9,
                    mapping_type="exact",
                    provenance="pcdc_harmonizer",
                )
            )
        ncit = cls.map_diagnosis_to_ncit(clean)
        if ncit:
            mappings.append(
                OntologyMapping(
                    source_system=OntologySource.NCIT,
                    source_code=ncit,
                    source_label=clean,
                    target_system=OntologySource.NCIT,
                    target_code=ncit,
                    target_label=clean,
                    confidence=0.9,
                    mapping_type="exact",
                    provenance="pcdc_harmonizer",
                )
            )
        return mappings

    @classmethod
    def diagnosis_to_disease_identity(
        cls, diag: PCDCDiagnosis
    ) -> DiseaseIdentity:
        """Build a :class:`DiseaseIdentity` from a PCDC diagnosis record."""
        clean_name = (diag.diagnosis or "").strip()
        oncotree = cls.map_diagnosis_to_oncotree(clean_name)
        ncit = cls.map_diagnosis_to_ncit(clean_name)
        mappings = cls.build_ontology_mappings(clean_name)

        return DiseaseIdentity(
            primary_name=clean_name or "unknown",
            oncotree_code=oncotree,
            ncit_code=ncit,
            icd_o_3_morphology=diag.morphology_code,
            icd_o_3_topography=diag.topography_code,
            is_rare=True,
            is_pediatric=True,
            mappings=mappings,
        )

    # ------------------------------------------------------------------
    # Treatment normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def normalise_treatment_type(raw_type: Optional[str]) -> str:
        """Normalise a PCDC treatment type to a canonical category."""
        if not raw_type:
            return "unknown"
        return _TREATMENT_TYPE_MAP.get(raw_type.strip().lower(), raw_type.strip().lower())

    @classmethod
    def extract_treatment_agents(
        cls, treatments: Sequence[PCDCTreatment]
    ) -> list[str]:
        """Collect unique treatment agents from a treatment list."""
        agents: list[str] = []
        seen: set[str] = set()
        for t in treatments:
            if t.treatment_agent:
                key = t.treatment_agent.strip().lower()
                if key not in seen:
                    seen.add(key)
                    agents.append(t.treatment_agent.strip())
        return agents

    # ------------------------------------------------------------------
    # Subject → CaseInput
    # ------------------------------------------------------------------

    @staticmethod
    def _age_days_to_years(age_days: Optional[int]) -> Optional[int]:
        if age_days is None:
            return None
        return age_days // 365

    @classmethod
    def subject_to_case_input(
        cls,
        subject: PCDCSubject,
        diagnosis: Optional[PCDCDiagnosis] = None,
        treatments: Optional[Sequence[PCDCTreatment]] = None,
    ) -> CaseInput:
        """Build a :class:`CaseInput` from PCDC subject + diagnosis + treatments."""
        diag_name: Optional[str] = None
        histology: Optional[str] = None
        site: Optional[str] = None
        age: Optional[int] = None
        stage: Optional[str] = None
        prior_tx: list[str] = []

        if diagnosis:
            diag_name = diagnosis.diagnosis
            histology = diagnosis.diagnosis_subtype or diagnosis.morphology
            site = diagnosis.primary_site or diagnosis.topography
            age = cls._age_days_to_years(diagnosis.age_at_diagnosis_days)
            stage = diagnosis.stage

        if treatments:
            prior_tx = cls.extract_treatment_agents(treatments)

        return CaseInput(
            case_id=subject.subject_id,
            diagnosis=diag_name,
            histology=histology,
            anatomical_site=site,
            age_at_diagnosis=age or cls._age_days_to_years(subject.age_at_enrollment_days),
            sex=subject.sex,
            stage=stage,
            prior_treatments=prior_tx,
            source=DataSource.PCDC,
            is_pediatric=True,
        )

    @classmethod
    def subjects_to_case_inputs(
        cls,
        subjects: Sequence[PCDCSubject],
        diagnosis_map: Optional[dict[str, PCDCDiagnosis]] = None,
        treatments_map: Optional[dict[str, list[PCDCTreatment]]] = None,
    ) -> list[CaseInput]:
        """Batch-convert subjects to CaseInput."""
        diagnosis_map = diagnosis_map or {}
        treatments_map = treatments_map or {}
        cases: list[CaseInput] = []
        for s in subjects:
            try:
                diag = diagnosis_map.get(s.subject_id)
                txs = treatments_map.get(s.subject_id)
                cases.append(cls.subject_to_case_input(s, diag, txs))
            except Exception:
                logger.debug(
                    "Skipping PCDC subject %s during case conversion",
                    s.subject_id, exc_info=True,
                )
        logger.info(
            "PCDC: built %d CaseInputs from %d subjects",
            len(cases), len(subjects),
        )
        return cases

    # ------------------------------------------------------------------
    # Outcome summaries
    # ------------------------------------------------------------------

    @staticmethod
    def summarise_outcomes(
        outcomes: Sequence[PCDCOutcome],
    ) -> dict[str, Any]:
        """Produce aggregate outcome statistics."""
        total = len(outcomes)
        event_types: dict[str, int] = {}
        alive_count = 0
        dead_count = 0
        relapse_count = 0

        for o in outcomes:
            et = o.event_type or "unknown"
            event_types[et] = event_types.get(et, 0) + 1
            status = (o.overall_survival_status or "").lower()
            if status == "alive":
                alive_count += 1
            elif status == "dead":
                dead_count += 1
            if et.lower() in ("relapse", "recurrence"):
                relapse_count += 1

        return {
            "total_outcomes": total,
            "event_types": event_types,
            "alive": alive_count,
            "dead": dead_count,
            "relapse_count": relapse_count,
        }
