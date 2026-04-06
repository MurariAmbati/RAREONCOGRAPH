"""
DiagnosisResolver — resolve raw diagnosis text or codes to a unified DiseaseIdentity.

Handles abbreviations, misspellings (Levenshtein distance), synonyms, ICD-O-3
morphology + topography decoding, and WHO classification mapping.  Delegates
cross-ontology resolution to the ontologies.unifier subsystem.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from rareoncograph.constants import OntologySource, PEDIATRIC_AGE_CUTOFF
from rareoncograph.exceptions import DiagnosisResolutionError
from rareoncograph.types import DiseaseIdentity, ConfidenceScore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ICD-O-3 morphology code → description lookup (subset of common values)
# ---------------------------------------------------------------------------

_ICDO3_MORPHOLOGY: dict[str, str] = {
    "8000": "Neoplasm, NOS",
    "8010": "Carcinoma, NOS",
    "8020": "Undifferentiated carcinoma",
    "8041": "Small cell carcinoma",
    "8046": "Non-small cell carcinoma",
    "8050": "Papillary carcinoma, NOS",
    "8070": "Squamous cell carcinoma, NOS",
    "8140": "Adenocarcinoma, NOS",
    "8170": "Hepatocellular carcinoma",
    "8200": "Adenoid cystic carcinoma",
    "8240": "Carcinoid tumour, NOS",
    "8260": "Papillary adenocarcinoma, NOS",
    "8310": "Clear cell adenocarcinoma",
    "8312": "Renal cell carcinoma",
    "8380": "Endometrioid carcinoma",
    "8440": "Cystadenocarcinoma, NOS",
    "8460": "Serous papillary cystadenocarcinoma",
    "8470": "Mucinous cystadenocarcinoma",
    "8480": "Mucinous adenocarcinoma",
    "8500": "Infiltrating duct carcinoma",
    "8510": "Medullary carcinoma, NOS",
    "8520": "Lobular carcinoma, NOS",
    "8560": "Adenosquamous carcinoma",
    "8570": "Adenocarcinoma with mixed subtypes",
    "8580": "Thymoma, NOS",
    "8680": "Paraganglioma, NOS",
    "8700": "Pheochromocytoma",
    "8720": "Melanoma, NOS",
    "8800": "Sarcoma, NOS",
    "8810": "Fibrosarcoma, NOS",
    "8830": "Malignant fibrous histiocytoma",
    "8850": "Liposarcoma, NOS",
    "8890": "Leiomyosarcoma, NOS",
    "8900": "Rhabdomyosarcoma, NOS",
    "8910": "Embryonal rhabdomyosarcoma",
    "8920": "Alveolar rhabdomyosarcoma",
    "8930": "Endometrial stromal sarcoma",
    "8940": "Mixed tumour, malignant",
    "8960": "Nephroblastoma (Wilms tumour)",
    "8963": "Malignant rhabdoid tumour",
    "8964": "Clear cell sarcoma of the kidney",
    "9040": "Synovial sarcoma, NOS",
    "9050": "Mesothelioma, NOS",
    "9060": "Dysgerminoma / Seminoma",
    "9064": "Germinoma",
    "9070": "Embryonal carcinoma",
    "9080": "Teratoma, malignant",
    "9100": "Choriocarcinoma",
    "9120": "Hemangiosarcoma",
    "9130": "Hemangioendothelioma, malignant",
    "9140": "Kaposi sarcoma",
    "9180": "Osteosarcoma, NOS",
    "9220": "Chondrosarcoma, NOS",
    "9240": "Mesenchymal chondrosarcoma",
    "9260": "Ewing sarcoma",
    "9364": "PNET",
    "9380": "Glioma, NOS",
    "9400": "Astrocytoma, NOS",
    "9401": "Anaplastic astrocytoma",
    "9440": "Glioblastoma",
    "9450": "Oligodendroglioma",
    "9470": "Medulloblastoma, NOS",
    "9473": "PNET, CNS",
    "9500": "Neuroblastoma, NOS",
    "9530": "Meningioma, NOS",
    "9540": "Malignant peripheral nerve sheath tumour",
    "9590": "Lymphoma, NOS",
    "9650": "Hodgkin lymphoma, NOS",
    "9670": "Small lymphocytic lymphoma",
    "9680": "Diffuse large B-cell lymphoma",
    "9690": "Follicular lymphoma, NOS",
    "9714": "Anaplastic large cell lymphoma",
    "9727": "Precursor T-lymphoblastic lymphoma",
    "9728": "Precursor B-lymphoblastic lymphoma",
    "9731": "Plasmacytoma / Myeloma",
    "9740": "Mast cell tumour",
    "9800": "Leukemia, NOS",
    "9823": "B-cell chronic lymphocytic leukemia",
    "9860": "Myeloid leukemia, NOS",
    "9861": "AML, NOS",
    "9896": "AML with t(8;21)",
    "9920": "Therapy-related myeloid neoplasms",
    "9945": "Chronic myelomonocytic leukemia",
    "9946": "Juvenile myelomonocytic leukemia",
    "9950": "Polycythemia vera",
    "9975": "Myeloproliferative neoplasm, NOS",
}

# ICD-O-3 topography → site label (subset)
_ICDO3_TOPOGRAPHY: dict[str, str] = {
    "C00": "Lip", "C01": "Base of tongue", "C02": "Other tongue",
    "C07": "Parotid gland", "C09": "Tonsil", "C10": "Oropharynx",
    "C11": "Nasopharynx", "C15": "Esophagus", "C16": "Stomach",
    "C17": "Small intestine", "C18": "Colon", "C19": "Rectosigmoid",
    "C20": "Rectum", "C22": "Liver", "C23": "Gallbladder",
    "C24": "Biliary tract", "C25": "Pancreas", "C30": "Nasal cavity",
    "C31": "Paranasal sinuses", "C32": "Larynx", "C34": "Lung",
    "C37": "Thymus", "C38": "Heart/mediastinum/pleura",
    "C40": "Bones of limbs", "C41": "Bones (other)", "C42": "Hematopoietic",
    "C44": "Skin", "C48": "Retroperitoneum/peritoneum",
    "C49": "Connective/soft tissue", "C50": "Breast",
    "C51": "Vulva", "C52": "Vagina", "C53": "Cervix",
    "C54": "Uterus corpus", "C55": "Uterus, NOS", "C56": "Ovary",
    "C61": "Prostate", "C62": "Testis",
    "C64": "Kidney", "C65": "Renal pelvis", "C67": "Bladder",
    "C69": "Eye", "C70": "Meninges", "C71": "Brain",
    "C72": "Spinal cord/CNS", "C73": "Thyroid", "C74": "Adrenal gland",
    "C75": "Other endocrine", "C76": "Other ill-defined sites",
    "C80": "Unknown primary",
}

# Behaviour code suffix
_BEHAVIOUR_CODE: dict[str, str] = {
    "0": "benign",
    "1": "uncertain_behaviour",
    "2": "in_situ",
    "3": "malignant_primary",
    "6": "malignant_metastatic",
    "9": "malignant_uncertain_primary_metastatic",
}

# Common abbreviations found in diagnostic labels
_ABBREVIATION_MAP: dict[str, str] = {
    "NOS": "not otherwise specified",
    "SCC": "squamous cell carcinoma",
    "ADC": "adenocarcinoma",
    "NSCLC": "non-small cell lung carcinoma",
    "SCLC": "small cell lung carcinoma",
    "HCC": "hepatocellular carcinoma",
    "RCC": "renal cell carcinoma",
    "CRC": "colorectal carcinoma",
    "GIST": "gastrointestinal stromal tumour",
    "DLBCL": "diffuse large B-cell lymphoma",
    "AML": "acute myeloid leukemia",
    "ALL": "acute lymphoblastic leukemia",
    "CML": "chronic myeloid leukemia",
    "CLL": "chronic lymphocytic leukemia",
    "NHL": "non-Hodgkin lymphoma",
    "HL": "Hodgkin lymphoma",
    "GBM": "glioblastoma multiforme",
    "MPNST": "malignant peripheral nerve sheath tumour",
    "MFH": "malignant fibrous histiocytoma",
    "PNET": "primitive neuroectodermal tumour",
    "NET": "neuroendocrine tumour",
    "NEC": "neuroendocrine carcinoma",
    "ACC": "adrenocortical carcinoma",
    "MTC": "medullary thyroid carcinoma",
    "PTC": "papillary thyroid carcinoma",
    "FTC": "follicular thyroid carcinoma",
    "ATC": "anaplastic thyroid carcinoma",
    "PDAC": "pancreatic ductal adenocarcinoma",
    "IDC": "invasive ductal carcinoma",
    "ILC": "invasive lobular carcinoma",
    "TNBC": "triple-negative breast cancer",
    "HGSOC": "high-grade serous ovarian carcinoma",
    "LGSOC": "low-grade serous ovarian carcinoma",
    "ccRCC": "clear cell renal cell carcinoma",
    "pRCC": "papillary renal cell carcinoma",
    "chRCC": "chromophobe renal cell carcinoma",
    "UPS": "undifferentiated pleomorphic sarcoma",
}


# ---------------------------------------------------------------------------
# Levenshtein distance (pure-Python, no external dependency)
# ---------------------------------------------------------------------------

def _levenshtein(s1: str, s2: str) -> int:
    """Compute edit distance between two strings."""
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insert = prev_row[j + 1] + 1
            delete = curr_row[j] + 1
            replace = prev_row[j] + (0 if c1 == c2 else 1)
            curr_row.append(min(insert, delete, replace))
        prev_row = curr_row
    return prev_row[-1]


def _normalized_distance(s1: str, s2: str) -> float:
    """Levenshtein distance normalised to [0, 1]."""
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 0.0
    return _levenshtein(s1, s2) / max_len


# ---------------------------------------------------------------------------
# DiagnosisResolver
# ---------------------------------------------------------------------------

class DiagnosisResolver:
    """Resolve raw diagnosis text/codes to a unified DiseaseIdentity.

    Resolution pipeline:
    1. Try direct code lookup via the ontology unifier.
    2. Expand abbreviations in the raw text.
    3. Decode ICD-O-3 morphology + topography codes.
    4. Try synonym / alias match.
    5. Fuzzy match via Levenshtein on all loaded ontology labels.
    6. Build a DiseaseIdentity from the best match and cross-map.

    Args:
        identity_resolver: A DiseaseIdentityResolver from ontologies.unifier.
        fuzzy_threshold: Maximum normalised Levenshtein distance (0–1) to
            accept a fuzzy match.  Default 0.25.
    """

    def __init__(
        self,
        identity_resolver: Any,  # ontologies.unifier.disease_identity.DiseaseIdentityResolver
        *,
        fuzzy_threshold: float = 0.25,
        expand_abbreviations: bool = True,
    ) -> None:
        self._resolver = identity_resolver
        self._fuzzy_threshold = fuzzy_threshold
        self._expand_abbreviations = expand_abbreviations
        self._synonym_index: dict[str, str] = {}       # lowercase label -> canonical code
        self._label_index: dict[str, str] = {}          # lowercase label -> canonical code
        self._code_label: dict[str, str] = {}           # code -> primary label
        self._initialized = False

    # ------------------------------------------------------------------
    # Index building (call once ontologies are loaded)
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Build internal search indices from the ontology registry.

        Must be called after all ontology loaders have finished loading.
        """
        registry = self._resolver._registry  # OntologyRegistry
        for src in OntologySource:
            loader = registry.get_loader(src) if hasattr(registry, "get_loader") else None
            if loader is None or not loader.is_loaded:
                continue
            for node in (loader.get_all_nodes() if hasattr(loader, "get_all_nodes") else []):
                code_key = f"{src.value}:{node.code}"
                label_lower = node.label.lower().strip()
                self._label_index[label_lower] = code_key
                self._code_label[code_key] = node.label
                for syn in node.synonyms:
                    syn_lower = syn.lower().strip()
                    if syn_lower not in self._synonym_index:
                        self._synonym_index[syn_lower] = code_key
        self._initialized = True
        logger.info(
            "DiagnosisResolver initialized: %d labels, %d synonyms",
            len(self._label_index),
            len(self._synonym_index),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def resolve(
        self,
        raw_text: Optional[str] = None,
        code: Optional[str] = None,
        source: Optional[OntologySource] = None,
        morphology: Optional[str] = None,
        topography: Optional[str] = None,
        age: Optional[int] = None,
    ) -> DiseaseIdentity:
        """Resolve to a unified DiseaseIdentity.

        Args:
            raw_text: Free-text diagnosis string.
            code: Ontology code (OncoTree, NCIt, …).
            source: Ontology system the code belongs to.
            morphology: ICD-O-3 morphology code (e.g., '8140/3').
            topography: ICD-O-3 topography code (e.g., 'C34').
            age: Patient age (used to flag pediatric).

        Returns:
            DiseaseIdentity.

        Raises:
            DiagnosisResolutionError if no match can be found.
        """
        # -- Step 1: Direct code resolution via unifier --
        if code:
            try:
                identity = await self._resolver.resolve(
                    code=code, source=source, morphology=morphology, topography=topography,
                )
                if identity:
                    identity = self._enrich_with_age(identity, age)
                    return identity
            except Exception:
                logger.debug("Direct code resolution failed for %s", code)

        # -- Step 2: ICD-O-3 morphology + topography decoding --
        if morphology:
            identity = await self._resolve_icdo3(morphology, topography, age)
            if identity:
                return identity

        # -- Step 3: Expand abbreviations and try text lookup --
        if raw_text:
            expanded = self._expand(raw_text) if self._expand_abbreviations else raw_text
            identity = await self._resolve_text(expanded, age)
            if identity:
                return identity

        raise DiagnosisResolutionError(
            f"Cannot resolve diagnosis: text={raw_text!r}, code={code!r}, "
            f"morphology={morphology!r}, topography={topography!r}",
        )

    # ------------------------------------------------------------------
    # ICD-O-3 resolution
    # ------------------------------------------------------------------

    async def _resolve_icdo3(
        self,
        morphology: str,
        topography: Optional[str],
        age: Optional[int],
    ) -> Optional[DiseaseIdentity]:
        """Decode ICD-O-3 morphology/topography and attempt resolution."""
        morph_clean = morphology.strip().replace(" ", "")
        morph_base = morph_clean.split("/")[0][:4]
        behaviour = morph_clean.split("/")[1] if "/" in morph_clean else None

        morph_label = _ICDO3_MORPHOLOGY.get(morph_base)
        if not morph_label:
            logger.debug("Unknown ICD-O-3 morphology code: %s", morph_base)
            return None

        topo_label = None
        topo_clean = None
        if topography:
            topo_clean = topography.strip().upper()
            # Truncate to 3-char section code (e.g., C34.1 -> C34)
            topo_section = topo_clean.split(".")[0][:3]
            topo_label = _ICDO3_TOPOGRAPHY.get(topo_section)

        # Build a composite name for text-based resolution
        label_parts = [morph_label]
        if topo_label:
            label_parts.append(f"of {topo_label}")
        if behaviour and behaviour in _BEHAVIOUR_CODE:
            label_parts.append(f"({_BEHAVIOUR_CODE[behaviour]})")
        composite_label = " ".join(label_parts)

        # Attempt resolution via unifier with ICD-O-3 codes
        try:
            identity = await self._resolver.resolve(
                name=composite_label,
                morphology=morphology,
                topography=topo_clean,
            )
            if identity:
                identity = self._enrich_with_icdo3(identity, morphology, topo_clean)
                identity = self._enrich_with_age(identity, age)
                return identity
        except Exception:
            logger.debug("ICD-O-3 composite resolution failed: %s", composite_label)

        # Fall back to text matching on the composite label
        return await self._resolve_text(composite_label, age)

    # ------------------------------------------------------------------
    # Text-based resolution (synonym, label, fuzzy)
    # ------------------------------------------------------------------

    async def _resolve_text(
        self,
        text: str,
        age: Optional[int],
    ) -> Optional[DiseaseIdentity]:
        """Attempt matching text against labels, synonyms, and fuzzy search."""
        normalized = text.lower().strip()

        # Exact label match
        if normalized in self._label_index:
            code_key = self._label_index[normalized]
            return await self._resolve_from_code_key(code_key, age)

        # Synonym match
        if normalized in self._synonym_index:
            code_key = self._synonym_index[normalized]
            return await self._resolve_from_code_key(code_key, age)

        # Try the ontology unifier's free-text resolve
        try:
            identity = await self._resolver.resolve(name=text)
            if identity:
                identity = self._enrich_with_age(identity, age)
                return identity
        except Exception:
            pass

        # Fuzzy match over all labels
        best_match: Optional[str] = None
        best_dist = 1.0
        for label, code_key in self._label_index.items():
            dist = _normalized_distance(normalized, label)
            if dist < best_dist:
                best_dist = dist
                best_match = code_key

        if best_match is not None and best_dist <= self._fuzzy_threshold:
            logger.info(
                "Fuzzy match for '%s' -> '%s' (dist=%.3f)",
                text, self._code_label.get(best_match, best_match), best_dist,
            )
            return await self._resolve_from_code_key(best_match, age)

        return None

    async def _resolve_from_code_key(
        self, code_key: str, age: Optional[int],
    ) -> Optional[DiseaseIdentity]:
        """Resolve from an internal 'source:code' key."""
        parts = code_key.split(":", 1)
        if len(parts) != 2:
            return None
        src_str, code = parts
        try:
            src = OntologySource(src_str)
        except ValueError:
            return None
        try:
            identity = await self._resolver.resolve(code=code, source=src)
            identity = self._enrich_with_age(identity, age)
            return identity
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Abbreviation expansion
    # ------------------------------------------------------------------

    def _expand(self, text: str) -> str:
        """Expand known abbreviations in diagnostic text."""
        result = text
        for abbr, full in _ABBREVIATION_MAP.items():
            # Only replace whole-word occurrences (case-insensitive)
            pattern = rf"\b{re.escape(abbr)}\b"
            if re.search(pattern, result, flags=re.IGNORECASE):
                result = re.sub(pattern, full, result, flags=re.IGNORECASE)
        return result

    # ------------------------------------------------------------------
    # Enrichment helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _enrich_with_age(identity: DiseaseIdentity, age: Optional[int]) -> DiseaseIdentity:
        """Flag pediatric status based on age."""
        if age is not None and age < PEDIATRIC_AGE_CUTOFF:
            identity.is_pediatric = True
        return identity

    @staticmethod
    def _enrich_with_icdo3(
        identity: DiseaseIdentity,
        morphology: Optional[str],
        topography: Optional[str],
    ) -> DiseaseIdentity:
        """Set ICD-O-3 fields on the identity if not already present."""
        if morphology and not identity.icd_o_3_morphology:
            identity.icd_o_3_morphology = morphology
        if topography and not identity.icd_o_3_topography:
            identity.icd_o_3_topography = topography
        return identity

    # ------------------------------------------------------------------
    # Batch resolution
    # ------------------------------------------------------------------

    async def resolve_batch(
        self,
        cases: list[dict[str, Any]],
        *,
        text_key: str = "diagnosis",
        code_key: str = "diagnosis_code",
        source_key: str = "ontology_source",
        morph_key: str = "morphology",
        topo_key: str = "topography",
        age_key: str = "age",
    ) -> list[tuple[dict[str, Any], Optional[DiseaseIdentity], Optional[str]]]:
        """Resolve diagnoses for a batch of case dicts.

        Returns list of (case_dict, DiseaseIdentity | None, error_message | None).
        """
        results: list[tuple[dict[str, Any], Optional[DiseaseIdentity], Optional[str]]] = []
        for case in cases:
            try:
                identity = await self.resolve(
                    raw_text=case.get(text_key),
                    code=case.get(code_key),
                    source=OntologySource(case[source_key]) if case.get(source_key) else None,
                    morphology=case.get(morph_key),
                    topography=case.get(topo_key),
                    age=case.get(age_key),
                )
                results.append((case, identity, None))
            except DiagnosisResolutionError as exc:
                results.append((case, None, str(exc)))
            except Exception as exc:
                results.append((case, None, f"Unexpected error: {exc}"))
        return results
