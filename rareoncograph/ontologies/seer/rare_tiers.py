"""
SEER Rare Cancer Classification loader and tier manager.

Implements the SEER rare-cancer two-tier classification system derived
from the RARECARE (Surveillance of Rare Cancers in Europe) list.

Tier 1 provides narrow histologic groupings (e.g., 'Epithelial tumours of
salivary gland, major'). Tier 2 provides broader clinical-management
groupings (e.g., 'Head and neck epithelial cancers'). RareOncoGraph uses
both tiers for evaluation stratification and for reasoning at different
levels of disease specificity.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Optional

from rareoncograph.constants import (
    NCI_RARE_INCIDENCE_THRESHOLD,
    OntologySource,
    SEERRareTier,
)
from rareoncograph.ontologies.base import OntologyLoader
from rareoncograph.ontologies.seer.models import (
    SEERRareCancer,
    SEERRareGroup,
    SEERTierMapping,
)
from rareoncograph.types import OntologyNode

logger = logging.getLogger(__name__)

# SEER Rare Cancer Classification — built-in reference data
# Based on RARECARE/SEER rare cancer classification list
BUILT_IN_RARE_GROUPS: dict[str, dict[str, Any]] = {
    # Tier 2 groupings (broader clinical management groups)
    "T2_HEAD_NECK": {
        "tier": 2, "code": "T2_HEAD_NECK",
        "name": "Head and neck epithelial cancers",
        "tier1_groups": ["T1_SALIVARY", "T1_LIP_ORAL", "T1_NASOPHARYNX", "T1_HYPOPHARYNX",
                         "T1_OROPHARYNX", "T1_LARYNX", "T1_NASAL_SINUS"],
    },
    "T2_DIGESTIVE": {
        "tier": 2, "code": "T2_DIGESTIVE",
        "name": "Rare digestive tract cancers",
        "tier1_groups": ["T1_SMALL_BOWEL", "T1_APPENDIX", "T1_ANAL", "T1_BILIARY",
                         "T1_GALLBLADDER", "T1_PERITONEAL"],
    },
    "T2_THORACIC": {
        "tier": 2, "code": "T2_THORACIC",
        "name": "Rare thoracic cancers",
        "tier1_groups": ["T1_PLEURAL_MESO", "T1_THYMOMA", "T1_TRACHEA", "T1_MEDIASTINAL"],
    },
    "T2_UROGENITAL": {
        "tier": 2, "code": "T2_UROGENITAL",
        "name": "Rare urogenital cancers",
        "tier1_groups": ["T1_PENILE", "T1_URETHRAL", "T1_TESTICULAR_NONGERM",
                         "T1_ADRENOCORTICAL", "T1_PHEOCHROMOCYTOMA"],
    },
    "T2_GYNECOLOGICAL": {
        "tier": 2, "code": "T2_GYNECOLOGICAL",
        "name": "Rare gynecological cancers",
        "tier1_groups": ["T1_VULVAR", "T1_VAGINAL", "T1_FALLOPIAN",
                         "T1_UTERINE_SARCOMA", "T1_GESTATIONAL_TROPH"],
    },
    "T2_CNS": {
        "tier": 2, "code": "T2_CNS",
        "name": "CNS tumors",
        "tier1_groups": ["T1_ASTROCYTIC", "T1_OLIGODENDROGLIAL", "T1_EPENDYMAL",
                         "T1_EMBRYONAL_CNS", "T1_MENINGEAL", "T1_CRANIAL_NERVE",
                         "T1_PITUITARY", "T1_PINEAL"],
    },
    "T2_BONE_SOFT_TISSUE": {
        "tier": 2, "code": "T2_BONE_SOFT_TISSUE",
        "name": "Bone and soft tissue sarcomas",
        "tier1_groups": ["T1_OSTEOSARCOMA", "T1_CHONDROSARCOMA", "T1_EWING",
                         "T1_LIPOSARCOMA", "T1_LEIOMYOSARCOMA", "T1_SYNOVIAL",
                         "T1_RHABDOMYOSARCOMA", "T1_GIST", "T1_ANGIOSARCOMA"],
    },
    "T2_SKIN": {
        "tier": 2, "code": "T2_SKIN",
        "name": "Rare skin cancers",
        "tier1_groups": ["T1_MERKEL", "T1_ADNEXAL", "T1_MELANOMA_MUCOSAL",
                         "T1_MELANOMA_UVEAL"],
    },
    "T2_ENDOCRINE": {
        "tier": 2, "code": "T2_ENDOCRINE",
        "name": "Rare endocrine cancers",
        "tier1_groups": ["T1_THYROID_MEDULLARY", "T1_THYROID_ANAPLASTIC",
                         "T1_PARATHYROID", "T1_ADRENOCORTICAL"],
    },
    "T2_PEDIATRIC": {
        "tier": 2, "code": "T2_PEDIATRIC",
        "name": "Pediatric cancers (all rare by definition)",
        "tier1_groups": ["T1_NEUROBLASTOMA", "T1_RETINOBLASTOMA", "T1_WILMS",
                         "T1_HEPATOBLASTOMA", "T1_PEDIATRIC_BRAIN",
                         "T1_PEDIATRIC_SARCOMA", "T1_PEDIATRIC_LEUKEMIA"],
    },
    "T2_EYE": {
        "tier": 2, "code": "T2_EYE",
        "name": "Rare eye cancers",
        "tier1_groups": ["T1_MELANOMA_UVEAL", "T1_RETINOBLASTOMA",
                         "T1_CONJUNCTIVAL", "T1_LACRIMAL"],
    },
}


class SEERRareClassification(OntologyLoader):
    """SEER Rare Cancer Classification system.

    Implements the two-tier classification system for rare cancers:
    - Tier 1: Narrow histologic groupings
    - Tier 2: Broader clinical-management groupings

    Used for:
    1. Classifying input cases as rare or common.
    2. Stratifying evaluation holdout sets.
    3. Determining the appropriate level of reasoning granularity.
    """

    def __init__(
        self,
        data_file: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(OntologySource.SEER_RARE)
        self._data_file = data_file
        self._cache_dir = cache_dir
        self._cancers: dict[str, SEERRareCancer] = {}
        self._tier1_groups: dict[str, SEERRareGroup] = {}
        self._tier2_groups: dict[str, SEERRareGroup] = {}
        self._morphology_index: dict[str, list[str]] = {}
        self._topography_index: dict[str, list[str]] = {}

    @property
    def cancers(self) -> dict[str, SEERRareCancer]:
        return self._cancers

    @property
    def tier1_groups(self) -> dict[str, SEERRareGroup]:
        return self._tier1_groups

    @property
    def tier2_groups(self) -> dict[str, SEERRareGroup]:
        return self._tier2_groups

    async def load(self) -> None:
        """Load SEER rare cancer classification."""
        logger.info("Loading SEER rare cancer classification...")

        # If a data file is provided, load from it
        if self._data_file and self._data_file.exists():
            self._load_from_file(self._data_file)
        else:
            # Use built-in reference data
            self._load_builtin()

        # Build generic OntologyNode index
        for name, cancer in self._cancers.items():
            tier_code = cancer.tier1.tier_group_code if cancer.tier1 else ""
            self._nodes[name] = OntologyNode(
                code=name,
                label=cancer.name,
                source=OntologySource.SEER_RARE,
                parent_code=tier_code,
                children_codes=[],
                synonyms=[],
                definition=f"SEER Rare: T1={cancer.narrowest_tier_group}, T2={cancer.broadest_tier_group}",
                depth=2 if cancer.tier1 else 1,
                is_leaf=True,
            )

        # Build indexes
        self._build_indexes()
        self._loaded = True
        logger.info(
            "SEER loaded: %d rare cancers, %d tier-1 groups, %d tier-2 groups",
            len(self._cancers), len(self._tier1_groups), len(self._tier2_groups),
        )

    def _load_builtin(self) -> None:
        """Load built-in SEER rare tier reference data."""
        for group_code, group_data in BUILT_IN_RARE_GROUPS.items():
            tier_num = group_data["tier"]
            group = SEERRareGroup(
                tier=SEERRareTier(tier_num),
                group_code=group_code,
                group_name=group_data["name"],
                member_count=len(group_data.get("tier1_groups", [])),
            )
            if tier_num == 1:
                self._tier1_groups[group_code] = group
            else:
                self._tier2_groups[group_code] = group
                for t1_code in group_data.get("tier1_groups", []):
                    if t1_code not in self._tier1_groups:
                        self._tier1_groups[t1_code] = SEERRareGroup(
                            tier=SEERRareTier.TIER_1,
                            group_code=t1_code,
                            group_name=t1_code.replace("T1_", "").replace("_", " ").title(),
                            parent_group=group_code,
                        )

    def _load_from_file(self, filepath: Path) -> None:
        """Load SEER rare cancer data from a CSV file."""
        try:
            with open(filepath, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cancer = self._parse_csv_row(row)
                    if cancer:
                        self._cancers[cancer.name] = cancer
        except Exception as e:
            logger.error("Failed to load SEER file %s: %s", filepath, e)

    def _parse_csv_row(self, row: dict[str, str]) -> Optional[SEERRareCancer]:
        """Parse a CSV row into a SEERRareCancer."""
        name = row.get("cancer_name", "").strip()
        if not name:
            return None

        morphology = [
            m.strip() for m in row.get("icd_o_3_morphology", "").split(";") if m.strip()
        ]
        topography = [
            t.strip() for t in row.get("icd_o_3_topography", "").split(";") if t.strip()
        ]

        incidence_str = row.get("incidence_per_100k", "")
        incidence = float(incidence_str) if incidence_str else None

        tier1 = None
        t1_group = row.get("tier1_group", "").strip()
        if t1_group:
            tier1 = SEERTierMapping(
                tier=SEERRareTier.TIER_1,
                tier_group=t1_group,
                tier_group_code=row.get("tier1_code", ""),
                incidence_per_100k=incidence,
                is_rare=incidence < NCI_RARE_INCIDENCE_THRESHOLD if incidence else True,
            )

        tier2 = None
        t2_group = row.get("tier2_group", "").strip()
        if t2_group:
            tier2 = SEERTierMapping(
                tier=SEERRareTier.TIER_2,
                tier_group=t2_group,
                tier_group_code=row.get("tier2_code", ""),
            )

        return SEERRareCancer(
            name=name,
            icd_o_3_morphology=morphology,
            icd_o_3_topography=topography,
            tier1=tier1,
            tier2=tier2,
            annual_incidence_per_100k=incidence,
            rarecare_entity=row.get("rarecare_entity", ""),
            seer_site_recode=row.get("seer_site_recode", ""),
        )

    def _build_indexes(self) -> None:
        """Build morphology and topography lookup indexes."""
        for name, cancer in self._cancers.items():
            for morph in cancer.icd_o_3_morphology:
                self._morphology_index.setdefault(morph, []).append(name)
            for topo in cancer.icd_o_3_topography:
                self._topography_index.setdefault(topo, []).append(name)

    def classify(
        self,
        morphology: Optional[str] = None,
        topography: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Optional[SEERRareCancer]:
        """Classify a cancer as rare or common using SEER tiers.

        Args:
            morphology: ICD-O-3 morphology code.
            topography: ICD-O-3 topography code.
            name: Cancer name for fuzzy matching.

        Returns:
            SEERRareCancer if classified, None if no match.
        """
        # Direct name match
        if name and name in self._cancers:
            return self._cancers[name]

        # Morphology + topography match
        candidates: set[str] = set()
        if morphology and morphology in self._morphology_index:
            candidates.update(self._morphology_index[morphology])
        if topography and topography in self._topography_index:
            topo_matches = set(self._topography_index[topography])
            if candidates:
                candidates &= topo_matches
            else:
                candidates = topo_matches

        if candidates:
            return self._cancers[next(iter(candidates))]

        # Fuzzy name match
        if name:
            name_lower = name.lower()
            for cname, cancer in self._cancers.items():
                if name_lower in cname.lower() or cname.lower() in name_lower:
                    return cancer

        return None

    def is_rare(
        self, morphology: Optional[str] = None, topography: Optional[str] = None, name: Optional[str] = None
    ) -> bool:
        """Check if a cancer is classified as rare by SEER."""
        cancer = self.classify(morphology=morphology, topography=topography, name=name)
        return cancer.is_rare if cancer else False

    def get_tier1_group(self, group_code: str) -> Optional[SEERRareGroup]:
        return self._tier1_groups.get(group_code)

    def get_tier2_group(self, group_code: str) -> Optional[SEERRareGroup]:
        return self._tier2_groups.get(group_code)

    def get_holdout_strata(self) -> dict[str, list[str]]:
        """Get SEER tier-based holdout strata for evaluation.

        Returns a dict mapping tier-2 group codes to lists of cancer names,
        enabling stratified holdout set creation for evaluation.
        """
        strata: dict[str, list[str]] = {}
        for name, cancer in self._cancers.items():
            tier2_code = cancer.tier2.tier_group_code if cancer.tier2 else "UNCLASSIFIED"
            strata.setdefault(tier2_code, []).append(name)
        return strata
