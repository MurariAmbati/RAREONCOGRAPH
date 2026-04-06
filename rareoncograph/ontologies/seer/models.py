"""
SEER Rare Cancer Classification data models.

SEER's Rare Cancer Classification is based on the RARECARE list and
uses a two-tier structure: Tier 1 (narrow histologic grouping) and
Tier 2 (broader clinical-management grouping).
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from rareoncograph.constants import SEERRareTier


class SEERTierMapping(BaseModel):
    """Mapping of a cancer to a SEER rare tier."""
    tier: SEERRareTier
    tier_group: str  # Group within the tier
    tier_group_code: str = ""
    incidence_per_100k: Optional[float] = None
    is_rare: bool = True


class SEERRareCancer(BaseModel):
    """A cancer entry in the SEER Rare Cancer Classification.

    Each entry has both a Tier 1 (narrow) and Tier 2 (broad) classification,
    ICD-O-3 morphology and topography codes, and incidence data.

    Attributes:
        name: Display name of the cancer.
        icd_o_3_morphology: ICD-O-3 morphology codes.
        icd_o_3_topography: ICD-O-3 topography codes.
        tier1: Tier 1 (narrow) classification.
        tier2: Tier 2 (broad) classification.
        annual_incidence_per_100k: Incidence rate per 100,000.
        rarecare_entity: RARECARE entity code/name.
        seer_site_recode: SEER site recode value.
    """
    name: str
    icd_o_3_morphology: list[str] = Field(default_factory=list)
    icd_o_3_topography: list[str] = Field(default_factory=list)
    tier1: Optional[SEERTierMapping] = None
    tier2: Optional[SEERTierMapping] = None
    annual_incidence_per_100k: Optional[float] = None
    annual_cases_usa: Optional[int] = None
    rarecare_entity: str = ""
    seer_site_recode: str = ""
    is_rare_tier1: bool = True
    is_rare_tier2: bool = True

    @property
    def is_rare(self) -> bool:
        """Whether this cancer is rare at any tier."""
        return self.is_rare_tier1 or self.is_rare_tier2

    @property
    def narrowest_tier_group(self) -> str:
        """Return the narrowest (Tier 1) group name."""
        if self.tier1:
            return self.tier1.tier_group
        return ""

    @property
    def broadest_tier_group(self) -> str:
        """Return the broadest (Tier 2) group name."""
        if self.tier2:
            return self.tier2.tier_group
        return ""


class SEERRareGroup(BaseModel):
    """A grouping in the SEER rare classification."""
    tier: SEERRareTier
    group_code: str
    group_name: str
    member_count: int = 0
    incidence_per_100k: Optional[float] = None
    parent_group: Optional[str] = None
    members: list[str] = Field(default_factory=list)
