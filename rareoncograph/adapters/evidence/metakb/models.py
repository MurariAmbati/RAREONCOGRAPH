"""
Pydantic v2 models for the VICC Meta-Knowledgebase.

Covers harmonised variations, therapy statements, diseases, and
cross-source evidence records aggregated from CIViC, OncoKB,
MOAlmanac, and CancerGenomeInterpreter.
"""

from __future__ import annotations

import datetime
from enum import Enum, unique
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


@unique
class MetaKBSourceName(str, Enum):
    """Known source knowledgebases aggregated by MetaKB."""
    CIVIC = "civic"
    ONCOKB = "oncokb"
    MOALMANAC = "moalmanac"
    CGI = "cancergenomeinterpreter"


@unique
class MetaKBStatementDirection(str, Enum):
    """Direction of a therapy-response statement."""
    SUPPORTS = "supports"
    DOES_NOT_SUPPORT = "does_not_support"


@unique
class MetaKBEvidenceLevel(str, Enum):
    """Harmonised evidence levels in MetaKB."""
    LEVEL_A = "A"
    LEVEL_B = "B"
    LEVEL_C = "C"
    LEVEL_D = "D"


class MetaKBVariation(BaseModel):
    """A normalised genomic variation in MetaKB.

    MetaKB uses the GA4GH Variation Representation Spec (VRS) for
    normalised variant representation.
    """
    model_config = ConfigDict(populate_by_name=True)

    id: str = ""
    label: str = ""
    gene_symbol: str = ""
    gene_id: Optional[str] = None  # HGNC or Entrez
    hgvs: Optional[str] = None
    variant_type: str = ""
    vrs_id: Optional[str] = None  # GA4GH VRS ID
    source_ids: dict[str, str] = Field(default_factory=dict)  # source → source-specific variant ID
    extensions: dict[str, Any] = Field(default_factory=dict)


class MetaKBDisease(BaseModel):
    """A normalised disease in MetaKB."""
    model_config = ConfigDict(populate_by_name=True)

    id: str = ""
    label: str = ""
    mondo_id: Optional[str] = None
    doid: Optional[str] = None
    oncotree_code: Optional[str] = None


class MetaKBTherapy(BaseModel):
    """A normalised therapy in MetaKB."""
    model_config = ConfigDict(populate_by_name=True)

    id: str = ""
    label: str = ""
    ncit_id: Optional[str] = None
    rxnorm_id: Optional[str] = None
    aliases: list[str] = Field(default_factory=list)
    therapy_type: str = ""  # targeted, chemo, immuno, etc.


class MetaKBStatement(BaseModel):
    """A harmonised evidence statement from MetaKB.

    Represents a single interpretive claim about a variation in a
    disease context, linking to therapy, evidence level, and the
    originating knowledgebase.
    """
    model_config = ConfigDict(populate_by_name=True)

    id: str = ""
    description: str = ""
    direction: MetaKBStatementDirection = MetaKBStatementDirection.SUPPORTS
    evidence_level: MetaKBEvidenceLevel = MetaKBEvidenceLevel.LEVEL_D

    variation: Optional[MetaKBVariation] = None
    disease: Optional[MetaKBDisease] = None
    therapies: list[MetaKBTherapy] = Field(default_factory=list)

    source_knowledgebase: MetaKBSourceName = MetaKBSourceName.CIVIC
    source_id: str = ""
    source_url: str = ""

    evidence_type: str = ""  # predictive, prognostic, diagnostic
    clinical_significance: str = ""
    method: str = ""
    supported_by: list[str] = Field(default_factory=list)  # PubMed IDs, etc.

    last_updated: Optional[datetime.datetime] = None
