"""
Pydantic models for DepMap Portal data.

Represents cell line metadata, gene dependency scores, drug sensitivity,
gene effect measurements, and dataset descriptors from the DepMap project.
"""

from __future__ import annotations

from enum import Enum, unique
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


@unique
class ScreenType(str, Enum):
    """Type of genetic perturbation screen."""
    CRISPR = "crispr"
    RNAI = "rnai"
    COMBINED = "combined"


@unique
class DepMapDataType(str, Enum):
    """Types of datasets available in DepMap."""
    GENE_EFFECT = "gene_effect"
    GENE_DEPENDENCY = "gene_dependency"
    DRUG_SENSITIVITY = "drug_sensitivity"
    CELL_LINE_META = "cell_line_metadata"
    EXPRESSION = "expression"
    COPY_NUMBER = "copy_number"
    MUTATION = "mutation"


class DepMapCellLine(BaseModel):
    """A cell line in the DepMap collection."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    depmap_id: str = Field(..., description="DepMap unique cell line ID (e.g., ACH-000001)")
    cell_line_name: str = Field("", alias="cellLineName")
    stripped_cell_line_name: str = Field("", alias="strippedCellLineName")
    ccle_name: Optional[str] = Field(None, alias="ccleName")
    aliases: list[str] = Field(default_factory=list)
    cosmic_id: Optional[int] = Field(None, alias="cosmicId")
    sanger_id: Optional[str] = Field(None, alias="sangerId")

    # Disease / lineage
    lineage: str = ""
    lineage_subtype: str = Field("", alias="lineageSubtype")
    lineage_sub_subtype: str = Field("", alias="lineageSubSubtype")
    lineage_molecular_subtype: str = Field("", alias="lineageMolecularSubtype")
    primary_disease: str = Field("", alias="primaryDisease")
    disease_subtype: str = Field("", alias="diseaseSubtype")
    oncotree_code: Optional[str] = Field(None, alias="oncotreeCode")
    oncotree_primary_disease: Optional[str] = Field(None, alias="oncotreePrimaryDisease")
    oncotree_subtype: Optional[str] = Field(None, alias="oncotreeSubtype")
    oncotree_lineage: Optional[str] = Field(None, alias="oncotreeLineage")

    # Culture info
    culture_type: Optional[str] = Field(None, alias="cultureType")
    culture_medium: Optional[str] = Field(None, alias="cultureMedium")
    sample_collection_site: Optional[str] = Field(None, alias="sampleCollectionSite")
    sex: Optional[str] = None
    age: Optional[int] = None
    source: Optional[str] = None


class DepMapDependency(BaseModel):
    """A gene dependency score for a cell line or aggregated across a lineage."""
    model_config = ConfigDict(extra="allow")

    gene_symbol: str
    entrez_id: Optional[int] = None
    depmap_id: Optional[str] = None
    cell_line_name: Optional[str] = None
    lineage: Optional[str] = None
    screen_type: ScreenType = ScreenType.CRISPR
    dependency_score: float = Field(0.0, description="Gene effect score; <-0.5 typically essential")
    dependency_probability: Optional[float] = Field(None, description="P(dependent) 0–1")
    is_common_essential: bool = False
    is_strongly_selective: bool = False
    rank_in_lineage: Optional[int] = None


class DepMapDrugSensitivity(BaseModel):
    """Drug sensitivity measurement for a cell line from DepMap/PRISM."""
    model_config = ConfigDict(extra="allow")

    drug_name: str
    drug_id: Optional[str] = None
    depmap_id: str = ""
    cell_line_name: str = ""
    lineage: str = ""
    moa: str = Field("", description="Mechanism of action")
    target: str = Field("", description="Drug target gene(s)")
    dose: Optional[float] = None
    ic50: Optional[float] = Field(None, description="IC50 in micromolar")
    auc: Optional[float] = Field(None, description="Area under dose-response curve")
    ec50: Optional[float] = None
    log2_fold_change: Optional[float] = None
    sensitivity_score: Optional[float] = None
    is_sensitive: bool = False


class DepMapGeneEffect(BaseModel):
    """Gene effect measurement from CRISPR or RNAi screens."""
    model_config = ConfigDict(extra="allow")

    gene_symbol: str
    entrez_id: Optional[int] = None
    depmap_id: str = ""
    cell_line_name: str = ""
    screen_type: ScreenType = ScreenType.CRISPR
    gene_effect: float = Field(0.0, description="Chronos or DEMETER2 score")
    gene_effect_std: Optional[float] = None
    is_dependency: bool = Field(False, description="Below the dependency threshold")


class DepMapDataset(BaseModel):
    """Descriptor for a DepMap release dataset."""
    model_config = ConfigDict(extra="allow")

    dataset_id: str
    name: str = ""
    file_name: str = ""
    release: str = ""
    description: str = ""
    data_type: DepMapDataType = DepMapDataType.GENE_EFFECT
    url: str = ""
    size_bytes: Optional[int] = None
    row_count: Optional[int] = None
    column_count: Optional[int] = None
    date_published: Optional[str] = None
    taiga_id: Optional[str] = None


class DepMapSearchResult(BaseModel):
    """Wrapper for paginated DepMap query results."""
    cell_lines: list[DepMapCellLine] = Field(default_factory=list)
    dependencies: list[DepMapDependency] = Field(default_factory=list)
    drug_sensitivities: list[DepMapDrugSensitivity] = Field(default_factory=list)
    total_count: int = 0
    query_lineage: Optional[str] = None
    query_gene: Optional[str] = None
