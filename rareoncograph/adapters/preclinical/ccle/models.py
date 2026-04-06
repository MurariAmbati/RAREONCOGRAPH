"""
Pydantic models for Cancer Cell Line Encyclopedia (CCLE) data.

Represents cell line metadata, somatic mutations, gene expression values,
and drug-response measurements from the CCLE project hosted via DepMap.
"""

from __future__ import annotations

from enum import Enum, unique
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


@unique
class ExpressionUnit(str, Enum):
    """Units for gene expression measurements."""
    TPM = "tpm"
    LOG2_TPM = "log2_tpm"
    RPKM = "rpkm"
    COUNTS = "counts"


class CCLECellLine(BaseModel):
    """A cell line record from CCLE with lineage and culture metadata."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    depmap_id: str = Field(..., description="DepMap cell line ID")
    cell_line_name: str = ""
    stripped_name: str = ""
    ccle_name: Optional[str] = None
    aliases: list[str] = Field(default_factory=list)

    # Lineage and disease
    lineage: str = ""
    lineage_subtype: str = ""
    primary_disease: str = ""
    disease_subtype: str = ""
    oncotree_code: Optional[str] = None
    oncotree_lineage: Optional[str] = None

    # Culture info
    culture_type: Optional[str] = None
    sample_collection_site: Optional[str] = None
    sex: Optional[str] = None
    age: Optional[int] = None
    source: Optional[str] = None

    # Identifiers
    cosmic_id: Optional[int] = None
    cellosaurus_id: Optional[str] = None
    rrid: Optional[str] = None

    # Quality
    has_mutation_data: bool = False
    has_expression_data: bool = False
    has_drug_data: bool = False


class CCLEMutation(BaseModel):
    """A somatic mutation detected in a CCLE cell line."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    depmap_id: str = ""
    cell_line_name: str = ""
    gene_symbol: str = ""
    entrez_id: Optional[int] = None

    # Variant details
    protein_change: Optional[str] = None
    variant_classification: Optional[str] = None
    variant_type: Optional[str] = None
    variant_annotation: Optional[str] = None

    # Genomic coordinates
    chromosome: Optional[str] = None
    start_position: Optional[int] = None
    end_position: Optional[int] = None
    reference_allele: Optional[str] = None
    alternate_allele: Optional[str] = None

    # Functional
    is_cosmic_hotspot: bool = False
    is_tcga_hotspot: bool = False
    is_likely_lof: bool = Field(False, description="Likely loss-of-function")
    is_likely_gof: bool = Field(False, description="Likely gain-of-function")
    is_driver: Optional[bool] = None

    # Frequency
    allele_frequency: Optional[float] = None
    alt_count: Optional[int] = None
    ref_count: Optional[int] = None


class CCLEExpression(BaseModel):
    """Gene expression value for a cell line."""
    model_config = ConfigDict(extra="allow")

    depmap_id: str = ""
    cell_line_name: str = ""
    gene_symbol: str = ""
    entrez_id: Optional[int] = None
    ensembl_id: Optional[str] = None
    expression_value: float = 0.0
    unit: ExpressionUnit = ExpressionUnit.LOG2_TPM
    percentile_rank: Optional[float] = Field(None, description="Rank within lineage 0–100")
    is_outlier_high: bool = False
    is_outlier_low: bool = False


class CCLEDrugResponse(BaseModel):
    """Drug response measurement for a CCLE cell line."""
    model_config = ConfigDict(extra="allow")

    depmap_id: str = ""
    cell_line_name: str = ""
    lineage: str = ""
    drug_name: str = ""
    drug_id: Optional[str] = None
    moa: str = ""
    target: str = ""
    ic50: Optional[float] = Field(None, description="IC50 in micromolar")
    auc: Optional[float] = None
    ec50: Optional[float] = None
    max_activity: Optional[float] = None
    activity_area: Optional[float] = None
    dose_response_curve: list[tuple[float, float]] = Field(
        default_factory=list,
        description="List of (dose, response) pairs",
    )
    is_sensitive: bool = False


class CCLEExpressionProfile(BaseModel):
    """A collection of expression values across genes for a cell line."""
    depmap_id: str
    cell_line_name: str = ""
    lineage: str = ""
    genes: list[str] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)
    unit: ExpressionUnit = ExpressionUnit.LOG2_TPM

    @property
    def gene_expression_map(self) -> dict[str, float]:
        return dict(zip(self.genes, self.values))


class CCLEMutationProfile(BaseModel):
    """Aggregated mutation profile for a cell line."""
    depmap_id: str
    cell_line_name: str = ""
    lineage: str = ""
    mutations: list[CCLEMutation] = Field(default_factory=list)
    total_mutations: int = 0
    driver_mutations: int = 0
    genes_mutated: list[str] = Field(default_factory=list)
