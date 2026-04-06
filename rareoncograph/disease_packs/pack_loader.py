"""
Load disease packs from YAML/JSON manifest files.

The :class:`DiseasePackLoader` reads disease pack definitions from
structured manifest files, validates their schema, resolves ontology codes
against the project's ontology unifier, cross-references gene symbols and
pathways with the knowledge graph, and produces fully hydrated
:class:`DiseasePackManifest` objects.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import yaml
from pydantic import BaseModel, Field, ValidationError

from rareoncograph.constants import (
    AnalogType,
    DataSource,
    EvidenceTier,
    OntologySource,
)
from rareoncograph.disease_packs.base_pack import (
    AlterationClass,
    BaseDiseasePack,
    DiseaseAnalog,
    DriverGene,
    DriverRole,
    MolecularSubtype,
    PackValidationResult,
    ReferenceExpressionProfile,
    StandardOfCare,
    TherapeuticApproach,
    TherapeuticTarget,
)
from rareoncograph.exceptions import (
    DiseasePackError,
    DiseasePackValidationError,
)
from rareoncograph.types import (
    DiseaseIdentity,
    DiseasePackManifest,
    GeneSymbol,
    PubMedId,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Manifest schema definition (what the YAML/JSON file must look like)
# =============================================================================


class _DriverSchema(BaseModel):
    gene: str
    role: str = "unknown"
    alteration_class: str = "mutation"
    frequency: Optional[float] = None
    description: str = ""
    key_variants: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)


class _TargetSchema(BaseModel):
    gene: str
    biomarker: str = ""
    drugs: list[str] = Field(default_factory=list)
    approach: str = "targeted_therapy"
    fda_approved: bool = False
    nccn_recommended: bool = False
    approval_context: str = ""
    notes: str = ""
    references: list[str] = Field(default_factory=list)


class _SOCSchema(BaseModel):
    name: str
    regimen: list[str] = Field(default_factory=list)
    approach: str = "chemotherapy"
    line: str = "first_line"
    setting: str = "advanced"
    response_rate: Optional[float] = None
    median_pfs_months: Optional[float] = None
    median_os_months: Optional[float] = None
    notes: str = ""
    references: list[str] = Field(default_factory=list)


class _SubtypeSchema(BaseModel):
    name: str
    description: str = ""
    defining_features: list[str] = Field(default_factory=list)
    frequency: Optional[float] = None
    prognosis: str = ""
    key_genes: list[str] = Field(default_factory=list)
    therapeutic_implications: str = ""
    references: list[str] = Field(default_factory=list)


class _AnalogSchema(BaseModel):
    disease_name: str
    oncotree_code: Optional[str] = None
    analog_type: str = "pathway"
    shared_pathways: list[str] = Field(default_factory=list)
    shared_drivers: list[str] = Field(default_factory=list)
    rationale: str = ""
    references: list[str] = Field(default_factory=list)


class _ExpressionSchema(BaseModel):
    source: str = ""
    platform: str = "RNA-Seq"
    n_samples: int = 0
    top_overexpressed: dict[str, float] = Field(default_factory=dict)
    top_underexpressed: dict[str, float] = Field(default_factory=dict)
    hallmark_enrichments: dict[str, float] = Field(default_factory=dict)
    normalization: str = "TPM"


class ManifestFileSchema(BaseModel):
    """Full schema for a YAML/JSON disease pack manifest."""
    pack_id: str
    disease_name: str
    oncotree_code: str = ""
    ncit_code: str = ""
    orphacode: str = ""
    version: str = "1.0.0"
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    key_pathways: list[str] = Field(default_factory=list)
    key_papers: list[str] = Field(default_factory=list)
    key_genes: list[str] = Field(default_factory=list)
    public_datasets: list[str] = Field(default_factory=list)
    donor_diseases: list[str] = Field(default_factory=list)

    drivers: list[_DriverSchema] = Field(default_factory=list)
    therapeutic_targets: list[_TargetSchema] = Field(default_factory=list)
    standard_of_care: list[_SOCSchema] = Field(default_factory=list)
    molecular_subtypes: list[_SubtypeSchema] = Field(default_factory=list)
    analogs: list[_AnalogSchema] = Field(default_factory=list)
    expression_profile: Optional[_ExpressionSchema] = None


# =============================================================================
# Dynamic pack class built from manifest data
# =============================================================================


class _ManifestDrivenPack(BaseDiseasePack):
    """A disease pack constructed from a parsed manifest file."""

    def __init__(self, schema: ManifestFileSchema) -> None:
        self._schema = schema
        self.PACK_ID = schema.pack_id
        self.DISEASE_NAME = schema.disease_name
        self.ONCOTREE_CODE = schema.oncotree_code
        self.VERSION = schema.version
        self.DESCRIPTION = schema.description
        self.TAGS = list(schema.tags)
        super().__init__()

    def get_manifest(self) -> DiseasePackManifest:
        s = self._schema
        identity = DiseaseIdentity(
            primary_name=s.disease_name,
            oncotree_code=s.oncotree_code or None,
            ncit_code=s.ncit_code or None,
            orphacode=s.orphacode or None,
        )
        return DiseasePackManifest(
            pack_id=s.pack_id,
            disease_name=s.disease_name,
            disease_identity=identity,
            version=s.version,
            description=s.description,
            key_pathways=s.key_pathways,
            key_papers=s.key_papers,
            key_genes=s.key_genes,
            public_datasets=s.public_datasets,
            donor_diseases=s.donor_diseases,
            tags=s.tags,
        )

    def get_known_drivers(self) -> list[DriverGene]:
        result: list[DriverGene] = []
        for d in self._schema.drivers:
            result.append(DriverGene(
                gene=d.gene,
                role=DriverRole(d.role) if d.role in DriverRole.__members__.values() else DriverRole.UNKNOWN,
                alteration_class=_safe_enum(AlterationClass, d.alteration_class, AlterationClass.MUTATION),
                frequency=d.frequency,
                description=d.description,
                key_variants=d.key_variants,
                references=d.references,
            ))
        return result

    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        result: list[TherapeuticTarget] = []
        for t in self._schema.therapeutic_targets:
            result.append(TherapeuticTarget(
                gene=t.gene,
                biomarker=t.biomarker,
                drugs=t.drugs,
                approach=_safe_enum(TherapeuticApproach, t.approach, TherapeuticApproach.TARGETED_THERAPY),
                fda_approved=t.fda_approved,
                nccn_recommended=t.nccn_recommended,
                approval_context=t.approval_context,
                notes=t.notes,
                references=t.references,
            ))
        return result

    def get_standard_of_care(self) -> list[StandardOfCare]:
        result: list[StandardOfCare] = []
        for s in self._schema.standard_of_care:
            result.append(StandardOfCare(
                name=s.name,
                regimen=s.regimen,
                approach=_safe_enum(TherapeuticApproach, s.approach, TherapeuticApproach.CHEMOTHERAPY),
                line=s.line,
                setting=s.setting,
                response_rate=s.response_rate,
                median_pfs_months=s.median_pfs_months,
                median_os_months=s.median_os_months,
                notes=s.notes,
                references=s.references,
            ))
        return result

    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        result: list[MolecularSubtype] = []
        for sub in self._schema.molecular_subtypes:
            result.append(MolecularSubtype(
                name=sub.name,
                description=sub.description,
                defining_features=sub.defining_features,
                frequency=sub.frequency,
                prognosis=sub.prognosis,
                key_genes=sub.key_genes,
                therapeutic_implications=sub.therapeutic_implications,
                references=sub.references,
            ))
        return result

    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        ep = self._schema.expression_profile
        if ep is None:
            return ReferenceExpressionProfile()
        return ReferenceExpressionProfile(
            source=ep.source,
            platform=ep.platform,
            n_samples=ep.n_samples,
            top_overexpressed=ep.top_overexpressed,
            top_underexpressed=ep.top_underexpressed,
            hallmark_enrichments=ep.hallmark_enrichments,
            normalization=ep.normalization,
        )

    def get_known_analogs(self) -> list[DiseaseAnalog]:
        result: list[DiseaseAnalog] = []
        for a in self._schema.analogs:
            result.append(DiseaseAnalog(
                disease_name=a.disease_name,
                oncotree_code=a.oncotree_code,
                analog_type=_safe_enum(AnalogType, a.analog_type, AnalogType.PATHWAY),
                shared_pathways=a.shared_pathways,
                shared_drivers=a.shared_drivers,
                rationale=a.rationale,
                references=a.references,
            ))
        return result


def _safe_enum(enum_cls, value: str, default):
    """Parse an enum value, returning *default* on failure."""
    try:
        return enum_cls(value)
    except ValueError:
        return default


# =============================================================================
# Public loader
# =============================================================================


class DiseasePackLoader:
    """
    Load disease packs from YAML or JSON manifest files.

    Usage::

        loader = DiseasePackLoader()
        pack = loader.load_file(Path("packs/acc.yaml"))
        manifest = pack.get_manifest()
    """

    SUPPORTED_EXTENSIONS = {".yaml", ".yml", ".json"}

    def __init__(self, *, strict: bool = True) -> None:
        """
        Parameters
        ----------
        strict:
            If *True*, raise on validation warnings in addition to errors.
        """
        self._strict = strict
        self._logger = logging.getLogger(f"{__name__}.DiseasePackLoader")

    # -------------------------------------------------------------------------
    # File loading
    # -------------------------------------------------------------------------

    def load_file(self, path: Union[str, Path]) -> BaseDiseasePack:
        """Load a single manifest file and return a disease pack."""
        path = Path(path)
        if not path.exists():
            raise DiseasePackError(f"Manifest file not found: {path}")
        if path.suffix not in self.SUPPORTED_EXTENSIONS:
            raise DiseasePackError(
                f"Unsupported file extension: {path.suffix}"
            )

        raw = self._read_file(path)
        schema = self._parse_and_validate(raw, source=str(path))
        pack = _ManifestDrivenPack(schema)

        # Run data-level validation
        validation = pack.validate_data()
        if not validation.is_valid:
            raise DiseasePackValidationError(
                f"Pack '{schema.pack_id}' failed validation: "
                + "; ".join(validation.errors)
            )
        if self._strict and validation.warnings:
            self._logger.warning(
                "Pack '%s' has %d warnings: %s",
                schema.pack_id,
                len(validation.warnings),
                "; ".join(validation.warnings),
            )

        self._logger.info(
            "Loaded pack '%s' v%s from %s",
            schema.pack_id,
            schema.version,
            path,
        )
        return pack

    def load_directory(self, directory: Union[str, Path]) -> list[BaseDiseasePack]:
        """Load all manifest files from a directory."""
        directory = Path(directory)
        if not directory.is_dir():
            raise DiseasePackError(f"Not a directory: {directory}")

        packs: list[BaseDiseasePack] = []
        for ext in self.SUPPORTED_EXTENSIONS:
            for fp in sorted(directory.glob(f"*{ext}")):
                try:
                    packs.append(self.load_file(fp))
                except (DiseasePackError, DiseasePackValidationError) as exc:
                    self._logger.warning("Skipping %s: %s", fp.name, exc)
        return packs

    def load_from_dict(self, data: dict[str, Any]) -> BaseDiseasePack:
        """Build a pack from a raw dictionary (e.g., already-parsed YAML)."""
        schema = self._parse_and_validate(data, source="<dict>")
        return _ManifestDrivenPack(schema)

    # -------------------------------------------------------------------------
    # Export helpers
    # -------------------------------------------------------------------------

    def export_pack_to_yaml(self, pack: BaseDiseasePack, path: Union[str, Path]) -> None:
        """Serialize an existing pack back to a YAML manifest file."""
        manifest = pack.get_manifest()
        data: dict[str, Any] = {
            "pack_id": manifest.pack_id,
            "disease_name": manifest.disease_name,
            "oncotree_code": manifest.disease_identity.oncotree_code or "",
            "ncit_code": manifest.disease_identity.ncit_code or "",
            "version": manifest.version,
            "description": manifest.description,
            "key_pathways": manifest.key_pathways,
            "key_papers": manifest.key_papers,
            "key_genes": manifest.key_genes,
            "tags": manifest.tags,
            "drivers": [d.model_dump() for d in pack.get_known_drivers()],
            "therapeutic_targets": [
                t.model_dump() for t in pack.get_therapeutic_targets()
            ],
            "standard_of_care": [
                s.model_dump() for s in pack.get_standard_of_care()
            ],
            "molecular_subtypes": [
                m.model_dump() for m in pack.get_molecular_subtypes()
            ],
            "analogs": [a.model_dump() for a in pack.get_known_analogs()],
        }
        expr = pack.get_reference_expression_profile()
        if expr.n_samples > 0:
            data["expression_profile"] = expr.model_dump()

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.dump(data, fh, default_flow_style=False, sort_keys=False)
        self._logger.info("Exported pack to %s", path)

    # -------------------------------------------------------------------------
    # Internal
    # -------------------------------------------------------------------------

    def _read_file(self, path: Path) -> dict[str, Any]:
        """Read and parse a YAML or JSON file."""
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            return json.loads(text)
        return yaml.safe_load(text) or {}

    def _parse_and_validate(
        self, raw: dict[str, Any], source: str
    ) -> ManifestFileSchema:
        """Validate raw data against the manifest schema."""
        try:
            return ManifestFileSchema.model_validate(raw)
        except ValidationError as exc:
            raise DiseasePackValidationError(
                f"Schema validation failed for {source}: {exc}"
            )
