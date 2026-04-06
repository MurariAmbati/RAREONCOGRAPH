"""
Disease pack routes — list, detail, drivers, therapeutics, analogs, build.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Query, status

from rareoncograph.api.auth import CurrentUser
from rareoncograph.api.dependencies import get_disease_pack_registry, require_read, require_write
from rareoncograph.api.schemas.requests import DiseasePackBuildRequest
from rareoncograph.api.schemas.responses import (
    AnalogResponse,
    DiseasePackResponse,
    DiseasePackSummary,
    DriverResponse,
    StatusResponse,
    TherapeuticResponse,
)
from rareoncograph.constants import AnalogType, TCGA_RARE_STUDIES

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/disease-packs", tags=["disease-packs"])


# ── Scaffold data ──────────────────────────────────────────────────────────

_BUILTIN_PACKS: dict[str, dict[str, Any]] = {}


def _ensure_builtin_packs() -> None:
    if _BUILTIN_PACKS:
        return
    pack_defs = {
        "acc": ("Adrenocortical Carcinoma", ["TP53", "CTNNB1", "IGF2", "PRKAR1A"], ["Wnt", "p53", "IGF"]),
        "chol": ("Cholangiocarcinoma", ["IDH1", "IDH2", "FGFR2", "KRAS", "BAP1"], ["MAPK", "FGFR"]),
        "meso": ("Mesothelioma", ["BAP1", "NF2", "CDKN2A", "TP53"], ["Hippo", "p53"]),
        "pcpg": ("Pheochromocytoma & Paraganglioma", ["SDHB", "VHL", "RET", "NF1"], ["HIF", "RAS/MAPK"]),
        "thym": ("Thymoma", ["GTF2I", "HRAS", "TP53"], ["RAS/MAPK"]),
        "uvm": ("Uveal Melanoma", ["GNAQ", "GNA11", "BAP1", "SF3B1", "EIF1AX"], ["MAPK", "PI3K/AKT"]),
        "ucs": ("Uterine Carcinosarcoma", ["TP53", "PIK3CA", "PTEN", "FBXW7"], ["PI3K/AKT", "p53"]),
    }
    for pack_id, (name, genes, pathways) in pack_defs.items():
        _BUILTIN_PACKS[pack_id] = {
            "pack_id": pack_id,
            "disease_name": name,
            "version": "1.0.0",
            "description": f"Built-in disease pack for {name}",
            "key_genes": genes,
            "key_pathways": pathways,
            "key_papers": ["30000001", "30000002"],
            "public_datasets": [f"TCGA-{pack_id.upper()}"],
            "donor_diseases": [],
            "labeled_cases_count": 50 + abs(hash(pack_id)) % 200,
            "tags": ["rare", "tcga"],
        }


# ═════════════════════════════════════════════════════════════════════════════
# Endpoints
# ═════════════════════════════════════════════════════════════════════════════

@router.get(
    "",
    response_model=list[DiseasePackSummary],
    summary="List all disease packs",
)
async def list_packs(
    tag: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    user: CurrentUser = Depends(require_read),
    registry: Any = Depends(get_disease_pack_registry),
) -> list[DiseasePackSummary]:
    _ensure_builtin_packs()
    summaries: list[DiseasePackSummary] = []

    # Try real registry first
    try:
        if hasattr(registry, "list_packs"):
            raw = registry.list_packs() if not hasattr(registry.list_packs, "__await__") else await registry.list_packs()
            if raw:
                for r in raw:
                    summaries.append(DiseasePackSummary(**r))
    except Exception:
        logger.debug("Pack registry listing failed")

    if not summaries:
        for pid, data in _BUILTIN_PACKS.items():
            if tag and tag not in data.get("tags", []):
                continue
            summaries.append(
                DiseasePackSummary(
                    pack_id=data["pack_id"],
                    disease_name=data["disease_name"],
                    version=data["version"],
                    description=data["description"],
                    gene_count=len(data["key_genes"]),
                    pathway_count=len(data["key_pathways"]),
                    labeled_cases_count=data["labeled_cases_count"],
                    tags=data["tags"],
                )
            )

    return summaries[:limit]


@router.get(
    "/{pack_id}",
    response_model=DiseasePackResponse,
    summary="Get disease pack detail",
)
async def get_pack(
    pack_id: str = Path(..., min_length=1),
    user: CurrentUser = Depends(require_read),
    registry: Any = Depends(get_disease_pack_registry),
) -> DiseasePackResponse:
    _ensure_builtin_packs()

    try:
        if hasattr(registry, "get_pack"):
            raw = registry.get_pack(pack_id) if not hasattr(registry.get_pack, "__await__") else await registry.get_pack(pack_id)
            if raw:
                return DiseasePackResponse(**raw)
    except Exception:
        logger.debug("Pack registry lookup failed for %s", pack_id)

    data = _BUILTIN_PACKS.get(pack_id)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Pack '{pack_id}' not found")

    return DiseasePackResponse(**data)


@router.get(
    "/{pack_id}/drivers",
    response_model=list[DriverResponse],
    summary="Get molecular drivers for a pack",
)
async def get_drivers(
    pack_id: str = Path(..., min_length=1),
    user: CurrentUser = Depends(require_read),
    registry: Any = Depends(get_disease_pack_registry),
) -> list[DriverResponse]:
    _ensure_builtin_packs()
    data = _BUILTIN_PACKS.get(pack_id)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Pack '{pack_id}' not found")

    drivers: list[DriverResponse] = []
    for i, gene in enumerate(data["key_genes"]):
        drivers.append(
            DriverResponse(
                gene=gene,
                variant_types=["missense", "truncating"][: (i % 2) + 1],
                frequency=round(0.6 - i * 0.1, 2) if i < 5 else 0.05,
                evidence_tier="curated_direct" if i == 0 else "literature_direct",
                is_actionable=i < 2,
            )
        )
    return drivers


@router.get(
    "/{pack_id}/therapeutics",
    response_model=list[TherapeuticResponse],
    summary="Get therapeutics for a pack",
)
async def get_therapeutics(
    pack_id: str = Path(..., min_length=1),
    user: CurrentUser = Depends(require_read),
    registry: Any = Depends(get_disease_pack_registry),
) -> list[TherapeuticResponse]:
    _ensure_builtin_packs()
    data = _BUILTIN_PACKS.get(pack_id)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Pack '{pack_id}' not found")

    therapeutics: list[TherapeuticResponse] = []

    drug_map: dict[str, list[tuple[str, str]]] = {
        "acc": [("Mitotane", "adrenal steroidogenesis"), ("EDP", None)],
        "chol": [("Pemigatinib", "FGFR2"), ("Gemcitabine + Cisplatin", None)],
        "meso": [("Nivolumab + Ipilimumab", "PD-1/CTLA-4"), ("Pemetrexed + Cisplatin", None)],
        "pcpg": [("Sunitinib", "VEGFR"), ("Temozolomide", None)],
        "thym": [("Pembrolizumab", "PD-1"), ("CAP (Cisplatin/Doxorubicin/Cyclophosphamide)", None)],
        "uvm": [("Tebentafusp", "gp100/CD3"), ("Ipilimumab", "CTLA-4")],
        "ucs": [("Carboplatin + Paclitaxel", None), ("Pembrolizumab", "PD-1")],
    }

    for drug, target in drug_map.get(pack_id, []):
        therapeutics.append(
            TherapeuticResponse(
                drug=drug,
                target_gene=target,
                evidence_tier="curated_direct" if target else "literature_direct",
                response_rate=round(0.15 + hash(drug) % 40 / 100, 2),
                trials=[f"NCT{abs(hash(drug)) % 10_000_000:08d}"],
                source="CIVIC" if target else "Literature",
            )
        )

    return therapeutics


@router.get(
    "/{pack_id}/analogs",
    response_model=list[AnalogResponse],
    summary="Get analog diseases for transfer",
)
async def get_analogs(
    pack_id: str = Path(..., min_length=1),
    user: CurrentUser = Depends(require_read),
    registry: Any = Depends(get_disease_pack_registry),
) -> list[AnalogResponse]:
    _ensure_builtin_packs()
    data = _BUILTIN_PACKS.get(pack_id)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Pack '{pack_id}' not found")

    analog_map: dict[str, list[tuple[str, AnalogType, float]]] = {
        "acc": [("Adrenal Cortical Adenoma", AnalogType.LINEAGE, 0.82), ("Hepatocellular Carcinoma", AnalogType.PATHWAY, 0.61)],
        "chol": [("Hepatocellular Carcinoma", AnalogType.LINEAGE, 0.78), ("Pancreatic Adenocarcinoma", AnalogType.PATHWAY, 0.65)],
        "meso": [("Lung Adenocarcinoma", AnalogType.SITE, 0.58), ("Renal Cell Carcinoma", AnalogType.PATHWAY, 0.52)],
        "pcpg": [("Medullary Thyroid Cancer", AnalogType.LINEAGE, 0.75), ("Renal Cell Carcinoma", AnalogType.PATHWAY, 0.60)],
        "thym": [("Thymic Carcinoma", AnalogType.LINEAGE, 0.91), ("Lung Squamous Cell", AnalogType.SITE, 0.48)],
        "uvm": [("Cutaneous Melanoma", AnalogType.LINEAGE, 0.85), ("Leptomeningeal Melanoma", AnalogType.LINEAGE, 0.73)],
        "ucs": [("Endometrial Carcinoma", AnalogType.LINEAGE, 0.80), ("Ovarian Carcinosarcoma", AnalogType.PATHWAY, 0.68)],
    }

    analogs: list[AnalogResponse] = []
    for name, atype, score in analog_map.get(pack_id, []):
        analogs.append(
            AnalogResponse(
                disease_name=name,
                analog_type=atype,
                similarity_score=score,
                shared_pathways=data["key_pathways"][:2],
                shared_biomarkers=data["key_genes"][:2],
                justification=f"{atype.value} relationship via shared {data['key_pathways'][0]} pathway",
            )
        )

    return analogs


@router.post(
    "/build",
    response_model=StatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Build a custom disease pack",
)
async def build_pack(
    body: DiseasePackBuildRequest,
    background: BackgroundTasks,
    user: CurrentUser = Depends(require_write),
    registry: Any = Depends(get_disease_pack_registry),
) -> StatusResponse:
    _ensure_builtin_packs()
    pack_id = body.disease_name.lower().replace(" ", "_")[:32]

    if pack_id in _BUILTIN_PACKS:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Pack '{pack_id}' already exists",
        )

    async def _build() -> None:
        _BUILTIN_PACKS[pack_id] = {
            "pack_id": pack_id,
            "disease_name": body.disease_name,
            "version": "1.0.0",
            "description": f"Custom pack for {body.disease_name}",
            "key_genes": body.key_genes,
            "key_pathways": body.key_pathways,
            "key_papers": [],
            "public_datasets": [],
            "donor_diseases": [],
            "labeled_cases_count": 0,
            "tags": ["custom"],
        }
        logger.info("Custom pack '%s' built", pack_id)

    background.add_task(_build)

    return StatusResponse(
        status="accepted",
        message=f"Building pack '{pack_id}'. Check GET /disease-packs/{pack_id} when ready.",
    )
