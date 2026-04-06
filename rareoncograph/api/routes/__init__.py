"""
API route modules for RareOncoGraph.

Each sub-module defines an APIRouter for a specific domain.
"""

from fastapi import APIRouter

from rareoncograph.api.routes.benchmarks import router as benchmarks_router
from rareoncograph.api.routes.cases import router as cases_router
from rareoncograph.api.routes.disease_packs import router as disease_packs_router
from rareoncograph.api.routes.evidence import router as evidence_router
from rareoncograph.api.routes.graph import router as graph_router
from rareoncograph.api.routes.literature import router as literature_router
from rareoncograph.api.routes.ontology import router as ontology_router
from rareoncograph.api.routes.transfer import router as transfer_router
from rareoncograph.api.routes.visualization import router as visualization_router


def build_api_router() -> APIRouter:
    """Assemble all domain routers under a single v1 API router."""
    api = APIRouter(prefix="/api/v1")
    api.include_router(cases_router)
    api.include_router(transfer_router)
    api.include_router(evidence_router)
    api.include_router(graph_router)
    api.include_router(ontology_router)
    api.include_router(literature_router)
    api.include_router(disease_packs_router)
    api.include_router(benchmarks_router)
    api.include_router(visualization_router)
    return api


__all__ = ["build_api_router"]
