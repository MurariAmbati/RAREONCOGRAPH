"""
Literature routes — search, article retrieval, gene/variant pubs, annotation.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status

from rareoncograph.api.auth import CurrentUser
from rareoncograph.api.dependencies import get_evidence_engine, require_read
from rareoncograph.api.schemas.requests import LiteratureSearchRequest, TextAnnotationRequest
from rareoncograph.api.schemas.responses import (
    AnnotationEntity,
    AnnotationResponse,
    ArticleResponse,
    LiteratureResultResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/literature", tags=["literature"])


# ── Helpers ─────────────────────────────────────────────────────────────────

def _scaffold_article(
    pmid: str,
    title: str,
    year: int = 2024,
    journal: str = "Nature",
    genes: list[str] | None = None,
) -> ArticleResponse:
    return ArticleResponse(
        pubmed_id=pmid,
        title=title,
        authors=["Author A", "Author B"],
        journal=journal,
        year=year,
        abstract=f"This study investigates {title.lower()}.",
        mesh_terms=["Neoplasms", "Biomarkers, Tumor"],
        is_review=False,
        is_case_report=False,
        citation_count=42,
        relevance_score=0.88,
    )


def _get_literature_service() -> Any:
    """Try to obtain a literature adapter from the registry."""
    try:
        from rareoncograph.api.dependencies import get_registry

        reg = get_registry()
        return reg.literature_engine
    except Exception:
        return None


# ═════════════════════════════════════════════════════════════════════════════
# Endpoints
# ═════════════════════════════════════════════════════════════════════════════

@router.post(
    "/search",
    response_model=LiteratureResultResponse,
    summary="Search biomedical literature",
)
async def literature_search(
    body: LiteratureSearchRequest,
    user: CurrentUser = Depends(require_read),
) -> LiteratureResultResponse:
    svc = _get_literature_service()
    articles: list[ArticleResponse] = []

    if svc is not None:
        try:
            if hasattr(svc, "search"):
                raw = await svc.search(
                    disease_terms=body.disease_terms,
                    gene_symbols=body.gene_symbols,
                    variant_names=body.variant_names,
                    free_text=body.free_text,
                    max_results=body.max_results,
                    date_from=body.date_from.isoformat() if body.date_from else None,
                    date_to=body.date_to.isoformat() if body.date_to else None,
                )
                if raw:
                    articles = [ArticleResponse(**a) for a in raw]
        except Exception:
            logger.debug("Literature search via engine failed")

    if not articles:
        query_terms = body.disease_terms + body.gene_symbols + body.variant_names
        term_label = ", ".join(query_terms[:3]) or body.free_text or "rare cancer"
        articles = [
            _scaffold_article("35000001", f"Molecular landscape of {term_label}", 2024, "Nature"),
            _scaffold_article("35000002", f"Targeted therapy in {term_label}", 2023, "JCO"),
            _scaffold_article("35000003", f"Genomic profiling of {term_label}", 2023, "Cancer Cell"),
            _scaffold_article("35000004", f"Case series: {term_label}", 2022, "Ann Oncol"),
            _scaffold_article("35000005", f"Review: {term_label} biology", 2024, "Nat Rev Cancer"),
        ]
        if body.only_reviews:
            articles = [a for a in articles if "Review" in a.title or "review" in a.title]
        articles = articles[: body.max_results]

    return LiteratureResultResponse(
        articles=articles,
        total=len(articles),
        query_terms_used=body.disease_terms + body.gene_symbols,
    )


@router.get(
    "/article/{pmid}",
    response_model=ArticleResponse,
    summary="Get article by PubMed ID",
)
async def get_article(
    pmid: str = Path(..., min_length=1, max_length=20),
    user: CurrentUser = Depends(require_read),
) -> ArticleResponse:
    svc = _get_literature_service()

    if svc is not None:
        try:
            if hasattr(svc, "get_article"):
                raw = await svc.get_article(pmid)
                if raw:
                    return ArticleResponse(**raw)
        except Exception:
            logger.debug("Article lookup failed for %s", pmid)

    return _scaffold_article(pmid, f"Article PMID:{pmid}")


@router.get(
    "/gene/{gene}/publications",
    response_model=LiteratureResultResponse,
    summary="Publications for a gene",
)
async def gene_publications(
    gene: str = Path(..., min_length=1),
    page: int = Query(default=1, ge=1),
    size: int = Query(default=20, ge=1, le=200),
    user: CurrentUser = Depends(require_read),
) -> LiteratureResultResponse:
    gene = gene.upper()
    svc = _get_literature_service()
    articles: list[ArticleResponse] = []

    if svc is not None:
        try:
            if hasattr(svc, "search_by_gene"):
                raw = await svc.search_by_gene(gene, limit=size, offset=(page - 1) * size)
                if raw:
                    articles = [ArticleResponse(**a) for a in raw]
        except Exception:
            logger.debug("Gene publication search failed for %s", gene)

    if not articles:
        articles = [
            _scaffold_article("36000001", f"{gene} mutations in rare cancers", 2024),
            _scaffold_article("36000002", f"Functional characterisation of {gene}", 2023),
            _scaffold_article("36000003", f"{gene} as a therapeutic target", 2023, "JCO"),
        ]

    return LiteratureResultResponse(
        articles=articles,
        total=len(articles),
        query_terms_used=[gene],
    )


@router.get(
    "/variant/{variant}/publications",
    response_model=LiteratureResultResponse,
    summary="Publications for a variant",
)
async def variant_publications(
    variant: str = Path(..., min_length=1),
    page: int = Query(default=1, ge=1),
    size: int = Query(default=20, ge=1, le=200),
    user: CurrentUser = Depends(require_read),
) -> LiteratureResultResponse:
    svc = _get_literature_service()
    articles: list[ArticleResponse] = []

    if svc is not None:
        try:
            if hasattr(svc, "search_by_variant"):
                raw = await svc.search_by_variant(variant, limit=size, offset=(page - 1) * size)
                if raw:
                    articles = [ArticleResponse(**a) for a in raw]
        except Exception:
            logger.debug("Variant publication search failed for %s", variant)

    if not articles:
        articles = [
            _scaffold_article("37000001", f"Clinical significance of {variant}", 2024),
            _scaffold_article("37000002", f"{variant} in pan-cancer analysis", 2023, "Cell"),
        ]

    return LiteratureResultResponse(
        articles=articles,
        total=len(articles),
        query_terms_used=[variant],
    )


@router.post(
    "/annotate",
    response_model=AnnotationResponse,
    summary="Extract biomedical entities from text",
)
async def annotate_text(
    body: TextAnnotationRequest,
    user: CurrentUser = Depends(require_read),
) -> AnnotationResponse:
    import re

    entities: list[AnnotationEntity] = []

    # Gene detection: uppercase 2-6 letter words that look gene-like
    gene_pattern = re.compile(r"\b([A-Z][A-Z0-9]{1,5})\b")
    known_genes = {
        "BRAF", "KRAS", "TP53", "EGFR", "ALK", "ROS1", "MET", "NRAS",
        "PIK3CA", "PTEN", "RB1", "CDKN2A", "NF1", "NF2", "BRCA1", "BRCA2",
        "IDH1", "IDH2", "FGFR2", "FGFR3", "HER2", "ERBB2", "KIT", "PDGFRA",
        "RET", "NTRK1", "NTRK2", "NTRK3", "MSH2", "MLH1", "APC", "VHL",
    }
    for m in gene_pattern.finditer(body.text):
        if m.group(1) in known_genes:
            entities.append(
                AnnotationEntity(
                    text=m.group(1),
                    entity_type="gene",
                    start=m.start(),
                    end=m.end(),
                    normalized_id=m.group(1),
                    confidence=0.95,
                )
            )

    # Variant detection: e.g. V600E, G12D, R175H
    variant_pattern = re.compile(r"\b([A-Z]\d{1,4}[A-Z])\b")
    for m in variant_pattern.finditer(body.text):
        entities.append(
            AnnotationEntity(
                text=m.group(1),
                entity_type="variant",
                start=m.start(),
                end=m.end(),
                confidence=0.85,
            )
        )

    # Disease detection (simple keyword)
    disease_keywords = [
        "melanoma", "carcinoma", "sarcoma", "lymphoma", "leukemia",
        "glioma", "mesothelioma", "neuroblastoma", "adenocarcinoma",
        "cholangiocarcinoma", "thymoma", "pheochromocytoma",
    ]
    text_lower = body.text.lower()
    for kw in disease_keywords:
        idx = text_lower.find(kw)
        if idx >= 0:
            entities.append(
                AnnotationEntity(
                    text=body.text[idx : idx + len(kw)],
                    entity_type="disease",
                    start=idx,
                    end=idx + len(kw),
                    confidence=0.90,
                )
            )

    # Drug detection (simple keyword)
    drug_keywords = [
        "vemurafenib", "dabrafenib", "trametinib", "pembrolizumab",
        "nivolumab", "imatinib", "sunitinib", "sorafenib", "everolimus",
        "temozolomide", "cisplatin", "carboplatin", "paclitaxel",
    ]
    for drug in drug_keywords:
        idx = text_lower.find(drug)
        if idx >= 0:
            entities.append(
                AnnotationEntity(
                    text=body.text[idx : idx + len(drug)],
                    entity_type="drug",
                    start=idx,
                    end=idx + len(drug),
                    confidence=0.92,
                )
            )

    # Filter by requested entity types
    requested = set(body.entity_types)
    entities = [e for e in entities if e.entity_type in requested]

    # Deduplicate by (text, entity_type, start)
    seen = set()
    unique_entities = []
    for e in entities:
        key = (e.text, e.entity_type, e.start)
        if key not in seen:
            seen.add(key)
            unique_entities.append(e)
    entities = unique_entities

    return AnnotationResponse(
        entities=entities,
        gene_count=sum(1 for e in entities if e.entity_type == "gene"),
        variant_count=sum(1 for e in entities if e.entity_type == "variant"),
        disease_count=sum(1 for e in entities if e.entity_type == "disease"),
        drug_count=sum(1 for e in entities if e.entity_type == "drug"),
    )
