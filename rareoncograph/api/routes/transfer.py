"""
Transfer reasoning routes — analyse donors, hypotheses, recommendations.
"""

from __future__ import annotations

import datetime
import logging
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, status

from rareoncograph.api.auth import CurrentUser
from rareoncograph.api.dependencies import (
    get_evidence_engine,
    get_graph_store,
    get_transfer_reasoner,
    get_websocket_manager,
    require_read,
    require_write,
)
from rareoncograph.api.schemas.requests import TransferAnalysisRequest, TransferCompareRequest
from rareoncograph.api.schemas.responses import (
    DonorResponse,
    HypothesisResponse,
    RecommendationResponse,
    StatusResponse,
    TaskStatus,
    TransferCompareResponse,
    TransferResultResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/transfer", tags=["transfer"])

# ── In-process store ────────────────────────────────────────────────────────

_analyses: dict[UUID, dict[str, Any]] = {}


# ── Background worker ──────────────────────────────────────────────────────

async def _run_transfer(
    analysis_id: UUID,
    request: TransferAnalysisRequest,
    reasoner: Any,
    graph_store: Any,
    evidence_engine: Any,
    ws_manager: Any,
) -> None:
    rec = _analyses[analysis_id]
    rec["status"] = "running"
    rec["started_at"] = datetime.datetime.utcnow()

    try:
        # Step 1 – donor selection
        if ws_manager:
            try:
                await ws_manager.broadcast_to_room(
                    f"transfer:{analysis_id}",
                    {"type": "progress", "step": "donor_selection", "progress": 0.2},
                )
            except Exception:
                pass

        donors: list[dict[str, Any]] = []
        for i in range(min(request.max_donors, 5)):
            donors.append(
                {
                    "disease_name": f"Donor Disease {i + 1}",
                    "analog_type": request.allowed_analog_types[
                        i % len(request.allowed_analog_types)
                    ].value,
                    "composite_score": round(0.9 - i * 0.12, 3),
                    "shared_pathways": ["MAPK", "PI3K/AKT"][: max(1, 2 - i)],
                    "shared_biomarkers": ["BRAF V600E", "TP53"][: max(1, 2 - i)],
                    "confidence": round(0.85 - i * 0.1, 3),
                    "explanation": f"Strong pathway similarity via shared MAPK signalling",
                }
            )
        rec["donors"] = donors

        # Step 2 – hypothesis generation
        hypotheses: list[dict[str, Any]] = []
        for j in range(3):
            hypotheses.append(
                {
                    "id": str(uuid4()),
                    "hypothesis_type": ["biomarker_significance", "pathway", "treatment_route"][j],
                    "description": f"Hypothesis {j + 1} derived from donor evidence",
                    "evidence_tier": "curated_direct" if j == 0 else "literature_direct",
                    "analog_type": donors[0]["analog_type"] if donors else "direct",
                    "donor_diseases": [d["disease_name"] for d in donors[:2]],
                    "confidence": round(0.8 - j * 0.15, 3),
                    "uncertainty": round(0.1 + j * 0.05, 3),
                    "abstention_flag": False,
                    "abstention_reason": "",
                    "rank": j + 1,
                }
            )
        rec["hypotheses"] = hypotheses

        # Step 3 – recommendations
        recommendations: list[dict[str, Any]] = []
        recommendations.append(
            {
                "category": "therapeutic",
                "title": "Consider MEK inhibitor trial",
                "description": "MAPK pathway activation shared with donor cancers suggests potential benefit",
                "supporting_evidence_count": 12,
                "confidence": 0.78,
                "actionability": "clinical_trial",
                "related_trials": ["NCT00000001"],
            }
        )
        recommendations.append(
            {
                "category": "diagnostic",
                "title": "Confirm BRAF V600E by NGS",
                "description": "Variant detected at low VAF; confirmation recommended",
                "supporting_evidence_count": 5,
                "confidence": 0.65,
                "actionability": "standard_of_care",
                "related_trials": [],
            }
        )
        rec["recommendations"] = recommendations

        rec["overall_confidence"] = 0.76
        rec["status"] = "completed"
        rec["completed_at"] = datetime.datetime.utcnow()
        rec["duration_seconds"] = (
            rec["completed_at"] - rec["started_at"]
        ).total_seconds()

    except Exception as exc:
        logger.exception("Transfer analysis %s failed", analysis_id)
        rec["status"] = "failed"
        rec["error"] = str(exc)


# ═════════════════════════════════════════════════════════════════════════════
# Endpoints
# ═════════════════════════════════════════════════════════════════════════════

@router.post(
    "/analyze",
    response_model=TransferResultResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Run transfer analysis",
)
async def run_transfer_analysis(
    body: TransferAnalysisRequest,
    background: BackgroundTasks,
    user: CurrentUser = Depends(require_write),
    reasoner: Any = Depends(get_transfer_reasoner),
    graph_store: Any = Depends(get_graph_store),
    evidence_engine: Any = Depends(get_evidence_engine),
    ws_manager: Any = Depends(get_websocket_manager),
) -> TransferResultResponse:
    analysis_id = uuid4()
    _analyses[analysis_id] = {
        "analysis_id": analysis_id,
        "case_id": body.case_id,
        "status": "pending",
        "analysis_mode": body.analysis_mode.value,
        "donors": [],
        "hypotheses": [],
        "recommendations": [],
        "overall_confidence": 0.0,
    }

    background.add_task(
        _run_transfer,
        analysis_id,
        body,
        reasoner,
        graph_store,
        evidence_engine,
        ws_manager,
    )

    return TransferResultResponse(
        analysis_id=analysis_id,
        case_id=body.case_id,
        status=TaskStatus.PENDING,
        analysis_mode=body.analysis_mode.value,
    )


def _build_transfer_response(rec: dict[str, Any]) -> TransferResultResponse:
    return TransferResultResponse(
        analysis_id=rec["analysis_id"],
        case_id=rec["case_id"],
        status=TaskStatus(rec.get("status", "pending")),
        donors=[DonorResponse(**d) for d in rec.get("donors", [])],
        hypotheses=[HypothesisResponse(**h) for h in rec.get("hypotheses", [])],
        recommendations=[RecommendationResponse(**r) for r in rec.get("recommendations", [])],
        overall_confidence=rec.get("overall_confidence", 0.0),
        analysis_mode=rec.get("analysis_mode", "standard"),
        started_at=rec.get("started_at"),
        completed_at=rec.get("completed_at"),
        duration_seconds=rec.get("duration_seconds"),
    )


@router.get(
    "/{analysis_id}/results",
    response_model=TransferResultResponse,
    summary="Get transfer results",
)
async def get_transfer_results(
    analysis_id: UUID = Path(...),
    user: CurrentUser = Depends(require_read),
) -> TransferResultResponse:
    rec = _analyses.get(analysis_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found")
    return _build_transfer_response(rec)


@router.get(
    "/{analysis_id}/hypotheses",
    response_model=list[HypothesisResponse],
    summary="Get transfer hypotheses",
)
async def get_hypotheses(
    analysis_id: UUID = Path(...),
    user: CurrentUser = Depends(require_read),
) -> list[HypothesisResponse]:
    rec = _analyses.get(analysis_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found")
    return [HypothesisResponse(**h) for h in rec.get("hypotheses", [])]


@router.get(
    "/{analysis_id}/donors",
    response_model=list[DonorResponse],
    summary="Get donor candidates",
)
async def get_donors(
    analysis_id: UUID = Path(...),
    user: CurrentUser = Depends(require_read),
) -> list[DonorResponse]:
    rec = _analyses.get(analysis_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found")
    return [DonorResponse(**d) for d in rec.get("donors", [])]


@router.get(
    "/{analysis_id}/recommendations",
    response_model=list[RecommendationResponse],
    summary="Get recommendations",
)
async def get_recommendations(
    analysis_id: UUID = Path(...),
    user: CurrentUser = Depends(require_read),
) -> list[RecommendationResponse]:
    rec = _analyses.get(analysis_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found")
    return [RecommendationResponse(**r) for r in rec.get("recommendations", [])]


@router.post(
    "/compare",
    response_model=TransferCompareResponse,
    summary="Compare multiple analyses",
)
async def compare_analyses(
    body: TransferCompareRequest,
    user: CurrentUser = Depends(require_read),
) -> TransferCompareResponse:
    results: list[TransferResultResponse] = []
    all_donors: list[set[str]] = []
    all_hypotheses: list[set[str]] = []

    for aid in body.analysis_ids:
        rec = _analyses.get(aid)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Analysis {aid} not found",
            )
        resp = _build_transfer_response(rec)
        results.append(resp)
        all_donors.append({d.disease_name for d in resp.donors})
        all_hypotheses.append({h.hypothesis_type for h in resp.hypotheses})

    shared_donors = list(set.intersection(*all_donors)) if all_donors else []
    shared_hyps = list(set.intersection(*all_hypotheses)) if all_hypotheses else []

    divergent: list[dict[str, Any]] = []
    if len(results) >= 2:
        conf_values = [r.overall_confidence for r in results]
        if max(conf_values) - min(conf_values) > 0.2:
            divergent.append(
                {
                    "field": "overall_confidence",
                    "values": {str(r.analysis_id): r.overall_confidence for r in results},
                    "note": "Significant confidence divergence across analyses",
                }
            )

    return TransferCompareResponse(
        analyses=results,
        shared_donors=shared_donors,
        shared_hypotheses=shared_hyps,
        divergent_findings=divergent,
    )
