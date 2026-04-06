"""
Case routes — submission, retrieval, analysis, and batch operations.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Query, status

from rareoncograph.api.auth import CurrentUser, KeyScope
from rareoncograph.api.dependencies import (
    dep_get_settings,
    get_case_mapper,
    get_evidence_engine,
    get_graph_store,
    get_transfer_reasoner,
    get_websocket_manager,
    require_read,
    require_write,
)
from rareoncograph.api.schemas.pagination import PaginatedResponse, PaginationParams
from rareoncograph.api.schemas.requests import AnalysisMode, BatchCaseSubmission, CaseSubmission
from rareoncograph.api.schemas.responses import (
    BatchSubmissionResponse,
    CaseResponse,
    CaseStatusResponse,
    StatusResponse,
    TaskStatus,
    VariantResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/cases", tags=["cases"])

# ── In-memory stores (swap for DB in production) ───────────────────────────

_cases: dict[UUID, dict[str, Any]] = {}
_analysis_tasks: dict[UUID, dict[str, Any]] = {}


# ── Helpers ─────────────────────────────────────────────────────────────────

def _case_to_response(case: dict[str, Any]) -> CaseResponse:
    mutations = [
        VariantResponse(
            gene=m.get("gene", ""),
            name=m.get("name", ""),
            hgvs_protein=m.get("hgvs_protein"),
            variant_type=m.get("variant_type"),
        )
        for m in case.get("mutations", [])
    ]
    return CaseResponse(
        id=case["id"],
        diagnosis=case["diagnosis"],
        resolved_disease=case.get("resolved_disease"),
        histology=case.get("histology"),
        anatomical_site=case.get("anatomical_site"),
        age_at_diagnosis=case.get("age_at_diagnosis"),
        sex=case.get("sex"),
        mutations=mutations,
        fusions=case.get("fusions", []),
        copy_number_events=case.get("copy_number_events", []),
        is_pediatric=case.get("is_pediatric", False),
        status=TaskStatus(case.get("status", "pending")),
        created_at=case["created_at"],
        updated_at=case.get("updated_at"),
    )


async def _run_full_analysis(
    case_id: UUID,
    mode: AnalysisMode,
    case_mapper: Any,
    graph_store: Any,
    transfer_reasoner: Any,
    evidence_engine: Any,
    ws_manager: Any,
) -> None:
    """Background task: run the full analysis pipeline for a case."""
    task = _analysis_tasks.get(case_id, {})
    task.update(status="running", current_step="diagnosis_resolution", steps_completed=0)
    _analysis_tasks[case_id] = task

    import datetime

    steps = [
        "diagnosis_resolution",
        "biomarker_extraction",
        "graph_projection",
        "evidence_retrieval",
        "transfer_reasoning",
        "hypothesis_generation",
        "report_assembly",
    ]
    total = len(steps)
    task["steps_total"] = total
    task["started_at"] = datetime.datetime.utcnow().isoformat()

    try:
        for i, step_name in enumerate(steps):
            task["current_step"] = step_name
            task["steps_completed"] = i
            task["progress"] = round(i / total, 2)

            # Notify via WebSocket
            if ws_manager is not None:
                try:
                    await ws_manager.broadcast_to_room(
                        f"case:{case_id}",
                        {
                            "type": "analysis_progress",
                            "case_id": str(case_id),
                            "step": step_name,
                            "progress": task["progress"],
                        },
                    )
                except Exception:
                    pass

            # Simulate step execution (replace with real pipeline calls)
            await asyncio.sleep(0.05)

        task["status"] = "completed"
        task["steps_completed"] = total
        task["progress"] = 1.0
        task["current_step"] = None
        task["completed_at"] = datetime.datetime.utcnow().isoformat()

        if case_id in _cases:
            _cases[case_id]["status"] = "completed"

    except Exception as exc:
        logger.exception("Analysis failed for case %s", case_id)
        task["status"] = "failed"
        task["error"] = str(exc)
        if case_id in _cases:
            _cases[case_id]["status"] = "failed"


# ═════════════════════════════════════════════════════════════════════════════
# Endpoints
# ═════════════════════════════════════════════════════════════════════════════

@router.post(
    "",
    response_model=CaseResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a new case",
)
async def submit_case(
    body: CaseSubmission,
    user: CurrentUser = Depends(require_write),
) -> CaseResponse:
    """Submit a new rare-cancer case for analysis."""
    import datetime

    case_id = uuid4()
    now = datetime.datetime.utcnow()

    case_record: dict[str, Any] = {
        "id": case_id,
        "diagnosis": body.diagnosis,
        "diagnosis_code": body.diagnosis_code,
        "ontology_source": body.ontology_source.value if body.ontology_source else None,
        "histology": body.histology,
        "anatomical_site": body.anatomical_site,
        "age_at_diagnosis": body.age_at_diagnosis,
        "sex": body.sex,
        "mutations": [m.model_dump() for m in body.mutations],
        "fusions": [f.model_dump() for f in body.fusions],
        "copy_number_events": [c.model_dump() for c in body.copy_number_events],
        "expression_programs": body.expression_programs,
        "tmb": body.tmb,
        "msi_status": body.msi_status,
        "prior_treatments": body.prior_treatments,
        "current_treatment": body.current_treatment,
        "pathology_features": body.pathology_features,
        "is_pediatric": body.is_pediatric,
        "notes": body.notes,
        "status": "pending",
        "created_at": now,
        "updated_at": None,
        "owner": user.owner,
    }
    _cases[case_id] = case_record
    logger.info("Case %s submitted by %s", case_id, user.owner)
    return _case_to_response(case_record)


@router.get(
    "/{case_id}",
    response_model=CaseResponse,
    summary="Get case by ID",
)
async def get_case(
    case_id: UUID = Path(...),
    user: CurrentUser = Depends(require_read),
) -> CaseResponse:
    case = _cases.get(case_id)
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    return _case_to_response(case)


@router.post(
    "/{case_id}/analyze",
    response_model=CaseStatusResponse,
    summary="Trigger full analysis",
)
async def analyze_case(
    background: BackgroundTasks,
    case_id: UUID = Path(...),
    mode: AnalysisMode = Query(default=AnalysisMode.STANDARD),
    user: CurrentUser = Depends(require_write),
    case_mapper: Any = Depends(get_case_mapper),
    graph_store: Any = Depends(get_graph_store),
    transfer_reasoner: Any = Depends(get_transfer_reasoner),
    evidence_engine: Any = Depends(get_evidence_engine),
    ws_manager: Any = Depends(get_websocket_manager),
) -> CaseStatusResponse:
    case = _cases.get(case_id)
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    if case.get("status") == "running":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Analysis already running"
        )

    _analysis_tasks[case_id] = {"status": "pending", "progress": 0.0}
    case["status"] = "running"

    background.add_task(
        _run_full_analysis,
        case_id,
        mode,
        case_mapper,
        graph_store,
        transfer_reasoner,
        evidence_engine,
        ws_manager,
    )

    return CaseStatusResponse(
        case_id=case_id,
        status=TaskStatus.RUNNING,
        progress=0.0,
        current_step="queued",
    )


@router.get(
    "/{case_id}/status",
    response_model=CaseStatusResponse,
    summary="Get analysis status",
)
async def case_status(
    case_id: UUID = Path(...),
    user: CurrentUser = Depends(require_read),
) -> CaseStatusResponse:
    case = _cases.get(case_id)
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    task = _analysis_tasks.get(case_id, {})
    return CaseStatusResponse(
        case_id=case_id,
        status=TaskStatus(task.get("status", case.get("status", "pending"))),
        progress=task.get("progress", 0.0),
        current_step=task.get("current_step"),
        steps_completed=task.get("steps_completed", 0),
        steps_total=task.get("steps_total", 0),
        error=task.get("error"),
    )


@router.post(
    "/batch",
    response_model=BatchSubmissionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Batch submit cases",
)
async def batch_submit(
    body: BatchCaseSubmission,
    user: CurrentUser = Depends(require_write),
) -> BatchSubmissionResponse:
    import datetime

    batch_id = uuid4()
    accepted = 0
    rejected = 0
    rejected_details: list[dict[str, str]] = []

    for idx, sub in enumerate(body.cases):
        try:
            case_id = uuid4()
            now = datetime.datetime.utcnow()
            case_record: dict[str, Any] = {
                "id": case_id,
                "diagnosis": sub.diagnosis,
                "diagnosis_code": sub.diagnosis_code,
                "histology": sub.histology,
                "anatomical_site": sub.anatomical_site,
                "age_at_diagnosis": sub.age_at_diagnosis,
                "sex": sub.sex,
                "mutations": [m.model_dump() for m in sub.mutations],
                "fusions": [f.model_dump() for f in sub.fusions],
                "copy_number_events": [c.model_dump() for c in sub.copy_number_events],
                "is_pediatric": sub.is_pediatric,
                "status": "pending",
                "created_at": now,
                "updated_at": None,
                "owner": user.owner,
            }
            _cases[case_id] = case_record
            accepted += 1
        except Exception as exc:
            rejected += 1
            rejected_details.append({"index": str(idx), "error": str(exc)})

    logger.info("Batch %s: %d accepted, %d rejected", batch_id, accepted, rejected)
    return BatchSubmissionResponse(
        batch_id=batch_id,
        total_cases=len(body.cases),
        accepted=accepted,
        rejected=rejected,
        rejected_details=rejected_details,
    )


@router.delete(
    "/{case_id}",
    response_model=StatusResponse,
    summary="Delete a case",
)
async def delete_case(
    case_id: UUID = Path(...),
    user: CurrentUser = Depends(require_write),
) -> StatusResponse:
    case = _cases.pop(case_id, None)
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    _analysis_tasks.pop(case_id, None)
    logger.info("Case %s deleted by %s", case_id, user.owner)
    return StatusResponse(status="deleted", message=f"Case {case_id} deleted")
