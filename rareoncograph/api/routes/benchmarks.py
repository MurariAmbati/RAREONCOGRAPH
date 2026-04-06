"""
Benchmark routes — run, status, results, history, compare.
"""

from __future__ import annotations

import datetime
import logging
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Query, status

from rareoncograph.api.auth import CurrentUser
from rareoncograph.api.dependencies import require_admin, require_read
from rareoncograph.api.schemas.requests import BenchmarkRunRequest, BenchmarkType
from rareoncograph.api.schemas.responses import (
    BenchmarkCompareResponse,
    BenchmarkHistoryItem,
    BenchmarkResultResponse,
    MetricResponse,
    StatusResponse,
    TaskStatus,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])

# ── In-process store ────────────────────────────────────────────────────────

_benchmarks: dict[UUID, dict[str, Any]] = {}


# ── Background worker ──────────────────────────────────────────────────────

async def _run_benchmark(benchmark_id: UUID, request: BenchmarkRunRequest) -> None:
    rec = _benchmarks[benchmark_id]
    rec["status"] = "running"
    rec["started_at"] = datetime.datetime.utcnow()

    try:
        import asyncio

        # Simulate benchmark execution with steps
        benchmark_steps = {
            BenchmarkType.ANALOG_RETRIEVAL: ["prepare_data", "run_retrieval", "compute_metrics"],
            BenchmarkType.DRUG_REPURPOSING: ["prepare_data", "run_repurposing", "compute_metrics"],
            BenchmarkType.EVIDENCE_GROUNDING: ["prepare_data", "run_grounding", "compute_metrics"],
            BenchmarkType.FEW_SHOT_EVAL: ["prepare_data", "train_model", "evaluate", "compute_metrics"],
            BenchmarkType.LEAVE_ONE_OUT: ["prepare_folds", "cross_validate", "aggregate", "compute_metrics"],
            BenchmarkType.FULL_SUITE: [
                "prepare_data", "analog_retrieval", "drug_repurposing",
                "evidence_grounding", "few_shot_eval", "leave_one_out",
                "aggregate_results",
            ],
        }

        steps = benchmark_steps.get(request.benchmark_type, ["run", "compute_metrics"])
        for step in steps:
            rec["current_step"] = step
            await asyncio.sleep(0.05)

        # Generate metrics based on benchmark type
        metrics: list[dict[str, Any]] = []

        if request.benchmark_type in (BenchmarkType.ANALOG_RETRIEVAL, BenchmarkType.FULL_SUITE):
            metrics.extend([
                {"metric_name": "recall@5", "value": 0.72, "std": 0.04, "n_samples": 180},
                {"metric_name": "recall@10", "value": 0.85, "std": 0.03, "n_samples": 180},
                {"metric_name": "mrr", "value": 0.68, "std": 0.05, "n_samples": 180},
                {"metric_name": "ndcg@10", "value": 0.76, "std": 0.04, "n_samples": 180},
            ])

        if request.benchmark_type in (BenchmarkType.DRUG_REPURPOSING, BenchmarkType.FULL_SUITE):
            metrics.extend([
                {"metric_name": "auroc", "value": 0.81, "std": 0.03, "n_samples": 120},
                {"metric_name": "auprc", "value": 0.64, "std": 0.05, "n_samples": 120},
                {"metric_name": "hit_rate@3", "value": 0.58, "std": 0.06, "n_samples": 120},
            ])

        if request.benchmark_type in (BenchmarkType.EVIDENCE_GROUNDING, BenchmarkType.FULL_SUITE):
            metrics.extend([
                {"metric_name": "grounding_accuracy", "value": 0.88, "std": 0.02, "n_samples": 500},
                {"metric_name": "tier_accuracy", "value": 0.79, "std": 0.03, "n_samples": 500},
                {"metric_name": "conflict_detection_f1", "value": 0.71, "std": 0.04, "n_samples": 200},
            ])

        if request.benchmark_type in (BenchmarkType.FEW_SHOT_EVAL, BenchmarkType.FULL_SUITE):
            metrics.extend([
                {"metric_name": "few_shot_accuracy_5", "value": 0.65, "std": 0.08, "n_samples": 50},
                {"metric_name": "few_shot_accuracy_10", "value": 0.72, "std": 0.06, "n_samples": 50},
                {"metric_name": "adaptation_speed", "value": 3.2, "std": 0.5, "n_samples": 50},
            ])

        if request.benchmark_type in (BenchmarkType.LEAVE_ONE_OUT, BenchmarkType.FULL_SUITE):
            metrics.extend([
                {"metric_name": "loo_accuracy", "value": 0.74, "std": 0.03, "n_samples": request.n_folds},
                {"metric_name": "loo_confidence_correlation", "value": 0.82, "std": 0.04, "n_samples": request.n_folds},
                {"metric_name": "abstention_rate", "value": 0.12, "std": 0.02, "n_samples": request.n_folds},
            ])

        rec["metrics"] = metrics
        rec["status"] = "completed"
        rec["completed_at"] = datetime.datetime.utcnow()
        rec["duration_seconds"] = (rec["completed_at"] - rec["started_at"]).total_seconds()
        rec["details"] = {
            "n_folds": request.n_folds,
            "seed": request.random_seed,
            "included_baselines": request.include_baselines,
            "packs_evaluated": request.disease_packs or ["all"],
        }

    except Exception as exc:
        logger.exception("Benchmark %s failed", benchmark_id)
        rec["status"] = "failed"
        rec["error"] = str(exc)


# ═════════════════════════════════════════════════════════════════════════════
# Endpoints
# ═════════════════════════════════════════════════════════════════════════════

@router.post(
    "/run",
    response_model=BenchmarkResultResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Run a benchmark",
)
async def run_benchmark(
    body: BenchmarkRunRequest,
    background: BackgroundTasks,
    user: CurrentUser = Depends(require_admin),
) -> BenchmarkResultResponse:
    benchmark_id = uuid4()
    _benchmarks[benchmark_id] = {
        "benchmark_id": benchmark_id,
        "benchmark_type": body.benchmark_type.value,
        "status": "pending",
        "metrics": [],
        "disease_packs": body.disease_packs,
        "details": {},
    }

    background.add_task(_run_benchmark, benchmark_id, body)

    return BenchmarkResultResponse(
        benchmark_id=benchmark_id,
        benchmark_type=body.benchmark_type.value,
        status=TaskStatus.PENDING,
        disease_packs=body.disease_packs,
    )


@router.get(
    "/{benchmark_id}/status",
    response_model=BenchmarkResultResponse,
    summary="Get benchmark status",
)
async def benchmark_status(
    benchmark_id: UUID = Path(...),
    user: CurrentUser = Depends(require_read),
) -> BenchmarkResultResponse:
    rec = _benchmarks.get(benchmark_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Benchmark not found")

    return BenchmarkResultResponse(
        benchmark_id=rec["benchmark_id"],
        benchmark_type=rec["benchmark_type"],
        status=TaskStatus(rec.get("status", "pending")),
        metrics=[MetricResponse(**m) for m in rec.get("metrics", [])],
        disease_packs=rec.get("disease_packs", []),
        started_at=rec.get("started_at"),
        completed_at=rec.get("completed_at"),
        duration_seconds=rec.get("duration_seconds"),
        details=rec.get("details", {}),
    )


@router.get(
    "/{benchmark_id}/results",
    response_model=BenchmarkResultResponse,
    summary="Get benchmark results",
)
async def benchmark_results(
    benchmark_id: UUID = Path(...),
    user: CurrentUser = Depends(require_read),
) -> BenchmarkResultResponse:
    rec = _benchmarks.get(benchmark_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Benchmark not found")

    if rec.get("status") != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Benchmark status is '{rec.get('status')}', not completed",
        )

    return BenchmarkResultResponse(
        benchmark_id=rec["benchmark_id"],
        benchmark_type=rec["benchmark_type"],
        status=TaskStatus.COMPLETED,
        metrics=[MetricResponse(**m) for m in rec.get("metrics", [])],
        disease_packs=rec.get("disease_packs", []),
        started_at=rec.get("started_at"),
        completed_at=rec.get("completed_at"),
        duration_seconds=rec.get("duration_seconds"),
        details=rec.get("details", {}),
    )


@router.get(
    "/history",
    response_model=list[BenchmarkHistoryItem],
    summary="Benchmark run history",
)
async def benchmark_history(
    limit: int = Query(default=20, ge=1, le=100),
    benchmark_type: str | None = Query(default=None),
    user: CurrentUser = Depends(require_read),
) -> list[BenchmarkHistoryItem]:
    items: list[BenchmarkHistoryItem] = []
    for bid, rec in _benchmarks.items():
        if benchmark_type and rec.get("benchmark_type") != benchmark_type:
            continue
        # Compute summary metric: average of all metric values
        metrics = rec.get("metrics", [])
        summary = None
        if metrics:
            summary = round(sum(m["value"] for m in metrics) / len(metrics), 4)
        items.append(
            BenchmarkHistoryItem(
                benchmark_id=bid,
                benchmark_type=rec["benchmark_type"],
                status=TaskStatus(rec.get("status", "pending")),
                started_at=rec.get("started_at"),
                completed_at=rec.get("completed_at"),
                summary_metric=summary,
            )
        )

    # Sort by start time (newest first)
    items.sort(key=lambda x: x.started_at or datetime.datetime.min, reverse=True)
    return items[:limit]


@router.get(
    "/compare",
    response_model=BenchmarkCompareResponse,
    summary="Compare benchmark runs",
)
async def compare_benchmarks(
    ids: str = Query(..., description="Comma-separated benchmark UUIDs"),
    user: CurrentUser = Depends(require_read),
) -> BenchmarkCompareResponse:
    benchmark_ids = [UUID(uid.strip()) for uid in ids.split(",") if uid.strip()]
    if len(benchmark_ids) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least 2 benchmark IDs",
        )

    results: list[BenchmarkResultResponse] = []
    metric_values: dict[str, list[float]] = {}

    for bid in benchmark_ids:
        rec = _benchmarks.get(bid)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Benchmark {bid} not found",
            )
        resp = BenchmarkResultResponse(
            benchmark_id=rec["benchmark_id"],
            benchmark_type=rec["benchmark_type"],
            status=TaskStatus(rec.get("status", "pending")),
            metrics=[MetricResponse(**m) for m in rec.get("metrics", [])],
            disease_packs=rec.get("disease_packs", []),
            started_at=rec.get("started_at"),
            completed_at=rec.get("completed_at"),
            duration_seconds=rec.get("duration_seconds"),
            details=rec.get("details", {}),
        )
        results.append(resp)
        for m in resp.metrics:
            metric_values.setdefault(m.metric_name, []).append(m.value)

    # Compute deltas (last - first)
    deltas: dict[str, float] = {}
    for name, vals in metric_values.items():
        if len(vals) >= 2:
            deltas[name] = round(vals[-1] - vals[0], 4)

    return BenchmarkCompareResponse(
        benchmarks=results,
        metric_deltas=deltas,
    )
