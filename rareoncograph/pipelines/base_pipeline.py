"""
BasePipeline — abstract pipeline with step registration, execution order,
dependency graph, retry-on-failure, progress callbacks, and checkpointing.
"""

from __future__ import annotations

import abc
import asyncio
import datetime
import json
import logging
import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Coroutine, Optional, Sequence

logger = logging.getLogger(__name__)


# ── data types ────────────────────────────────────────────────────────────

class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StepResult:
    """Outcome of a single pipeline step."""
    name: str
    status: StepStatus = StepStatus.PENDING
    start_time: datetime.datetime | None = None
    end_time: datetime.datetime | None = None
    duration_s: float = 0.0
    output: Any = None
    error: str | None = None
    retries: int = 0

    @property
    def succeeded(self) -> bool:
        return self.status == StepStatus.COMPLETED


@dataclass
class PipelineStep:
    """Registration record for a pipeline step."""
    name: str
    fn: Callable[..., Coroutine[Any, Any, Any]]
    depends_on: list[str] = field(default_factory=list)
    max_retries: int = 2
    retry_delay: float = 5.0
    timeout: float | None = None
    skip_on_failure: bool = False


@dataclass
class PipelineProgress:
    current_step: str = ""
    completed: int = 0
    total: int = 0
    percent: float = 0.0
    message: str = ""


ProgressCallback = Callable[[PipelineProgress], None]


# ── base class ────────────────────────────────────────────────────────────

class BasePipeline(abc.ABC):
    """Abstract multi-step async pipeline with checkpoint / resume support."""

    def __init__(
        self,
        name: str,
        checkpoint_dir: str | Path | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.name = name
        self._steps: dict[str, PipelineStep] = {}
        self._order: list[str] = []  # topologically sorted execution order
        self._results: dict[str, StepResult] = {}
        self._context: dict[str, Any] = {}
        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self._progress_cb = progress_callback

        # subclass registers steps
        self.register_steps()
        self._resolve_order()

    # ------------------------------------------------------------------
    # abstract hooks
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def register_steps(self) -> None:
        """Subclasses call :meth:`add_step` here to register their steps."""

    # ------------------------------------------------------------------
    # step registration
    # ------------------------------------------------------------------

    def add_step(
        self,
        name: str,
        fn: Callable[..., Coroutine[Any, Any, Any]],
        depends_on: list[str] | None = None,
        max_retries: int = 2,
        retry_delay: float = 5.0,
        timeout: float | None = None,
        skip_on_failure: bool = False,
    ) -> None:
        step = PipelineStep(
            name=name, fn=fn,
            depends_on=depends_on or [],
            max_retries=max_retries,
            retry_delay=retry_delay,
            timeout=timeout,
            skip_on_failure=skip_on_failure,
        )
        self._steps[name] = step
        self._results[name] = StepResult(name=name)

    # ------------------------------------------------------------------
    # execution
    # ------------------------------------------------------------------

    async def run(self, resume: bool = True, **kwargs: Any) -> dict[str, StepResult]:
        """Execute all steps in dependency order."""
        self._context.update(kwargs)

        if resume and self._checkpoint_dir:
            self._load_checkpoint()

        total = len(self._order)
        completed = 0

        for step_name in self._order:
            result = self._results[step_name]
            if result.status == StepStatus.COMPLETED:
                logger.info("Skipping already-completed step: %s", step_name)
                completed += 1
                continue

            step = self._steps[step_name]
            # check dependencies
            deps_ok = all(
                self._results[d].succeeded for d in step.depends_on
            )
            if not deps_ok:
                if step.skip_on_failure:
                    result.status = StepStatus.SKIPPED
                    logger.warning("Skipping %s — dependency not met", step_name)
                    completed += 1
                    continue
                else:
                    result.status = StepStatus.FAILED
                    result.error = "Dependency not met"
                    logger.error("Step %s failed — dependency not met", step_name)
                    break

            self._report_progress(step_name, completed, total, f"Running {step_name}")
            await self._run_step(step, result)

            if result.succeeded:
                completed += 1
                self._save_checkpoint()
            else:
                if not step.skip_on_failure:
                    logger.error("Pipeline halted at step %s", step_name)
                    break
                completed += 1

        self._report_progress("done", completed, total, "Pipeline complete")
        return dict(self._results)

    async def _run_step(self, step: PipelineStep, result: StepResult) -> None:
        for attempt in range(step.max_retries + 1):
            result.status = StepStatus.RUNNING
            result.start_time = datetime.datetime.utcnow()
            result.retries = attempt
            try:
                coro = step.fn(self._context)
                if step.timeout:
                    output = await asyncio.wait_for(coro, timeout=step.timeout)
                else:
                    output = await coro
                result.output = output
                result.status = StepStatus.COMPLETED
                result.end_time = datetime.datetime.utcnow()
                result.duration_s = (result.end_time - result.start_time).total_seconds()
                logger.info("Step %s completed in %.2fs", step.name, result.duration_s)
                return
            except asyncio.TimeoutError:
                result.error = f"Timeout after {step.timeout}s"
                logger.warning("Step %s timed out (attempt %d/%d)", step.name, attempt + 1, step.max_retries + 1)
            except Exception as exc:
                result.error = f"{type(exc).__name__}: {exc}"
                logger.warning("Step %s failed (attempt %d/%d): %s", step.name, attempt + 1, step.max_retries + 1, exc)

            if attempt < step.max_retries:
                await asyncio.sleep(step.retry_delay)

        result.status = StepStatus.FAILED
        result.end_time = datetime.datetime.utcnow()
        if result.start_time:
            result.duration_s = (result.end_time - result.start_time).total_seconds()

    # ------------------------------------------------------------------
    # dependency resolution (topological sort)
    # ------------------------------------------------------------------

    def _resolve_order(self) -> None:
        """Kahn's algorithm for topological sort."""
        in_degree: dict[str, int] = {name: 0 for name in self._steps}
        adjacency: dict[str, list[str]] = {name: [] for name in self._steps}

        for name, step in self._steps.items():
            for dep in step.depends_on:
                if dep not in self._steps:
                    raise ValueError(f"Step '{name}' depends on unknown step '{dep}'")
                adjacency[dep].append(name)
                in_degree[name] += 1

        queue = [n for n, d in in_degree.items() if d == 0]
        order: list[str] = []

        while queue:
            queue.sort()  # deterministic
            node = queue.pop(0)
            order.append(node)
            for neighbour in adjacency[node]:
                in_degree[neighbour] -= 1
                if in_degree[neighbour] == 0:
                    queue.append(neighbour)

        if len(order) != len(self._steps):
            raise ValueError("Cycle detected in pipeline dependency graph")
        self._order = order

    # ------------------------------------------------------------------
    # checkpointing
    # ------------------------------------------------------------------

    def _checkpoint_path(self) -> Path | None:
        if not self._checkpoint_dir:
            return None
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return self._checkpoint_dir / f"{self.name}_checkpoint.json"

    def _save_checkpoint(self) -> None:
        path = self._checkpoint_path()
        if not path:
            return
        data = {
            name: {
                "status": r.status.value,
                "duration_s": r.duration_s,
                "error": r.error,
                "retries": r.retries,
            }
            for name, r in self._results.items()
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load_checkpoint(self) -> None:
        path = self._checkpoint_path()
        if not path or not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        for name, info in data.items():
            if name in self._results and info.get("status") == StepStatus.COMPLETED.value:
                self._results[name].status = StepStatus.COMPLETED
                self._results[name].duration_s = info.get("duration_s", 0)
        logger.info("Loaded checkpoint for pipeline %s", self.name)

    def clear_checkpoint(self) -> None:
        path = self._checkpoint_path()
        if path and path.exists():
            path.unlink()

    # ------------------------------------------------------------------
    # progress
    # ------------------------------------------------------------------

    def _report_progress(self, step: str, completed: int, total: int, message: str) -> None:
        pct = completed / max(total, 1) * 100
        progress = PipelineProgress(
            current_step=step, completed=completed, total=total,
            percent=round(pct, 1), message=message,
        )
        if self._progress_cb:
            self._progress_cb(progress)
        logger.info("[%s] %d/%d (%.1f%%) — %s", self.name, completed, total, pct, message)

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------

    @property
    def step_names(self) -> list[str]:
        return list(self._order)

    @property
    def results(self) -> dict[str, StepResult]:
        return dict(self._results)

    @property
    def context(self) -> dict[str, Any]:
        return self._context

    def summary(self) -> dict[str, Any]:
        return {
            "pipeline": self.name,
            "steps": len(self._steps),
            "completed": sum(1 for r in self._results.values() if r.succeeded),
            "failed": sum(1 for r in self._results.values() if r.status == StepStatus.FAILED),
            "total_duration_s": round(sum(r.duration_s for r in self._results.values()), 2),
        }
