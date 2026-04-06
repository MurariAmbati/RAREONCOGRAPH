"""
Pipelines sub-package for RareOncoGraph.

Orchestrates multi-step data workflows — ingestion, analysis, training —
with dependency tracking, checkpointing, retry, and progress reporting.

Sub-packages:
- **ingestion** — TCGA, evidence, literature, ontology loaders
- **analysis**  — case, cohort, and benchmark analysis workflows
- **training**  — GNN pretraining, fine-tuning, few-shot adaptation
"""

from __future__ import annotations

from rareoncograph.pipelines.base_pipeline import BasePipeline, PipelineStep, StepResult

__all__ = [
    "BasePipeline",
    "PipelineStep",
    "StepResult",
]
