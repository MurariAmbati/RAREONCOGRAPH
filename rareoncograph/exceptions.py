"""
Custom exception hierarchy for RareOncoGraph.

All exceptions inherit from RareOncoGraphError so callers can catch
broadly or narrowly. Each subsystem has a dedicated base exception.
"""

from __future__ import annotations

from typing import Any, Optional


# =============================================================================
# Root Exception
# =============================================================================

class RareOncoGraphError(Exception):
    """Base exception for all RareOncoGraph errors."""

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None) -> None:
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


# =============================================================================
# Ontology Exceptions
# =============================================================================

class OntologyError(RareOncoGraphError):
    """Base exception for ontology-related errors."""


class OntologyLoadError(OntologyError):
    """Failed to load an ontology resource."""


class OntologyMappingError(OntologyError):
    """Failed to map between ontology systems."""


class DiseaseIdentityError(OntologyError):
    """Cannot resolve disease identity from provided codes."""


class AliasResolutionError(OntologyError):
    """Failed to resolve a disease alias."""


class OntologyConflictError(OntologyError):
    """Conflicting mappings between ontology systems."""


# =============================================================================
# Adapter Exceptions
# =============================================================================

class AdapterError(RareOncoGraphError):
    """Base exception for data adapter errors."""


class APIConnectionError(AdapterError):
    """Failed to connect to an external API."""


class APIRateLimitError(AdapterError):
    """Exceeded rate limit for an external API."""

    def __init__(self, source: str, retry_after: Optional[float] = None) -> None:
        self.source = source
        self.retry_after = retry_after
        super().__init__(
            f"Rate limit exceeded for {source}"
            + (f", retry after {retry_after}s" if retry_after else ""),
        )


class APIResponseError(AdapterError):
    """Unexpected response from an external API."""

    def __init__(self, source: str, status_code: int, body: str = "") -> None:
        self.source = source
        self.status_code = status_code
        self.body = body
        super().__init__(f"{source} returned status {status_code}: {body[:500]}")


class DataTransformError(AdapterError):
    """Failed to transform data from an external source."""


class DataValidationError(AdapterError):
    """Data from an external source failed validation."""


class SourceUnavailableError(AdapterError):
    """External data source is temporarily unavailable."""


# =============================================================================
# Graph Builder Exceptions
# =============================================================================

class GraphError(RareOncoGraphError):
    """Base exception for graph construction and query errors."""


class GraphConnectionError(GraphError):
    """Failed to connect to graph database."""


class GraphSchemaError(GraphError):
    """Graph schema violation or inconsistency."""


class NodeNotFoundError(GraphError):
    """Requested node does not exist in the graph."""

    def __init__(self, node_type: str, node_id: str) -> None:
        self.node_type = node_type
        self.node_id = node_id
        super().__init__(f"Node not found: {node_type}:{node_id}")


class EdgeCreationError(GraphError):
    """Failed to create an edge in the graph."""


class GraphIntegrityError(GraphError):
    """Graph integrity constraint violation."""


class BulkLoadError(GraphError):
    """Failed during bulk graph loading."""


# =============================================================================
# Case Mapper Exceptions
# =============================================================================

class CaseMapperError(RareOncoGraphError):
    """Base exception for case mapping errors."""


class DiagnosisResolutionError(CaseMapperError):
    """Cannot resolve diagnosis from provided input."""


class BiomarkerExtractionError(CaseMapperError):
    """Failed to extract biomarkers from case data."""


class CaseValidationError(CaseMapperError):
    """Case data failed validation requirements."""


class MissingRequiredFieldError(CaseMapperError):
    """Required field is missing from case input."""

    def __init__(self, field_name: str) -> None:
        self.field_name = field_name
        super().__init__(f"Required case field missing: {field_name}")


# =============================================================================
# Transfer Reasoner Exceptions
# =============================================================================

class TransferError(RareOncoGraphError):
    """Base exception for transfer reasoning errors."""


class NoDonorsFoundError(TransferError):
    """No suitable donor cancers found for transfer."""

    def __init__(self, disease: str) -> None:
        self.disease = disease
        super().__init__(f"No donor cancers found for: {disease}")


class InsufficientGraphSupportError(TransferError):
    """Graph support is too weak to provide a reliable answer."""

    def __init__(self, disease: str, confidence: float) -> None:
        self.disease = disease
        self.confidence = confidence
        super().__init__(
            f"Insufficient graph support for {disease} "
            f"(confidence: {confidence:.3f})"
        )


class TransferCalibrationError(TransferError):
    """Transfer model calibration failed."""


class FewShotAdaptationError(TransferError):
    """Failed to adapt model for few-shot learning."""


# =============================================================================
# Evidence Engine Exceptions
# =============================================================================

class EvidenceError(RareOncoGraphError):
    """Base exception for evidence grounding errors."""


class EvidenceRetrievalError(EvidenceError):
    """Failed to retrieve evidence from sources."""


class EvidenceScoringError(EvidenceError):
    """Failed to score or rank evidence."""


class LiteratureSearchError(EvidenceError):
    """Literature search failed."""


class VariantNormalizationError(EvidenceError):
    """Cannot normalize variant name for lookup."""

    def __init__(self, variant: str, reason: str = "") -> None:
        self.variant = variant
        self.reason = reason
        super().__init__(f"Cannot normalize variant '{variant}': {reason}")


class EvidenceConflictError(EvidenceError):
    """Conflicting evidence found that cannot be automatically resolved."""


# =============================================================================
# Disease Pack Exceptions
# =============================================================================

class DiseasePackError(RareOncoGraphError):
    """Base exception for disease pack errors."""


class DiseasePackNotFoundError(DiseasePackError):
    """Requested disease pack does not exist."""

    def __init__(self, pack_id: str) -> None:
        self.pack_id = pack_id
        super().__init__(f"Disease pack not found: {pack_id}")


class DiseasePackValidationError(DiseasePackError):
    """Disease pack failed schema validation."""


class DiseasePackRegistrationError(DiseasePackError):
    """Failed to register a new disease pack."""


# =============================================================================
# Benchmark Exceptions
# =============================================================================

class BenchmarkError(RareOncoGraphError):
    """Base exception for benchmark and evaluation errors."""


class BenchmarkConfigError(BenchmarkError):
    """Invalid benchmark configuration."""


class BenchmarkExecutionError(BenchmarkError):
    """Benchmark execution failed."""


class InsufficientTestDataError(BenchmarkError):
    """Not enough test data for evaluation."""


# =============================================================================
# Model Exceptions
# =============================================================================

class ModelError(RareOncoGraphError):
    """Base exception for ML model errors."""


class ModelNotTrainedError(ModelError):
    """Attempted inference on an untrained model."""


class CheckpointError(ModelError):
    """Failed to save or load model checkpoint."""


class DeviceError(ModelError):
    """Requested compute device is unavailable."""


class TrainingDivergenceError(ModelError):
    """Training loss diverged."""


# =============================================================================
# Pipeline Exceptions
# =============================================================================

class PipelineError(RareOncoGraphError):
    """Base exception for data pipeline errors."""


class PipelineStageError(PipelineError):
    """A specific pipeline stage failed."""

    def __init__(self, stage: str, reason: str) -> None:
        self.stage = stage
        self.reason = reason
        super().__init__(f"Pipeline stage '{stage}' failed: {reason}")


class PipelineDependencyError(PipelineError):
    """Pipeline stage dependency not satisfied."""


# =============================================================================
# API Exceptions
# =============================================================================

class APIError(RareOncoGraphError):
    """Base exception for REST API errors."""


class AuthenticationError(APIError):
    """Authentication failed."""


class AuthorizationError(APIError):
    """Authorization denied for resource."""


class ResourceNotFoundError(APIError):
    """Requested API resource not found."""


class ValidationError(APIError):
    """Request validation failed."""


class RateLimitExceededError(APIError):
    """Client exceeded local rate limit."""
