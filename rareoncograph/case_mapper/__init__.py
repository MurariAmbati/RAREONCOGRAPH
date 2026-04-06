"""
Case Mapper — maps patient/research cases onto the RareOncoGraph knowledge graph.

This package provides the full pipeline for taking a raw patient case (diagnosis,
molecular profile, clinical features) and:
  1. Resolving diagnosis to a unified DiseaseIdentity.
  2. Extracting actionable biomarkers from molecular data.
  3. Mapping gene expression to expression programs and pathways.
  4. Extracting and normalizing clinical features.
  5. Vectorizing the case for ML pipelines.
  6. Projecting the case onto the knowledge graph.
  7. Computing multi-view similarity between cases.
  8. Finding analogous cohorts for rare cancer cases.
"""

from rareoncograph.case_mapper.case_model import CaseModel
from rareoncograph.case_mapper.diagnosis_resolver import DiagnosisResolver
from rareoncograph.case_mapper.biomarker_extractor import BiomarkerExtractor
from rareoncograph.case_mapper.expression_mapper import ExpressionMapper
from rareoncograph.case_mapper.feature_vectorizer import FeatureVectorizer
from rareoncograph.case_mapper.clinical_feature_extractor import ClinicalFeatureExtractor
from rareoncograph.case_mapper.graph_projector import GraphProjector
from rareoncograph.case_mapper.similarity_scorer import CaseSimilarityScorer
from rareoncograph.case_mapper.cohort_finder import CohortFinder

__all__ = [
    "CaseModel",
    "DiagnosisResolver",
    "BiomarkerExtractor",
    "ExpressionMapper",
    "FeatureVectorizer",
    "ClinicalFeatureExtractor",
    "GraphProjector",
    "CaseSimilarityScorer",
    "CohortFinder",
]
