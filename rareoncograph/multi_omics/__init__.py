"""
RareOncoGraph Multi-Omics Integration Package.

Provides integrative analysis across genomic, transcriptomic, proteomic,
epigenomic, and metabolomic data layers for rare cancer characterization.
Implements multi-view factorization (MOFA), similarity network fusion (SNF),
cis/trans regulatory analysis, pathway activity scoring, methylation analysis,
metabolomics integration, epigenomics integration, and graph projection of
multi-omics results.
"""

from rareoncograph.multi_omics.cis_trans import CisTransAnalyzer
from rareoncograph.multi_omics.epigenomics import EpigenomicsIntegrator
from rareoncograph.multi_omics.graph_projection import MultiOmicsGraphProjector
from rareoncograph.multi_omics.integrator import MultiOmicsIntegrator
from rareoncograph.multi_omics.metabolomics import MetabolomicsIntegrator
from rareoncograph.multi_omics.methylation import MethylationAnalyzer
from rareoncograph.multi_omics.mofa import MOFAIntegrator
from rareoncograph.multi_omics.pathway_activity import PathwayActivityScorer
from rareoncograph.multi_omics.snf import SimilarityNetworkFusion

__all__ = [
    "MultiOmicsIntegrator",
    "MOFAIntegrator",
    "SimilarityNetworkFusion",
    "CisTransAnalyzer",
    "PathwayActivityScorer",
    "MethylationAnalyzer",
    "MetabolomicsIntegrator",
    "EpigenomicsIntegrator",
    "MultiOmicsGraphProjector",
]
