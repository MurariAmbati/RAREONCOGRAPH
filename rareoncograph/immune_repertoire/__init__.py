"""
Immune Repertoire Analyzer package for RareOncoGraph.

Comprehensive immune profiling for rare cancers including TCR repertoire
analysis, neoantigen prediction, tumor microenvironment deconvolution,
immunogenomics integration, and rare-cancer-specific immunity profiling.

Modules
-------
tcr_analyzer
    T-cell receptor repertoire analysis from sequencing data.
neoantigen_predictor
    Neoantigen prediction from somatic mutations with MHC-I binding.
tme_deconvolution
    Tumor microenvironment cell-type deconvolution from bulk RNA-seq.
immunogenomics
    Integration of immune features with genomic data.
rare_cancer_immunity
    Specialized immune profiling for rare cancers.
"""

from __future__ import annotations

from rareoncograph.immune_repertoire.immunogenomics import Immunogenomics
from rareoncograph.immune_repertoire.neoantigen_predictor import NeoantigenPredictor
from rareoncograph.immune_repertoire.rare_cancer_immunity import (
    RareCancerImmunityProfiler,
)
from rareoncograph.immune_repertoire.tcr_analyzer import TCRAnalyzer
from rareoncograph.immune_repertoire.tme_deconvolution import TMEDeconvolver

__all__ = [
    "TCRAnalyzer",
    "NeoantigenPredictor",
    "TMEDeconvolver",
    "Immunogenomics",
    "RareCancerImmunityProfiler",
]
