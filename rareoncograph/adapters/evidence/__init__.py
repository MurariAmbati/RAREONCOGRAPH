"""
Evidence adapters package for RareOncoGraph.

Provides adapter integrations for clinical and genomic evidence databases:
    civic    – CIViC (Clinical Interpretation of Variants in Cancer)
    clingen  – ClinGen (Clinical Genome Resource)
    metakb   – VICC Meta-Knowledgebase (harmonised cross-source evidence)
    clinvar  – ClinVar (NCBI variant pathogenicity classifications)

Also exposes the evidence hierarchy manager that resolves conflicts and
assigns AMP/ASCO/CAP tiers.
"""

from rareoncograph.adapters.evidence.civic.adapter import CIViCAdapter
from rareoncograph.adapters.evidence.clingen.adapter import ClinGenAdapter
from rareoncograph.adapters.evidence.clinvar.adapter import ClinVarAdapter
from rareoncograph.adapters.evidence.metakb.adapter import MetaKBAdapter
from rareoncograph.adapters.evidence.hierarchy import EvidenceHierarchyManager

__all__ = [
    "CIViCAdapter",
    "ClinGenAdapter",
    "ClinVarAdapter",
    "MetaKBAdapter",
    "EvidenceHierarchyManager",
]
