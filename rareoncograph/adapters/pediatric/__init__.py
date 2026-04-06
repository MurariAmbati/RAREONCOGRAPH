"""
Pediatric cancer data adapters for RareOncoGraph.

This sub-package integrates data from major pediatric oncology
resources:

* **St. Jude Cloud / PeCan** — somatic mutations, structural variants,
  gene expression, and clinical annotations for pediatric cancers.
* **OpenPBTA** — Open Pediatric Brain Tumor Atlas with somatic
  mutations, fusions, CNVs, and histology data.
* **OpenPedCan** — Open Pediatric Cancer project aggregating data
  across CBTTC, PNOC, GMKF, and TARGET cohorts.
* **PCDC** — Pediatric Cancer Data Commons providing harmonised
  clinical and outcome data across INSTRuCT, INTERACT, MaGIC, and
  other consortia.
"""

from rareoncograph.adapters.pediatric.stjude.adapter import StJudeAdapter
from rareoncograph.adapters.pediatric.openpbta.adapter import OpenPBTAAdapter
from rareoncograph.adapters.pediatric.openpedcan.adapter import OpenPedCanAdapter
from rareoncograph.adapters.pediatric.pcdc.adapter import PCDCAdapter

__all__ = [
    "StJudeAdapter",
    "OpenPBTAAdapter",
    "OpenPedCanAdapter",
    "PCDCAdapter",
]
