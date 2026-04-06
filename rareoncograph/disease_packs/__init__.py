"""
Disease Packs for RareOncoGraph.

Disease packs encapsulate curated, disease-specific knowledge for rare cancer
types. Each pack provides structured information about known drivers,
therapeutic targets, molecular subtypes, standard-of-care regimens, and
reference expression profiles. The pack registry supports auto-discovery,
lazy loading, and version tracking.

Usage::

    from rareoncograph.disease_packs import DiseasePackRegistry

    registry = DiseasePackRegistry()
    registry.auto_discover()

    acc_pack = registry.get("ACC")
    manifest = acc_pack.get_manifest()
    drivers = acc_pack.get_known_drivers()
"""

from rareoncograph.disease_packs.base_pack import BaseDiseasePack
from rareoncograph.disease_packs.pack_builder import DiseasePackBuilder
from rareoncograph.disease_packs.pack_loader import DiseasePackLoader
from rareoncograph.disease_packs.pack_registry import DiseasePackRegistry

__all__ = [
    "BaseDiseasePack",
    "DiseasePackBuilder",
    "DiseasePackLoader",
    "DiseasePackRegistry",
]
