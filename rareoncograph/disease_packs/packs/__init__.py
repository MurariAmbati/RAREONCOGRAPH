"""
Built-in disease pack registration for RareOncoGraph.

This module imports and exposes all curated disease packs shipped with the
library. The :class:`DiseasePackRegistry` auto-discovery mechanism finds
these automatically, but they are also importable directly.
"""

from rareoncograph.disease_packs.packs.acc import AdrenocorticalCarcinomaPack
from rareoncograph.disease_packs.packs.chol import CholangiocarcinomaPack
from rareoncograph.disease_packs.packs.meso import MesotheliomaPack
from rareoncograph.disease_packs.packs.pcpg import PheochromocytomaParagangliomaPack
from rareoncograph.disease_packs.packs.thym import ThymomaPack
from rareoncograph.disease_packs.packs.ucs import UterineCarcinosarcomaPack
from rareoncograph.disease_packs.packs.uvm import UvealMelanomaPack

ALL_PACKS = [
    AdrenocorticalCarcinomaPack,
    CholangiocarcinomaPack,
    MesotheliomaPack,
    PheochromocytomaParagangliomaPack,
    ThymomaPack,
    UterineCarcinosarcomaPack,
    UvealMelanomaPack,
]

__all__ = [
    "AdrenocorticalCarcinomaPack",
    "CholangiocarcinomaPack",
    "MesotheliomaPack",
    "PheochromocytomaParagangliomaPack",
    "ThymomaPack",
    "UterineCarcinosarcomaPack",
    "UvealMelanomaPack",
    "ALL_PACKS",
]
