"""
Evidence synthesis sub-package.

Combines grounded and scored evidence into clinical narratives:

- **EvidenceSynthesizer** – end-to-end synthesis orchestrator
- **NarrativeGenerator**  – template-based human-readable narratives
- **ConflictResolver**    – detect and resolve contradictory evidence
"""

from __future__ import annotations

from rareoncograph.evidence.synthesis.evidence_synthesizer import EvidenceSynthesizer
from rareoncograph.evidence.synthesis.narrative_generator import NarrativeGenerator
from rareoncograph.evidence.synthesis.conflict_resolver import ConflictResolver

__all__ = [
    "EvidenceSynthesizer",
    "NarrativeGenerator",
    "ConflictResolver",
]
