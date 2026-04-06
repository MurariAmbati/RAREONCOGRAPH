"""
NCIt concept parser.

Provides utility functions for parsing NCIt flat files (Thesaurus.txt),
OWL exports, and EVS API paginated responses into NCItConcept objects.
"""

from __future__ import annotations

import csv
import logging
from io import StringIO
from pathlib import Path
from typing import Any

from rareoncograph.ontologies.ncit.models import (
    NCItConcept,
    NCItDefinition,
    NCItProperty,
    NCItRelationship,
    NCItSynonym,
)

logger = logging.getLogger(__name__)


class NCItParser:
    """Parser for NCIt flat-file and EVS API response formats."""

    def parse_flat_file(self, filepath: Path) -> list[NCItConcept]:
        """Parse NCIt Thesaurus flat file (tab-delimited).

        The flat file contains one concept per line with columns:
        code, url, parents, synonyms, definition, display_name,
        concept_status, semantic_type, concept_in_subset

        Args:
            filepath: Path to the Thesaurus.txt file.

        Returns:
            List of parsed NCItConcept objects.
        """
        concepts = []
        try:
            with open(filepath, encoding="utf-8") as f:
                reader = csv.reader(f, delimiter="\t")
                for row in reader:
                    if len(row) < 8:
                        continue
                    concept = self._parse_flat_file_row(row)
                    if concept:
                        concepts.append(concept)
        except Exception as e:
            logger.error("Failed to parse NCIt flat file %s: %s", filepath, e)

        logger.info("Parsed %d concepts from NCIt flat file", len(concepts))
        return concepts

    def _parse_flat_file_row(self, row: list[str]) -> NCItConcept | None:
        """Parse a single row from the NCIt flat file."""
        if not row[0]:
            return None

        code = row[0].strip()
        parents = [p.strip() for p in row[2].split("|") if p.strip()] if len(row) > 2 else []
        synonyms_raw = row[3].split("|") if len(row) > 3 else []
        definition = row[4].strip() if len(row) > 4 else ""
        display_name = row[5].strip() if len(row) > 5 else code
        semantic_types = [row[7].strip()] if len(row) > 7 and row[7].strip() else []

        synonyms = [
            NCItSynonym(term=s.strip(), source="NCIt", type="FULL_SYN")
            for s in synonyms_raw if s.strip()
        ]
        definitions = [NCItDefinition(definition=definition, source="NCIt")] if definition else []

        return NCItConcept(
            code=code,
            preferred_name=display_name,
            display_name=display_name,
            semantic_types=semantic_types,
            definitions=definitions,
            synonyms=synonyms,
            parents=parents,
        )

    def parse_evs_search_results(
        self, data: dict[str, Any]
    ) -> list[NCItConcept]:
        """Parse EVS API search endpoint results."""
        concepts = []
        for item in data.get("concepts", []):
            concept = NCItConcept(
                code=item.get("code", ""),
                preferred_name=item.get("name", ""),
                display_name=item.get("name", ""),
                definitions=[],
                synonyms=[
                    NCItSynonym(term=s.get("name", ""))
                    for s in item.get("synonyms", [])
                ],
            )
            concepts.append(concept)
        return concepts

    def parse_evs_subtree(self, data: list[dict]) -> list[NCItConcept]:
        """Parse EVS API subtree response (list of concept summaries)."""
        concepts = []
        for item in data:
            concept = NCItConcept(
                code=item.get("code", ""),
                preferred_name=item.get("name", ""),
                display_name=item.get("name", ""),
                children=[
                    c.get("code", "")
                    for c in item.get("children", [])
                    if c.get("code")
                ],
            )
            concepts.append(concept)
        return concepts
