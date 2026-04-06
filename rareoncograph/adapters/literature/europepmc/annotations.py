"""
Europe PMC text-mined annotation parser and aggregator.

Parses and normalises annotations returned by the Europe PMC annotations
API (SciLite), covering gene/protein mentions, disease terms, chemical
entities, organism names, and Gene Ontology (GO) terms.

Reference: https://europepmc.org/AnnotationsApi
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from typing import Any, Optional, Sequence

from rareoncograph.adapters.literature.europepmc.models import EPMCAnnotation

logger = logging.getLogger(__name__)

# ── Annotation type constants ────────────────────────────────────────────────

TYPE_GENE_PROTEIN = "Gene_Proteins"
TYPE_DISEASE = "Diseases"
TYPE_CHEMICAL = "Chemicals"
TYPE_ORGANISM = "Organisms"
TYPE_GO_TERM = "GO_Terms"

ALL_ANNOTATION_TYPES = frozenset({
    TYPE_GENE_PROTEIN,
    TYPE_DISEASE,
    TYPE_CHEMICAL,
    TYPE_ORGANISM,
    TYPE_GO_TERM,
})

# ── URI prefix → database mappings ──────────────────────────────────────────

_URI_DB_MAP: dict[str, str] = {
    "https://identifiers.org/uniprot": "UniProt",
    "https://identifiers.org/ncbigene": "NCBI Gene",
    "https://www.omim.org/entry": "OMIM",
    "https://identifiers.org/mesh": "MeSH",
    "https://purl.obolibrary.org/obo/DOID": "DOID",
    "https://purl.obolibrary.org/obo/GO": "GO",
    "https://identifiers.org/chebi": "ChEBI",
    "https://identifiers.org/taxonomy": "NCBI Taxonomy",
}


def _infer_database(uri: str) -> str:
    """Infer the source database from an annotation URI."""
    for prefix, db in _URI_DB_MAP.items():
        if uri.startswith(prefix):
            return db
    return ""


class AnnotationAggregator:
    """Parse, normalise, and aggregate Europe PMC text-mined annotations.

    SciLite annotations are raw dicts from the REST API; this class
    converts them into typed :class:`EPMCAnnotation` models, deduplicates
    by exact text, counts frequency, and provides grouping utilities.
    """

    # ------------------------------------------------------------------
    # Core parsing
    # ------------------------------------------------------------------

    def parse_annotations(self, raw_annotations: list[dict[str, Any]]) -> list[EPMCAnnotation]:
        """Parse a list of raw annotation dicts into EPMCAnnotation models.

        Handles both the top-level annotations list and the nested
        ``annotations[].tags[]`` structure used by SciLite.
        """
        parsed: list[EPMCAnnotation] = []

        for entry in raw_annotations:
            # Some responses wrap annotations in a container
            inner_list = entry.get("annotations", [entry])
            if not isinstance(inner_list, list):
                inner_list = [entry]

            for ann in inner_list:
                parsed_ann = self._parse_single(ann)
                if parsed_ann:
                    parsed.append(parsed_ann)

        # Deduplicate and aggregate frequency
        return self._deduplicate(parsed)

    def _parse_single(self, raw: dict[str, Any]) -> Optional[EPMCAnnotation]:
        """Parse a single raw annotation entry."""
        ann_type = raw.get("type", "")
        exact = raw.get("exact", "")

        if not exact:
            # Try nested TextSentence / exact patterns
            exact = raw.get("text", "")

        if not exact:
            return None

        prefix = raw.get("prefix", "")
        postfix = raw.get("postfix", "")
        section = raw.get("section", "")
        uri = raw.get("uri", "")
        provider = raw.get("provider", "")
        ann_id = raw.get("id", raw.get("annotationId", ""))

        tags: list[str] = []
        for tag in raw.get("tags", []):
            if isinstance(tag, dict):
                tag_name = tag.get("name", tag.get("uri", ""))
                if tag_name:
                    tags.append(tag_name)
            elif isinstance(tag, str):
                tags.append(tag)

        # Infer type from URI if missing
        if not ann_type and uri:
            ann_type = self._infer_type_from_uri(uri)

        return EPMCAnnotation(
            annotation_id=str(ann_id),
            annotation_type=ann_type,
            exact_text=exact.strip(),
            section=section,
            prefix=prefix,
            postfix=postfix,
            uri=uri,
            provider=provider,
            tags=tags,
            frequency=1,
        )

    @staticmethod
    def _infer_type_from_uri(uri: str) -> str:
        """Infer annotation type from URI patterns."""
        lower = uri.lower()
        if "uniprot" in lower or "ncbigene" in lower:
            return TYPE_GENE_PROTEIN
        if "omim" in lower or "doid" in lower or "mesh/D" in lower:
            return TYPE_DISEASE
        if "chebi" in lower:
            return TYPE_CHEMICAL
        if "taxonomy" in lower:
            return TYPE_ORGANISM
        if "/GO" in uri or "obo/GO" in uri:
            return TYPE_GO_TERM
        return ""

    # ------------------------------------------------------------------
    # Deduplication & aggregation
    # ------------------------------------------------------------------

    @staticmethod
    def _deduplicate(annotations: list[EPMCAnnotation]) -> list[EPMCAnnotation]:
        """Deduplicate annotations by (type, normalised exact_text).

        Merges frequency counts and accumulates unique tags.
        """
        key_map: dict[tuple[str, str], EPMCAnnotation] = {}

        for ann in annotations:
            key = (ann.annotation_type, ann.exact_text.lower())
            if key in key_map:
                existing = key_map[key]
                existing.frequency += 1
                for tag in ann.tags:
                    if tag not in existing.tags:
                        existing.tags.append(tag)
                # Keep the first URI / provider
                if not existing.uri and ann.uri:
                    existing.uri = ann.uri
                if not existing.provider and ann.provider:
                    existing.provider = ann.provider
            else:
                key_map[key] = ann

        return list(key_map.values())

    # ------------------------------------------------------------------
    # Grouping & filtering
    # ------------------------------------------------------------------

    def group_by_type(
        self,
        annotations: list[EPMCAnnotation],
    ) -> dict[str, list[EPMCAnnotation]]:
        """Group annotations by their type."""
        groups: dict[str, list[EPMCAnnotation]] = defaultdict(list)
        for ann in annotations:
            groups[ann.annotation_type].append(ann)
        return dict(groups)

    def filter_by_type(
        self,
        annotations: list[EPMCAnnotation],
        annotation_type: str,
    ) -> list[EPMCAnnotation]:
        """Filter annotations to a specific type."""
        return [a for a in annotations if a.annotation_type == annotation_type]

    def get_genes(self, annotations: list[EPMCAnnotation]) -> list[EPMCAnnotation]:
        """Extract gene/protein annotations."""
        return self.filter_by_type(annotations, TYPE_GENE_PROTEIN)

    def get_diseases(self, annotations: list[EPMCAnnotation]) -> list[EPMCAnnotation]:
        """Extract disease annotations."""
        return self.filter_by_type(annotations, TYPE_DISEASE)

    def get_chemicals(self, annotations: list[EPMCAnnotation]) -> list[EPMCAnnotation]:
        """Extract chemical/drug annotations."""
        return self.filter_by_type(annotations, TYPE_CHEMICAL)

    def get_organisms(self, annotations: list[EPMCAnnotation]) -> list[EPMCAnnotation]:
        """Extract organism annotations."""
        return self.filter_by_type(annotations, TYPE_ORGANISM)

    def get_go_terms(self, annotations: list[EPMCAnnotation]) -> list[EPMCAnnotation]:
        """Extract Gene Ontology term annotations."""
        return self.filter_by_type(annotations, TYPE_GO_TERM)

    # ------------------------------------------------------------------
    # Annotation statistics
    # ------------------------------------------------------------------

    def top_entities(
        self,
        annotations: list[EPMCAnnotation],
        *,
        annotation_type: Optional[str] = None,
        top_n: int = 20,
    ) -> list[tuple[str, int]]:
        """Return the top-N most frequent entity mentions.

        Parameters
        ----------
        annotation_type:
            Optional filter by annotation type.
        top_n:
            Number of top entities to return.
        """
        filtered = annotations
        if annotation_type:
            filtered = self.filter_by_type(annotations, annotation_type)

        counter = Counter(a.exact_text for a in filtered)
        return counter.most_common(top_n)

    def co_mentioned_genes_diseases(
        self,
        annotations: list[EPMCAnnotation],
    ) -> list[tuple[str, str]]:
        """Find (gene, disease) pairs that co-occur in annotations.

        This is a simple section-level co-occurrence: pairs where a gene
        and a disease annotation share the same section.
        """
        groups = self.group_by_type(annotations)
        genes = groups.get(TYPE_GENE_PROTEIN, [])
        diseases = groups.get(TYPE_DISEASE, [])

        if not genes or not diseases:
            return []

        gene_by_section: dict[str, set[str]] = defaultdict(set)
        for g in genes:
            gene_by_section[g.section].add(g.exact_text)

        pairs: set[tuple[str, str]] = set()
        for d in diseases:
            for gene_text in gene_by_section.get(d.section, set()):
                pairs.add((gene_text, d.exact_text))

        return sorted(pairs)

    def summarise(self, annotations: list[EPMCAnnotation]) -> dict[str, Any]:
        """Generate a summary of annotations for an article."""
        groups = self.group_by_type(annotations)
        return {
            "total_annotations": len(annotations),
            "type_counts": {k: len(v) for k, v in groups.items()},
            "top_genes": self.top_entities(annotations, annotation_type=TYPE_GENE_PROTEIN, top_n=10),
            "top_diseases": self.top_entities(annotations, annotation_type=TYPE_DISEASE, top_n=10),
            "top_chemicals": self.top_entities(annotations, annotation_type=TYPE_CHEMICAL, top_n=10),
            "gene_disease_pairs": self.co_mentioned_genes_diseases(annotations)[:20],
        }
