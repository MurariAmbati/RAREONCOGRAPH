"""
TrialConnector: integrates clinical trials from ClinicalTrials.gov into
the knowledge graph as ClinicalTrial and Cohort nodes linked to diseases,
drugs, genes, and anatomical sites.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.types import ClinicalTrialInfo, GraphEdge, GraphNode

logger = logging.getLogger(__name__)


def _make_id(prefix: str, *parts: str) -> str:
    raw = ":".join(parts)
    h = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"{prefix}_{h}"


@dataclass
class CohortRecord:
    """A cohort / arm within a clinical trial."""
    cohort_id: str
    trial_nct_id: str
    label: str
    arm_type: str | None = None          # experimental, control, etc.
    enrollment: int | None = None
    description: str | None = None
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialDiseaseLink:
    """Association between a trial and a disease."""
    nct_id: str
    disease_node_id: str
    is_primary: bool = True


@dataclass
class TrialDrugLink:
    """Association between a trial and a drug."""
    nct_id: str
    drug_name: str
    drug_node_id: str | None = None
    is_investigational: bool = True


@dataclass
class TrialBiomarkerLink:
    """Association between a trial and a biomarker (gene/variant)."""
    nct_id: str
    gene_symbol: str | None = None
    variant_key: str | None = None
    gene_node_id: str | None = None
    variant_node_id: str | None = None
    is_inclusion: bool = True


class TrialConnector:
    """
    Builds the clinical trial portion of the knowledge graph:
      - ClinicalTrial nodes
      - Cohort nodes and PART_OF edges
      - Trial → Disease edges (STUDIED_IN)
      - Trial → Drug edges (TESTED_IN)
      - Trial → Gene/Variant biomarker edges (TARGETS / BIOMARKER_OF)
      - Trial ↔ AnatomicalSite edges
    """

    def __init__(self, builder: Any) -> None:
        self._builder = builder
        self._trial_nodes: dict[str, str] = {}    # nct_id → node_id
        self._cohort_nodes: dict[str, str] = {}
        self._stats: dict[str, int] = {
            "trials": 0,
            "cohorts": 0,
            "disease_links": 0,
            "drug_links": 0,
            "biomarker_links": 0,
            "site_links": 0,
        }

    # -- Trial node creation ---------------------------------------------

    def add_trial(self, trial: ClinicalTrialInfo,
                  source: DataSource = DataSource.CLINICALTRIALS) -> str:
        """Create a ClinicalTrial node."""
        nct_id = trial.nct_id
        if nct_id in self._trial_nodes:
            return self._trial_nodes[nct_id]

        node_id = _make_id("CT", nct_id)
        props: dict[str, Any] = {"nct_id": nct_id}
        if trial.phase:
            props["phase"] = trial.phase
        if trial.status:
            props["status"] = trial.status
        if trial.start_date:
            props["start_date"] = trial.start_date
        if trial.completion_date:
            props["completion_date"] = trial.completion_date
        if trial.enrollment is not None:
            props["enrollment"] = trial.enrollment
        if trial.study_type:
            props["study_type"] = trial.study_type
        if trial.sponsor:
            props["sponsor"] = trial.sponsor
        if trial.conditions:
            props["conditions"] = trial.conditions[:20]
        if trial.interventions:
            props["interventions"] = trial.interventions[:20]

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.CLINICAL_TRIAL,
            label=trial.title or nct_id,
            properties=props,
            sources=[source],
        )
        self._builder.add_node(node)
        self._trial_nodes[nct_id] = node_id
        self._stats["trials"] += 1
        return node_id

    def add_trials_batch(self, trials: list[ClinicalTrialInfo],
                         source: DataSource = DataSource.CLINICALTRIALS) -> list[str]:
        ids = [self.add_trial(t, source) for t in trials]
        logger.info("Added %d trial nodes", len(ids))
        return ids

    # -- Cohort creation -------------------------------------------------

    def add_cohort(self, record: CohortRecord,
                   source: DataSource = DataSource.CLINICALTRIALS) -> str:
        """Create a Cohort node and link it to its trial."""
        key = f"{record.trial_nct_id}:{record.cohort_id}"
        if key in self._cohort_nodes:
            return self._cohort_nodes[key]

        node_id = _make_id("COH", key)
        props: dict[str, Any] = {
            "cohort_id": record.cohort_id,
            "trial_nct_id": record.trial_nct_id,
        }
        if record.arm_type:
            props["arm_type"] = record.arm_type
        if record.enrollment is not None:
            props["enrollment"] = record.enrollment
        if record.description:
            props["description"] = record.description[:500]
        props.update(record.properties)

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.COHORT,
            label=record.label,
            properties=props,
            sources=[source],
        )
        self._builder.add_node(node)
        self._cohort_nodes[key] = node_id
        self._stats["cohorts"] += 1

        # PART_OF → trial
        trial_nid = self._trial_nodes.get(record.trial_nct_id)
        if trial_nid:
            edge = GraphEdge(
                edge_id=_make_id("E", node_id, "part_of", trial_nid),
                source_id=node_id,
                target_id=trial_nid,
                edge_type=EdgeType.PART_OF,
                weight=1.0,
                properties={},
                sources=[source],
            )
            self._builder.add_edge(edge)

        return node_id

    def add_cohorts_batch(self, records: list[CohortRecord],
                          source: DataSource = DataSource.CLINICALTRIALS) -> list[str]:
        ids = [self.add_cohort(r, source) for r in records]
        logger.info("Added %d cohort nodes", len(ids))
        return ids

    # -- Trial ↔ Disease links -------------------------------------------

    def link_trial_to_disease(self, link: TrialDiseaseLink,
                              source: DataSource = DataSource.CLINICALTRIALS) -> str | None:
        trial_nid = self._trial_nodes.get(link.nct_id)
        if not trial_nid:
            return None

        edge_id = _make_id("E", trial_nid, "studied_in", link.disease_node_id)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=trial_nid,
            target_id=link.disease_node_id,
            edge_type=EdgeType.STUDIED_IN,
            weight=1.0 if link.is_primary else 0.5,
            properties={"is_primary": link.is_primary},
            sources=[source],
        )
        self._builder.add_edge(edge)
        self._stats["disease_links"] += 1
        return edge_id

    def link_trials_to_diseases(self, links: list[TrialDiseaseLink],
                                source: DataSource = DataSource.CLINICALTRIALS) -> int:
        count = 0
        for link in links:
            if self.link_trial_to_disease(link, source):
                count += 1
        logger.info("Linked %d trials to diseases", count)
        return count

    # -- Trial ↔ Drug links ---------------------------------------------

    def link_trial_to_drug(self, link: TrialDrugLink,
                           source: DataSource = DataSource.CLINICALTRIALS) -> str | None:
        trial_nid = self._trial_nodes.get(link.nct_id)
        if not trial_nid:
            return None

        # Create drug node if needed
        drug_nid = link.drug_node_id
        if not drug_nid:
            drug_nid = _make_id("DRG", link.drug_name.lower().strip())
            existing = self._builder.get_node(drug_nid)
            if not existing:
                drug_node = GraphNode(
                    node_id=drug_nid,
                    node_type=NodeType.DRUG,
                    label=link.drug_name,
                    properties={"name": link.drug_name},
                    sources=[source],
                )
                self._builder.add_node(drug_node)

        edge_id = _make_id("E", trial_nid, "tests", drug_nid)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=trial_nid,
            target_id=drug_nid,
            edge_type=EdgeType.TESTED_IN,
            weight=1.0,
            properties={"is_investigational": link.is_investigational},
            sources=[source],
        )
        self._builder.add_edge(edge)
        self._stats["drug_links"] += 1
        return edge_id

    def link_trials_to_drugs(self, links: list[TrialDrugLink],
                             source: DataSource = DataSource.CLINICALTRIALS) -> int:
        count = 0
        for link in links:
            if self.link_trial_to_drug(link, source):
                count += 1
        logger.info("Linked %d trials to drugs", count)
        return count

    # -- Trial ↔ Biomarker (Gene / Variant) links -----------------------

    def link_trial_to_biomarker(self, link: TrialBiomarkerLink,
                                source: DataSource = DataSource.CLINICALTRIALS) -> list[str]:
        """Link a trial to gene and/or variant biomarkers."""
        trial_nid = self._trial_nodes.get(link.nct_id)
        if not trial_nid:
            return []

        edge_ids = []

        if link.gene_node_id:
            eid = _make_id("E", trial_nid, "biomarker_gene", link.gene_node_id)
            edge = GraphEdge(
                edge_id=eid,
                source_id=trial_nid,
                target_id=link.gene_node_id,
                edge_type=EdgeType.TARGETS,
                weight=1.0,
                properties={
                    "biomarker_type": "gene",
                    "is_inclusion": link.is_inclusion,
                },
                sources=[source],
            )
            self._builder.add_edge(edge)
            edge_ids.append(eid)
            self._stats["biomarker_links"] += 1

        if link.variant_node_id:
            eid = _make_id("E", trial_nid, "biomarker_var", link.variant_node_id)
            edge = GraphEdge(
                edge_id=eid,
                source_id=trial_nid,
                target_id=link.variant_node_id,
                edge_type=EdgeType.TARGETS,
                weight=1.0,
                properties={
                    "biomarker_type": "variant",
                    "is_inclusion": link.is_inclusion,
                },
                sources=[source],
            )
            self._builder.add_edge(edge)
            edge_ids.append(eid)
            self._stats["biomarker_links"] += 1

        return edge_ids

    # -- Trial ↔ AnatomicalSite ----------------------------------------

    def link_trial_to_site(self, nct_id: str, site_node_id: str,
                           source: DataSource = DataSource.CLINICALTRIALS) -> str | None:
        trial_nid = self._trial_nodes.get(nct_id)
        if not trial_nid:
            return None

        edge_id = _make_id("E", trial_nid, "site", site_node_id)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=trial_nid,
            target_id=site_node_id,
            edge_type=EdgeType.LOCATED_IN,
            weight=1.0,
            properties={},
            sources=[source],
        )
        self._builder.add_edge(edge)
        self._stats["site_links"] += 1
        return edge_id

    # -- Trial search helpers -------------------------------------------

    def get_trials_by_status(self, status: str) -> list[str]:
        results = []
        for nct_id, node_id in self._trial_nodes.items():
            node = self._builder.get_node(node_id)
            if node and node.properties.get("status", "").lower() == status.lower():
                results.append(node_id)
        return results

    def get_trials_by_phase(self, phase: str) -> list[str]:
        results = []
        for nct_id, node_id in self._trial_nodes.items():
            node = self._builder.get_node(node_id)
            if node and node.properties.get("phase", "").lower() == phase.lower():
                results.append(node_id)
        return results

    def get_rare_disease_trials(self, disease_node_ids: set[str]) -> list[str]:
        """Get trials linked to any of the specified rare disease nodes."""
        trial_ids = []
        for nct_id, trial_nid in self._trial_nodes.items():
            node = self._builder.get_node(trial_nid)
            if not node:
                continue
            conditions = node.properties.get("conditions", [])
            # Check by edge connections
            neighbors = self._builder.get_neighbors(trial_nid) if hasattr(self._builder, "get_neighbors") else []
            for neighbor_id, edge_data in neighbors:
                if neighbor_id in disease_node_ids:
                    trial_ids.append(trial_nid)
                    break
        return trial_ids

    # -- Statistics ------------------------------------------------------

    def statistics(self) -> dict[str, int]:
        return dict(self._stats)
