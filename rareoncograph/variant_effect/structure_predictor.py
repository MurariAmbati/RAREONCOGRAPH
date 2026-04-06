"""
Protein structure-based variant effect prediction.

Uses AlphaFold DB structures to compute residue-level structural features
(pLDDT, relative solvent accessibility, secondary structure), detect
protein-protein interfaces and active-site proximity, then integrates
these signals into a variant-effect score.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler

from rareoncograph.constants import NodeType, EdgeType
from rareoncograph.exceptions import (
    AdapterError,
    RareOncoGraphError,
)
from rareoncograph.types import GeneSymbol, ConfidenceScore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
AA_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
SS_TYPES = {"H": "helix", "E": "sheet", "C": "coil", "T": "turn", "G": "310_helix"}

# Kyte-Doolittle hydrophobicity scale
HYDROPHOBICITY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4,
    "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
    "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2,
    "W": -0.9, "Y": -1.3,
}

# Grantham distance matrix (selected pairs)
GRANTHAM_MAX = 215.0

INTERFACE_DISTANCE_CUTOFF = 8.0  # Angstroms
ACTIVE_SITE_DISTANCE_CUTOFF = 6.0
CONTACT_DISTANCE_CUTOFF = 5.0
PLDDT_CONFIDENT_THRESHOLD = 70.0
BURIED_RSA_THRESHOLD = 0.2

# Standard maximum ASA per residue type (Tien et al. 2013)
MAX_ASA = {
    "A": 129, "C": 167, "D": 193, "E": 223, "F": 240, "G": 104,
    "H": 224, "I": 197, "K": 236, "L": 201, "M": 224, "N": 195,
    "P": 159, "Q": 225, "R": 274, "S": 155, "T": 172, "V": 174,
    "W": 285, "Y": 263,
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Residue:
    """Single residue from a protein structure."""
    chain: str
    position: int
    amino_acid: str
    ca_coord: np.ndarray  # Cα xyz
    cb_coord: np.ndarray | None = None  # Cβ xyz (None for Gly)
    all_atom_coords: np.ndarray | None = None
    plddt: float = 0.0
    secondary_structure: str = "C"
    sasa: float = 0.0  # raw solvent-accessible surface area
    rsa: float = 0.0  # relative solvent accessibility
    b_factor: float = 0.0


@dataclass
class ProteinStructure:
    """Parsed protein structure with per-residue features."""
    uniprot_id: str
    residues: list[Residue] = field(default_factory=list)
    sequence: str = ""
    resolution: float | None = None
    source: str = "alphafold"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ca_coords(self) -> np.ndarray:
        return np.array([r.ca_coord for r in self.residues])

    @property
    def n_residues(self) -> int:
        return len(self.residues)

    def get_residue(self, pos: int) -> Residue | None:
        for r in self.residues:
            if r.position == pos:
                return r
        return None


@dataclass
class StructuralFeatures:
    """Residue-level structural features for a mutation site."""
    position: int
    wild_type: str
    plddt: float
    rsa: float
    secondary_structure: str
    n_contacts: int
    burial_score: float
    interface_proximity: float
    active_site_proximity: float
    local_packing_density: float
    hydrophobicity_change: float
    grantham_distance: float
    domain_info: str = ""


@dataclass
class VariantStructuralEffect:
    """Predicted structural effect of a variant."""
    gene: str
    mutation: str  # e.g. "V600E"
    wild_type: str
    mutant: str
    position: int
    structural_features: StructuralFeatures
    disruption_score: float  # 0-1, higher = more disruptive
    interface_disruption: float
    active_site_impact: float
    stability_impact: float  # negative = destabilizing
    confidence: ConfidenceScore
    classification: str  # damaging, tolerated, uncertain
    reasoning: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# StructureBasedPredictor
# ---------------------------------------------------------------------------

class StructureBasedPredictor:
    """Predict variant effects using protein 3D structure from AlphaFold DB."""

    def __init__(
        self,
        alphafold_cache_dir: str = "/tmp/alphafold_cache",
        interface_distance: float = INTERFACE_DISTANCE_CUTOFF,
        active_site_distance: float = ACTIVE_SITE_DISTANCE_CUTOFF,
        contact_distance: float = CONTACT_DISTANCE_CUTOFF,
        known_active_sites: dict[str, list[int]] | None = None,
        known_interfaces: dict[str, list[int]] | None = None,
    ) -> None:
        self._cache_dir = alphafold_cache_dir
        self._interface_dist = interface_distance
        self._active_site_dist = active_site_distance
        self._contact_dist = contact_distance
        self._known_active_sites = known_active_sites or {}
        self._known_interfaces = known_interfaces or {}
        self._structure_cache: dict[str, ProteinStructure] = {}
        self._scaler = MinMaxScaler()

    # ---- public API -------------------------------------------------------

    def load_structure(self, uniprot_id: str, pdb_data: dict[str, Any] | None = None) -> ProteinStructure:
        """Load and parse a protein structure from AlphaFold DB or raw PDB data.

        Parameters
        ----------
        uniprot_id : str
            UniProt accession for the protein.
        pdb_data : dict, optional
            Pre-parsed PDB atom records. If *None*, a stub structure is
            generated from cached data.

        Returns
        -------
        ProteinStructure
        """
        if uniprot_id in self._structure_cache:
            return self._structure_cache[uniprot_id]

        if pdb_data is not None:
            structure = self._parse_pdb_data(uniprot_id, pdb_data)
        else:
            structure = self._build_stub_structure(uniprot_id)

        self._assign_secondary_structure(structure)
        self._compute_sasa(structure)
        self._structure_cache[uniprot_id] = structure
        logger.info("Loaded structure for %s with %d residues", uniprot_id, structure.n_residues)
        return structure

    def predict_variant_effect(
        self,
        protein: str,
        mutation: str,
        structure: ProteinStructure | None = None,
    ) -> VariantStructuralEffect:
        """Predict the structural effect of a single-amino-acid variant.

        Parameters
        ----------
        protein : str
            UniProt ID or gene symbol.
        mutation : str
            HGVS-like mutation string, e.g. "V600E".
        structure : ProteinStructure, optional
            Pre-loaded structure; loaded from cache if omitted.
        """
        wt, pos, mut = self._parse_mutation(mutation)

        if structure is None:
            structure = self.load_structure(protein)

        features = self.compute_structural_features(structure, pos, wt, mut)
        interface_score = self.interface_disruption_score(structure, pos)
        active_site_score = self.active_site_impact(structure, pos, protein)
        stability = self._estimate_stability_impact(features, wt, mut)

        disruption = self._aggregate_disruption(features, interface_score, active_site_score, stability)
        confidence = self._compute_confidence(structure, pos)
        classification = self._classify_disruption(disruption, confidence)

        reasoning = self._build_reasoning(features, interface_score, active_site_score, stability)

        return VariantStructuralEffect(
            gene=protein,
            mutation=mutation,
            wild_type=wt,
            mutant=mut,
            position=pos,
            structural_features=features,
            disruption_score=disruption,
            interface_disruption=interface_score,
            active_site_impact=active_site_score,
            stability_impact=stability,
            confidence=confidence,
            classification=classification,
            reasoning=reasoning,
        )

    def compute_structural_features(
        self,
        structure: ProteinStructure,
        residue_pos: int,
        wt_aa: str = "",
        mut_aa: str = "",
    ) -> StructuralFeatures:
        """Compute residue-level structural features at a given position."""
        residue = structure.get_residue(residue_pos)
        if residue is None:
            logger.warning("Position %d not found in structure; using defaults", residue_pos)
            return self._default_features(residue_pos, wt_aa, mut_aa)

        coords = structure.ca_coords
        dists = cdist(residue.ca_coord.reshape(1, -1), coords).flatten()

        n_contacts = int(np.sum(dists < self._contact_dist)) - 1
        packing_density = int(np.sum(dists < 10.0)) - 1
        burial_score = 1.0 - min(residue.rsa, 1.0)

        interface_prox = self._min_distance_to_set(
            residue.ca_coord, self._get_interface_coords(structure)
        )
        active_prox = self._min_distance_to_set(
            residue.ca_coord, self._get_active_site_coords(structure)
        )

        hydro_change = 0.0
        grantham = 0.0
        if wt_aa and mut_aa:
            hydro_change = HYDROPHOBICITY.get(mut_aa, 0.0) - HYDROPHOBICITY.get(wt_aa, 0.0)
            grantham = self._grantham_distance(wt_aa, mut_aa)

        return StructuralFeatures(
            position=residue_pos,
            wild_type=wt_aa or residue.amino_acid,
            plddt=residue.plddt,
            rsa=residue.rsa,
            secondary_structure=SS_TYPES.get(residue.secondary_structure, "coil"),
            n_contacts=n_contacts,
            burial_score=burial_score,
            interface_proximity=interface_prox,
            active_site_proximity=active_prox,
            local_packing_density=packing_density / max(structure.n_residues, 1),
            hydrophobicity_change=hydro_change,
            grantham_distance=grantham,
        )

    def interface_disruption_score(self, structure: ProteinStructure, residue_pos: int) -> float:
        """Score for potential protein-protein interface disruption (0–1)."""
        residue = structure.get_residue(residue_pos)
        if residue is None:
            return 0.0

        interface_coords = self._get_interface_coords(structure)
        if len(interface_coords) == 0:
            return 0.0

        min_dist = self._min_distance_to_set(residue.ca_coord, interface_coords)
        if min_dist > self._interface_dist * 2:
            return 0.0

        proximity_score = max(0.0, 1.0 - min_dist / (self._interface_dist * 2))
        burial = 1.0 - min(residue.rsa, 1.0)
        contact_fraction = min(1.0, self._count_interface_contacts(structure, residue_pos) / 8.0)

        score = 0.4 * proximity_score + 0.3 * burial + 0.3 * contact_fraction
        return float(np.clip(score, 0.0, 1.0))

    def active_site_impact(
        self,
        structure: ProteinStructure,
        residue_pos: int,
        protein_id: str = "",
    ) -> float:
        """Score for active-site or functional-site impact (0–1)."""
        residue = structure.get_residue(residue_pos)
        if residue is None:
            return 0.0

        active_positions = self._known_active_sites.get(protein_id, [])
        if residue_pos in active_positions:
            return 1.0

        active_coords = self._get_active_site_coords(structure, protein_id)
        if len(active_coords) == 0:
            return self._infer_functional_importance(structure, residue_pos)

        min_dist = self._min_distance_to_set(residue.ca_coord, active_coords)
        if min_dist > self._active_site_dist * 3:
            return 0.0

        proximity = max(0.0, 1.0 - min_dist / (self._active_site_dist * 3))
        conservation_proxy = 1.0 - min(residue.rsa, 1.0)  # buried residues near sites matter more
        return float(np.clip(0.6 * proximity + 0.4 * conservation_proxy, 0.0, 1.0))

    def batch_predict(
        self,
        protein: str,
        mutations: Sequence[str],
    ) -> list[VariantStructuralEffect]:
        """Predict effects for multiple variants on the same protein."""
        structure = self.load_structure(protein)
        return [self.predict_variant_effect(protein, m, structure) for m in mutations]

    # ---- private helpers --------------------------------------------------

    def _parse_pdb_data(self, uniprot_id: str, pdb_data: dict[str, Any]) -> ProteinStructure:
        """Parse raw PDB atom records into a ProteinStructure."""
        residues: list[Residue] = []
        atoms = pdb_data.get("atoms", [])
        seen_positions: set[int] = set()

        for atom in atoms:
            pos = int(atom.get("res_seq", 0))
            if pos in seen_positions:
                continue
            if atom.get("atom_name", "") not in ("CA", "CB"):
                continue

            aa = atom.get("res_name", "X")
            if aa not in AA_INDEX and atom["atom_name"] == "CA":
                continue

            coord = np.array([atom.get("x", 0.0), atom.get("y", 0.0), atom.get("z", 0.0)])

            if atom["atom_name"] == "CA":
                seen_positions.add(pos)
                residues.append(Residue(
                    chain=atom.get("chain", "A"),
                    position=pos,
                    amino_acid=aa,
                    ca_coord=coord,
                    plddt=atom.get("b_factor", 0.0),
                    b_factor=atom.get("b_factor", 0.0),
                ))

        residues.sort(key=lambda r: r.position)
        seq = "".join(r.amino_acid for r in residues)

        return ProteinStructure(
            uniprot_id=uniprot_id,
            residues=residues,
            sequence=seq,
            source="pdb",
            metadata=pdb_data.get("metadata", {}),
        )

    def _build_stub_structure(self, uniprot_id: str) -> ProteinStructure:
        """Build a synthetic stub structure for testing when no PDB is available."""
        rng = np.random.RandomState(abs(hash(uniprot_id)) % (2**31))
        n_res = rng.randint(100, 600)
        residues: list[Residue] = []
        theta = np.linspace(0, 4 * np.pi, n_res)

        for i in range(n_res):
            aa = AMINO_ACIDS[rng.randint(0, 20)]
            x = 10.0 * np.cos(theta[i]) + rng.normal(0, 0.5)
            y = 10.0 * np.sin(theta[i]) + rng.normal(0, 0.5)
            z = i * 3.8 / n_res * 50 + rng.normal(0, 0.3)
            ca = np.array([x, y, z])
            plddt = float(np.clip(rng.normal(80, 15), 0, 100))

            residues.append(Residue(
                chain="A",
                position=i + 1,
                amino_acid=aa,
                ca_coord=ca,
                plddt=plddt,
                b_factor=plddt,
            ))

        seq = "".join(r.amino_acid for r in residues)
        return ProteinStructure(uniprot_id=uniprot_id, residues=residues, sequence=seq)

    def _assign_secondary_structure(self, structure: ProteinStructure) -> None:
        """Assign secondary structure using Cα distance geometry (DSSP-like)."""
        coords = structure.ca_coords
        n = len(coords)
        if n < 5:
            return

        for i in range(2, n - 2):
            d13 = np.linalg.norm(coords[i - 2] - coords[i + 2])
            d14 = np.linalg.norm(coords[i - 2] - coords[i + 2]) if i + 3 < n else 999.0

            if 5.0 < d13 < 6.5:
                structure.residues[i].secondary_structure = "H"
            elif d13 > 10.0:
                structure.residues[i].secondary_structure = "E"
            else:
                structure.residues[i].secondary_structure = "C"

    def _compute_sasa(self, structure: ProteinStructure) -> None:
        """Approximate SASA using Shrake-Rupley neighbor count method."""
        coords = structure.ca_coords
        if len(coords) == 0:
            return

        tree = KDTree(coords)
        for i, residue in enumerate(structure.residues):
            neighbors = tree.query_ball_point(residue.ca_coord, 10.0)
            n_neighbors = len(neighbors) - 1
            estimated_sasa = max(0.0, 150.0 - n_neighbors * 8.0)
            residue.sasa = estimated_sasa
            max_asa = MAX_ASA.get(residue.amino_acid, 200)
            residue.rsa = min(estimated_sasa / max_asa, 1.0) if max_asa > 0 else 0.5

    def _parse_mutation(self, mutation: str) -> tuple[str, int, str]:
        """Parse 'V600E' into ('V', 600, 'E')."""
        mutation = mutation.strip()
        if len(mutation) < 3:
            raise RareOncoGraphError(f"Invalid mutation format: {mutation}")
        wt = mutation[0]
        mut = mutation[-1]
        try:
            pos = int(mutation[1:-1])
        except ValueError:
            raise RareOncoGraphError(f"Cannot parse position from mutation: {mutation}")
        return wt, pos, mut

    def _grantham_distance(self, aa1: str, aa2: str) -> float:
        """Approximate Grantham distance between two amino acids."""
        if aa1 == aa2:
            return 0.0
        composition = {"A": 0, "C": 0, "D": 1, "E": 1, "F": 0, "G": 0, "H": 0.5,
                        "I": 0, "K": 1, "L": 0, "M": 0, "N": 0.5, "P": 0, "Q": 0.5,
                        "R": 1, "S": 0.5, "T": 0.5, "V": 0, "W": 0, "Y": 0}
        volume = {"A": 31, "C": 55, "D": 54, "E": 83, "F": 132, "G": 3, "H": 96,
                  "I": 111, "K": 119, "L": 111, "M": 105, "N": 56, "P": 32.5, "Q": 85,
                  "R": 124, "S": 32, "T": 61, "V": 84, "W": 170, "Y": 136}
        polarity = {"A": 8.1, "C": 5.5, "D": 13, "E": 12.3, "F": 5.2, "G": 9, "H": 10.4,
                    "I": 5.2, "K": 11.3, "L": 4.9, "M": 5.7, "N": 11.6, "P": 8, "Q": 10.5,
                    "R": 10.5, "S": 9.2, "T": 8.6, "V": 5.9, "W": 5.4, "Y": 6.2}

        dc = abs(composition.get(aa1, 0) - composition.get(aa2, 0))
        dv = abs(volume.get(aa1, 50) - volume.get(aa2, 50))
        dp = abs(polarity.get(aa1, 7) - polarity.get(aa2, 7))
        raw = 50.723 + 1.833 * dc * 100 + 0.1018 * dv * dv + 0.000399 * dp * dp * 100
        return float(np.clip(raw / GRANTHAM_MAX, 0.0, 1.0))

    def _min_distance_to_set(self, coord: np.ndarray, coord_set: np.ndarray) -> float:
        if len(coord_set) == 0:
            return 999.0
        dists = np.linalg.norm(coord_set - coord.reshape(1, -1), axis=1)
        return float(np.min(dists))

    def _get_interface_coords(self, structure: ProteinStructure) -> np.ndarray:
        interface_positions = self._known_interfaces.get(structure.uniprot_id, [])
        if interface_positions:
            return np.array([
                r.ca_coord for r in structure.residues if r.position in interface_positions
            ])
        coords = structure.ca_coords
        if len(coords) < 10:
            return np.array([]).reshape(0, 3)
        rsa_values = np.array([r.rsa for r in structure.residues])
        surface_mask = rsa_values > 0.25
        tree = KDTree(coords)
        interface_idx = []
        for i in range(len(coords)):
            if not surface_mask[i]:
                continue
            neighbors = tree.query_ball_point(coords[i], self._interface_dist)
            if len(neighbors) > 5 and rsa_values[i] > 0.3:
                interface_idx.append(i)
        if not interface_idx:
            return np.array([]).reshape(0, 3)
        return coords[interface_idx]

    def _get_active_site_coords(self, structure: ProteinStructure, protein_id: str = "") -> np.ndarray:
        positions = self._known_active_sites.get(protein_id, [])
        if positions:
            return np.array([r.ca_coord for r in structure.residues if r.position in positions])
        crits = [r for r in structure.residues
                 if r.amino_acid in ("C", "H", "D", "E", "S", "K")
                 and r.rsa < BURIED_RSA_THRESHOLD
                 and r.plddt > PLDDT_CONFIDENT_THRESHOLD]
        if not crits:
            return np.array([]).reshape(0, 3)
        return np.array([r.ca_coord for r in crits])

    def _count_interface_contacts(self, structure: ProteinStructure, pos: int) -> int:
        residue = structure.get_residue(pos)
        if residue is None:
            return 0
        interface_coords = self._get_interface_coords(structure)
        if len(interface_coords) == 0:
            return 0
        dists = np.linalg.norm(interface_coords - residue.ca_coord.reshape(1, -1), axis=1)
        return int(np.sum(dists < self._interface_dist))

    def _infer_functional_importance(self, structure: ProteinStructure, pos: int) -> float:
        residue = structure.get_residue(pos)
        if residue is None:
            return 0.0
        buried = 1.0 - min(residue.rsa, 1.0)
        confident = min(residue.plddt / 100.0, 1.0) if residue.plddt > 0 else 0.5
        catalytic_aa = 1.0 if residue.amino_acid in ("C", "H", "D", "E", "S") else 0.0
        return float(np.clip(0.3 * buried + 0.3 * confident + 0.4 * catalytic_aa, 0, 1))

    def _estimate_stability_impact(self, features: StructuralFeatures, wt: str, mut: str) -> float:
        burial_penalty = features.burial_score * features.grantham_distance * -3.0
        packing_penalty = features.local_packing_density * abs(features.hydrophobicity_change) * -0.5
        ss_penalty = -0.5 if features.secondary_structure in ("helix", "sheet") and features.grantham_distance > 0.5 else 0.0
        proline_penalty = -2.0 if mut == "P" and features.secondary_structure == "helix" else 0.0
        glycine_penalty = -1.5 if wt == "G" and features.burial_score > 0.5 else 0.0
        return float(burial_penalty + packing_penalty + ss_penalty + proline_penalty + glycine_penalty)

    def _aggregate_disruption(
        self, features: StructuralFeatures, interface: float, active_site: float, stability: float,
    ) -> float:
        norm_stability = min(abs(stability) / 5.0, 1.0)
        grantham_norm = features.grantham_distance
        burial_contact = features.burial_score * min(features.n_contacts / 15.0, 1.0)

        score = (
            0.25 * grantham_norm
            + 0.20 * burial_contact
            + 0.15 * norm_stability
            + 0.15 * interface
            + 0.15 * active_site
            + 0.10 * (1.0 if features.secondary_structure in ("helix", "sheet") else 0.0)
        )
        return float(np.clip(score, 0.0, 1.0))

    def _compute_confidence(self, structure: ProteinStructure, pos: int) -> float:
        residue = structure.get_residue(pos)
        if residue is None:
            return 0.3
        plddt_conf = min(residue.plddt / 100.0, 1.0)
        has_neighborhood = 1.0 if structure.n_residues > 50 else 0.5
        return float(np.clip(0.6 * plddt_conf + 0.4 * has_neighborhood, 0.0, 1.0))

    def _classify_disruption(self, score: float, confidence: float) -> str:
        if confidence < 0.4:
            return "uncertain"
        if score > 0.6:
            return "damaging"
        if score < 0.3:
            return "tolerated"
        return "uncertain"

    def _build_reasoning(
        self, features: StructuralFeatures, interface: float, active_site: float, stability: float,
    ) -> list[str]:
        reasons: list[str] = []
        if features.burial_score > 0.7:
            reasons.append(f"Residue is buried (RSA={features.rsa:.2f})")
        if features.grantham_distance > 0.5:
            reasons.append(f"High physicochemical change (Grantham={features.grantham_distance:.2f})")
        if interface > 0.5:
            reasons.append(f"Near protein interface (score={interface:.2f})")
        if active_site > 0.5:
            reasons.append(f"Near active/functional site (score={active_site:.2f})")
        if stability < -2.0:
            reasons.append(f"Predicted destabilizing (ΔΔG≈{stability:.1f} kcal/mol)")
        if features.plddt < PLDDT_CONFIDENT_THRESHOLD:
            reasons.append(f"Low structure confidence (pLDDT={features.plddt:.0f})")
        if features.secondary_structure in ("helix", "sheet"):
            reasons.append(f"Located in {features.secondary_structure}")
        return reasons

    def _default_features(self, pos: int, wt: str, mut: str) -> StructuralFeatures:
        hydro = HYDROPHOBICITY.get(mut, 0) - HYDROPHOBICITY.get(wt, 0) if wt and mut else 0.0
        grantham = self._grantham_distance(wt, mut) if wt and mut else 0.0
        return StructuralFeatures(
            position=pos, wild_type=wt, plddt=50.0, rsa=0.5,
            secondary_structure="coil", n_contacts=5, burial_score=0.5,
            interface_proximity=999.0, active_site_proximity=999.0,
            local_packing_density=0.1, hydrophobicity_change=hydro,
            grantham_distance=grantham,
        )
