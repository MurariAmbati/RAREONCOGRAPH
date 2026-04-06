"""
ClonalEvolutionSimulator — stochastic clonal evolution under treatment.

Simulates tumour clonal dynamics including:
- clone fitness landscapes with epistatic interactions
- mutation acquisition via Poisson process
- selection under drug pressure & neutral drift
- resistance emergence from pre-existing or de novo mutations
- Wright-Fisher / Moran-like discrete-generation evolution

Each clone is characterised by a set of driver/passenger mutations,
a fitness value, and drug-sensitivity profile.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.stats import poisson

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gene-drug resistance map (known oncology mechanisms)
# ---------------------------------------------------------------------------

_RESISTANCE_MUTATIONS: dict[str, list[dict[str, Any]]] = {
    "imatinib": [
        {"gene": "ABL1", "mutation": "T315I", "fitness_gain": 0.3, "sensitivity_reduction": 0.9},
        {"gene": "ABL1", "mutation": "E255K", "fitness_gain": 0.15, "sensitivity_reduction": 0.7},
    ],
    "erlotinib": [
        {"gene": "EGFR", "mutation": "T790M", "fitness_gain": 0.25, "sensitivity_reduction": 0.85},
        {"gene": "MET", "mutation": "amplification", "fitness_gain": 0.2, "sensitivity_reduction": 0.6},
    ],
    "vemurafenib": [
        {"gene": "NRAS", "mutation": "Q61K", "fitness_gain": 0.2, "sensitivity_reduction": 0.8},
        {"gene": "MAP2K1", "mutation": "C121S", "fitness_gain": 0.15, "sensitivity_reduction": 0.7},
    ],
}


@dataclass
class EvolutionaryClone:
    """A clone in the evolutionary simulation."""
    clone_id: str
    mutations: list[str]
    drivers: list[str] = field(default_factory=list)
    passengers: int = 0
    fitness: float = 1.0
    population: int = 10000
    drug_sensitivity: dict[str, float] = field(default_factory=dict)
    birth_generation: int = 0
    parent_id: Optional[str] = None
    is_extinct: bool = False


@dataclass
class EvolutionSnapshot:
    """State of the population at one generation."""
    generation: int
    total_population: int
    num_clones: int
    clone_data: list[dict[str, Any]]
    shannon_diversity: float
    dominant_clone_id: str
    dominant_frequency: float


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class ClonalEvolutionSimulator:
    """Stochastic clonal evolution simulator for tumour subclones."""

    def __init__(
        self,
        mutation_rate: float = 1e-6,
        driver_probability: float = 0.01,
        driver_fitness_mean: float = 0.1,
        driver_fitness_std: float = 0.05,
        carrying_capacity: int = int(1e9),
        death_rate: float = 0.3,
        seed: Optional[int] = None,
    ) -> None:
        self.mutation_rate = mutation_rate
        self.driver_probability = driver_probability
        self.driver_fitness_mean = driver_fitness_mean
        self.driver_fitness_std = driver_fitness_std
        self.carrying_capacity = carrying_capacity
        self.death_rate = death_rate

        self.rng = np.random.default_rng(seed)
        self.clones: dict[str, EvolutionaryClone] = {}
        self._next_clone_idx: int = 0
        self._generation: int = 0
        self._history: list[EvolutionSnapshot] = []
        self._selective_pressures: dict[str, float] = {}

    # -- initialisation -----------------------------------------------------

    def initialize_clones(
        self,
        vafs: dict[str, float],
        mutations: dict[str, list[str]],
        drug_sensitivity: Optional[dict[str, dict[str, float]]] = None,
    ) -> None:
        """Initialise clonal architecture from VAF data.

        Parameters
        ----------
        vafs : {clone_id: variant_allele_frequency}
        mutations : {clone_id: [mutation_names]}
        drug_sensitivity : {clone_id: {drug: sensitivity_0_to_1}}
        """
        self.clones.clear()
        self._generation = 0
        self._history.clear()

        total_cells = self.carrying_capacity // 2  # start at half capacity
        for cid, vaf in vafs.items():
            pop = max(1, int(vaf * total_cells * 2))  # diploid correction
            muts = mutations.get(cid, [])
            n_drivers = sum(1 for m in muts if not m.startswith("passenger_"))
            fitness = 1.0 + n_drivers * self.driver_fitness_mean
            sens = (drug_sensitivity or {}).get(cid, {})

            self.clones[cid] = EvolutionaryClone(
                clone_id=cid,
                mutations=list(muts),
                drivers=[m for m in muts if not m.startswith("passenger_")],
                passengers=sum(1 for m in muts if m.startswith("passenger_")),
                fitness=fitness,
                population=pop,
                drug_sensitivity=sens,
                birth_generation=0,
            )
        self._next_clone_idx = len(self.clones)
        self._record_snapshot()
        logger.info("Initialised %d clones, total pop=%d", len(self.clones), self._total_population())

    def _total_population(self) -> int:
        return sum(c.population for c in self.clones.values() if not c.is_extinct)

    def _new_clone_id(self) -> str:
        self._next_clone_idx += 1
        return f"clone_{self._next_clone_idx}"

    # -- snapshot -----------------------------------------------------------

    def _record_snapshot(self) -> None:
        alive = [c for c in self.clones.values() if not c.is_extinct]
        total = sum(c.population for c in alive)
        if total == 0:
            return
        freqs = [c.population / total for c in alive]
        shannon = -sum(f * np.log(f + 1e-30) for f in freqs)
        dominant = max(alive, key=lambda c: c.population)

        clone_data = [
            {
                "clone_id": c.clone_id,
                "population": c.population,
                "frequency": c.population / total,
                "fitness": c.fitness,
                "mutations": c.mutations,
                "n_drivers": len(c.drivers),
                "n_passengers": c.passengers,
            }
            for c in alive
        ]

        self._history.append(EvolutionSnapshot(
            generation=self._generation,
            total_population=total,
            num_clones=len(alive),
            clone_data=clone_data,
            shannon_diversity=float(shannon),
            dominant_clone_id=dominant.clone_id,
            dominant_frequency=dominant.population / total,
        ))

    # -- mutation process ---------------------------------------------------

    def _acquire_mutations(self, clone: EvolutionaryClone) -> Optional[EvolutionaryClone]:
        """Poisson process for new mutations within a clone."""
        expected_muts = self.mutation_rate * clone.population
        n_new = self.rng.poisson(expected_muts)
        if n_new == 0:
            return None

        new_id = self._new_clone_id()
        new_muts = list(clone.mutations)
        new_drivers = list(clone.drivers)
        new_passengers = clone.passengers
        fitness = clone.fitness
        sens = dict(clone.drug_sensitivity)

        for _ in range(n_new):
            if self.rng.random() < self.driver_probability:
                gain = max(0, self.rng.normal(self.driver_fitness_mean, self.driver_fitness_std))
                driver_name = f"driver_{self._generation}_{self.rng.integers(10000)}"
                new_muts.append(driver_name)
                new_drivers.append(driver_name)
                fitness += gain
            else:
                new_passengers += 1
                new_muts.append(f"passenger_{self._generation}_{self.rng.integers(10000)}")

        # fraction of parent that spawns new clone
        spawn_frac = min(0.01, n_new / clone.population)
        spawned_pop = max(1, int(clone.population * spawn_frac))
        clone.population -= spawned_pop

        child = EvolutionaryClone(
            clone_id=new_id,
            mutations=new_muts,
            drivers=new_drivers,
            passengers=new_passengers,
            fitness=fitness,
            population=spawned_pop,
            drug_sensitivity=sens,
            birth_generation=self._generation,
            parent_id=clone.clone_id,
        )
        return child

    # -- selection & drift --------------------------------------------------

    def _selection_step(self) -> None:
        """Wright-Fisher-like selection step."""
        alive = [c for c in self.clones.values() if not c.is_extinct]
        if not alive:
            return

        total = sum(c.population for c in alive)
        # density-dependent death
        density_factor = total / self.carrying_capacity

        for clone in alive:
            # fitness advantage under selection
            selective_death = 0.0
            for drug, pressure in self._selective_pressures.items():
                sensitivity = clone.drug_sensitivity.get(drug, 1.0)
                selective_death += pressure * sensitivity

            effective_birth = clone.fitness * (1.0 - density_factor)
            effective_death = self.death_rate + selective_death

            net_growth = effective_birth - effective_death
            # stochastic element
            noise = self.rng.normal(0, max(1, int(np.sqrt(clone.population))))
            new_pop = int(clone.population * (1.0 + net_growth) + noise)
            clone.population = max(0, new_pop)
            if clone.population == 0:
                clone.is_extinct = True

    # -- public API ---------------------------------------------------------

    def apply_selective_pressure(self, drug_sensitivity_map: dict[str, float]) -> None:
        """Apply drug-mediated selective pressure.

        Parameters
        ----------
        drug_sensitivity_map : {drug_name: selection_coefficient}
            Higher values = stronger selection against sensitive clones.
        """
        self._selective_pressures.update(drug_sensitivity_map)

    def simulate_evolution(self, generations: int = 100) -> list[EvolutionSnapshot]:
        """Run the evolutionary simulation for *generations* steps."""
        if not self.clones:
            raise RareOncoGraphError("No clones initialised. Call initialize_clones() first.")

        for _ in range(generations):
            self._generation += 1

            # mutation phase
            new_clones: list[EvolutionaryClone] = []
            for clone in list(self.clones.values()):
                if clone.is_extinct:
                    continue
                child = self._acquire_mutations(clone)
                if child is not None:
                    new_clones.append(child)
            for nc in new_clones:
                self.clones[nc.clone_id] = nc

            # selection phase
            self._selection_step()

            self._record_snapshot()

            if self._total_population() == 0:
                logger.warning("Population extinct at generation %d", self._generation)
                break

        return list(self._history)

    def predict_resistance_timeline(
        self,
        drug: str,
        resistance_sensitivity_threshold: float = 0.2,
    ) -> dict[str, Any]:
        """Predict when resistance clones dominate."""
        resistant_clones = [
            c for c in self.clones.values()
            if not c.is_extinct and c.drug_sensitivity.get(drug, 1.0) < resistance_sensitivity_threshold
        ]
        total = self._total_population()
        if total == 0:
            return {"resistant": False, "message": "Population extinct"}

        resistant_pop = sum(c.population for c in resistant_clones)
        resistant_frac = resistant_pop / total

        # scan history for when resistance crossed thresholds
        milestones: dict[str, Optional[int]] = {"10%": None, "50%": None, "90%": None}
        for snap in self._history:
            res_f = 0.0
            for cd in snap.clone_data:
                cid = cd["clone_id"]
                clone = self.clones.get(cid)
                if clone and clone.drug_sensitivity.get(drug, 1.0) < resistance_sensitivity_threshold:
                    res_f += cd["frequency"]
            for threshold_label, threshold_val in [("10%", 0.1), ("50%", 0.5), ("90%", 0.9)]:
                if milestones[threshold_label] is None and res_f >= threshold_val:
                    milestones[threshold_label] = snap.generation

        return {
            "resistant": resistant_frac > 0.5,
            "current_resistant_fraction": float(resistant_frac),
            "resistant_clones": len(resistant_clones),
            "milestones": milestones,
            "generation": self._generation,
        }

    def identify_escape_routes(
        self,
        drug_targets: list[str],
    ) -> list[dict[str, Any]]:
        """Identify potential resistance mechanisms for given drug targets."""
        routes: list[dict[str, Any]] = []

        # check known resistance mutations
        for target in drug_targets:
            known = _RESISTANCE_MUTATIONS.get(target.lower(), [])
            for km in known:
                # check if any clone has this mutation
                has_preexisting = any(
                    km["mutation"] in c.mutations
                    for c in self.clones.values() if not c.is_extinct
                )
                routes.append({
                    "mechanism": "known_resistance",
                    "drug_target": target,
                    "gene": km["gene"],
                    "mutation": km["mutation"],
                    "fitness_gain": km["fitness_gain"],
                    "sensitivity_reduction": km["sensitivity_reduction"],
                    "preexisting": has_preexisting,
                    "probability_de_novo": float(1 - np.exp(-self.mutation_rate * self._total_population() * 0.001)),
                })

        # check for pathway bypass via existing driver mutations
        alive = [c for c in self.clones.values() if not c.is_extinct]
        all_drivers = set()
        for c in alive:
            all_drivers.update(c.drivers)

        if len(all_drivers) > 1:
            routes.append({
                "mechanism": "pathway_bypass",
                "drug_target": drug_targets,
                "existing_drivers": sorted(all_drivers),
                "description": "Multiple driver pathways active — treatment may select for bypass clones",
                "preexisting": True,
                "probability_de_novo": 0.0,
            })

        # amplification-based resistance
        routes.append({
            "mechanism": "target_amplification",
            "drug_target": drug_targets,
            "description": "Gene amplification overcoming drug inhibition",
            "preexisting": False,
            "probability_de_novo": float(1 - np.exp(-self.mutation_rate * self._total_population() * 0.01)),
        })

        return routes

    def get_diversity_metrics(self) -> dict[str, float]:
        alive = [c for c in self.clones.values() if not c.is_extinct]
        total = sum(c.population for c in alive)
        if total == 0:
            return {"shannon": 0.0, "simpson": 0.0, "richness": 0, "evenness": 0.0}
        freqs = np.array([c.population / total for c in alive])
        shannon = float(-np.sum(freqs * np.log(freqs + 1e-30)))
        simpson = float(1.0 - np.sum(freqs ** 2))
        evenness = shannon / np.log(len(alive)) if len(alive) > 1 else 1.0
        return {
            "shannon": shannon,
            "simpson": simpson,
            "richness": len(alive),
            "evenness": float(evenness),
        }
