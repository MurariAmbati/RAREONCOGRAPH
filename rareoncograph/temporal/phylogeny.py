"""
Clonal phylogeny reconstruction from VAF data.

Implements mutation clustering, perfect-phylogeny tree fitting,
maximum-parsimony scoring, and branching vs. linear evolution
classification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class MutationCluster:
    """A cluster of co-occurring mutations inferred from VAF similarity."""
    cluster_id: int
    variant_ids: list[str] = field(default_factory=list)
    mean_vafs: list[float] = field(default_factory=list)   # per sample
    cellular_prevalence: float = 0.0


@dataclass
class CloneNode:
    """A node in a clonal phylogeny tree."""
    node_id: str
    parent_id: Optional[str] = None
    cluster: Optional[MutationCluster] = None
    children: list[str] = field(default_factory=list)
    cellular_fraction: float = 0.0


@dataclass
class PhylogenyTree:
    """Complete clonal phylogeny."""
    root_id: str = "root"
    nodes: dict[str, CloneNode] = field(default_factory=dict)
    newick: str = ""
    parsimony_score: float = 0.0
    is_branching: bool = False


# ---------------------------------------------------------------------------
# ClonalPhylogeny
# ---------------------------------------------------------------------------

class ClonalPhylogeny:
    """Reconstruct tumor clone phylogenetic trees from VAF data.

    Parameters
    ----------
    min_vaf : float
        Minimum VAF to include a variant.
    n_clusters : int | None
        Fixed number of clusters.  If *None*, determined by distance cutoff.
    distance_cutoff : float
        Clustering distance threshold when *n_clusters* is None.
    """

    def __init__(
        self,
        min_vaf: float = 0.02,
        n_clusters: Optional[int] = None,
        distance_cutoff: float = 0.10,
    ) -> None:
        self.min_vaf = min_vaf
        self.n_clusters = n_clusters
        self.distance_cutoff = distance_cutoff

    # -- mutation clustering -----------------------------------------------

    def cluster_mutations(
        self,
        vafs: dict[str, list[float]],
    ) -> list[MutationCluster]:
        """Cluster mutations by VAF similarity across samples.

        Parameters
        ----------
        vafs : dict
            ``{variant_id: [vaf_sample_1, vaf_sample_2, ...]}``
        """
        variant_ids = sorted(vafs.keys())
        if not variant_ids:
            return []

        mat = np.array([vafs[v] for v in variant_ids])

        # filter low-VAF variants
        max_vafs = mat.max(axis=1)
        keep = max_vafs >= self.min_vaf
        mat = mat[keep]
        variant_ids = [v for v, k in zip(variant_ids, keep) if k]

        if len(variant_ids) <= 1:
            cluster = MutationCluster(
                cluster_id=0,
                variant_ids=variant_ids,
                mean_vafs=mat[0].tolist() if len(mat) else [],
                cellular_prevalence=float(mat.max()) * 2 if len(mat) else 0.0,
            )
            return [cluster]

        dists = pdist(mat, metric="euclidean")
        Z = linkage(dists, method="ward")

        if self.n_clusters is not None:
            labels = fcluster(Z, t=self.n_clusters, criterion="maxclust")
        else:
            labels = fcluster(Z, t=self.distance_cutoff, criterion="distance")

        clusters: list[MutationCluster] = []
        for cid in sorted(set(labels)):
            mask = labels == cid
            members = [variant_ids[i] for i in range(len(variant_ids)) if mask[i]]
            mean_vafs = mat[mask].mean(axis=0).tolist()
            cp = float(np.mean(mean_vafs)) * 2   # rough cellular prevalence
            clusters.append(MutationCluster(
                cluster_id=int(cid),
                variant_ids=members,
                mean_vafs=mean_vafs,
                cellular_prevalence=min(cp, 1.0),
            ))

        # sort by descending cellular prevalence (founder clone first)
        clusters.sort(key=lambda c: c.cellular_prevalence, reverse=True)
        logger.info("Clustered %d variants into %d clones", len(variant_ids), len(clusters))
        return clusters

    # -- build clone tree --------------------------------------------------

    def build_clone_tree(
        self,
        mutation_clusters: Sequence[MutationCluster],
    ) -> PhylogenyTree:
        """Build a clone tree from mutation clusters using the pigeonhole /
        nesting principle: a cluster with higher cellular prevalence is
        ancestral to one with lower prevalence if the latter's presence
        implies the former's.
        """
        tree = PhylogenyTree()
        root = CloneNode(node_id="root", cellular_fraction=1.0)
        tree.nodes["root"] = root

        sorted_clusters = sorted(mutation_clusters, key=lambda c: c.cellular_prevalence, reverse=True)

        for cluster in sorted_clusters:
            node_id = f"clone_{cluster.cluster_id}"
            node = CloneNode(
                node_id=node_id,
                cluster=cluster,
                cellular_fraction=cluster.cellular_prevalence,
            )

            # find parent: the lowest-prevalence existing node whose
            # prevalence still exceeds this cluster's
            best_parent = "root"
            best_prev = 1.0
            for nid, existing in tree.nodes.items():
                if existing.cellular_fraction >= cluster.cellular_prevalence:
                    if existing.cellular_fraction < best_prev or nid == "root":
                        # prefer the most recent ancestor
                        if existing.cellular_fraction <= best_prev:
                            best_prev = existing.cellular_fraction
                            best_parent = nid

            node.parent_id = best_parent
            tree.nodes[best_parent].children.append(node_id)
            tree.nodes[node_id] = node

        tree.newick = self._tree_to_newick(tree, "root")
        tree.parsimony_score = self._compute_parsimony(tree)
        tree.is_branching = self._is_branching(tree)
        logger.info(
            "Clone tree built: %d nodes  parsimony=%.2f  branching=%s",
            len(tree.nodes), tree.parsimony_score, tree.is_branching,
        )
        return tree

    # -- fit phylogeny (mutation matrix) -----------------------------------

    def fit_phylogeny(
        self,
        mutation_matrix: np.ndarray,
        variant_ids: Optional[list[str]] = None,
    ) -> PhylogenyTree:
        """End-to-end phylogeny from a binary mutation matrix.

        Parameters
        ----------
        mutation_matrix : np.ndarray
            Shape ``(n_variants, n_samples)`` with values 0/1 or VAFs.
        variant_ids : list[str], optional
            Labels for the variants.
        """
        n_variants = mutation_matrix.shape[0]
        if variant_ids is None:
            variant_ids = [f"var_{i}" for i in range(n_variants)]

        vafs = {vid: mutation_matrix[i].tolist() for i, vid in enumerate(variant_ids)}
        clusters = self.cluster_mutations(vafs)
        return self.build_clone_tree(clusters)

    # -- scoring -----------------------------------------------------------

    def branching_evolution_score(self, tree: PhylogenyTree) -> float:
        """Score from 0 (linear) to 1 (maximally branching).

        Computed as the fraction of internal nodes with >1 child.
        """
        internal_nodes = [
            n for n in tree.nodes.values()
            if len(n.children) > 0
        ]
        if not internal_nodes:
            return 0.0
        branching = sum(1 for n in internal_nodes if len(n.children) > 1)
        return branching / len(internal_nodes)

    def linear_vs_branching(self, tree: PhylogenyTree) -> dict[str, Any]:
        """Classify evolution pattern and return supporting evidence."""
        score = self.branching_evolution_score(tree)
        pattern = "branching" if score > 0.3 else "linear"
        max_depth = self._max_depth(tree, tree.root_id)
        n_leaves = sum(1 for n in tree.nodes.values() if not n.children)

        return {
            "pattern": pattern,
            "branching_score": score,
            "max_depth": max_depth,
            "n_leaves": n_leaves,
            "n_clones": len(tree.nodes) - 1,  # exclude root
            "is_branching": tree.is_branching,
        }

    # -- internal helpers --------------------------------------------------

    def _tree_to_newick(self, tree: PhylogenyTree, node_id: str) -> str:
        node = tree.nodes[node_id]
        if not node.children:
            return f"{node_id}:{node.cellular_fraction:.4f}"
        child_strs = [self._tree_to_newick(tree, c) for c in node.children]
        inner = ",".join(child_strs)
        return f"({inner}){node_id}:{node.cellular_fraction:.4f}"

    def _compute_parsimony(self, tree: PhylogenyTree) -> float:
        """Sum of branch lengths as a parsimony proxy."""
        total = 0.0
        for node in tree.nodes.values():
            if node.parent_id and node.parent_id in tree.nodes:
                parent = tree.nodes[node.parent_id]
                total += abs(parent.cellular_fraction - node.cellular_fraction)
        return total

    def _is_branching(self, tree: PhylogenyTree) -> bool:
        for node in tree.nodes.values():
            if len(node.children) > 1:
                return True
        return False

    def _max_depth(self, tree: PhylogenyTree, node_id: str) -> int:
        node = tree.nodes.get(node_id)
        if node is None or not node.children:
            return 0
        return 1 + max(self._max_depth(tree, c) for c in node.children)
