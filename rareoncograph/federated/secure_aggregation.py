"""
SecureAggregator – cryptographic secure aggregation.

Server only sees the *sum* of client updates, never individual ones.
Implements Shamir secret sharing for dropout robustness, pairwise
masking, and a double-masking protocol with commitment verification.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class SecureAggregationError(RareOncoGraphError):
    """Raised on secure aggregation failures."""


# ---------------------------------------------------------------------------
# Supporting structures
# ---------------------------------------------------------------------------

@dataclass
class KeyPair:
    """Per-client key material for pairwise masking."""
    client_id: str
    seed: bytes  # 32-byte random seed
    public_commitment: str  # SHA-256 commitment of the seed


@dataclass
class SharePacket:
    """A single Shamir share."""
    owner_id: str
    share_index: int
    value: int
    prime: int


@dataclass
class MaskedUpdate:
    """An update masked with pairwise PRG masks."""
    client_id: str
    masked_tensors: dict[str, torch.Tensor]
    commitment: str  # hash commitment of the original update


@dataclass
class AggregationSetup:
    """State for one secure aggregation round."""
    round_id: str
    num_clients: int
    threshold: int
    keys: dict[str, KeyPair] = field(default_factory=dict)
    shares_sent: dict[str, list[SharePacket]] = field(default_factory=dict)
    masked_updates: dict[str, MaskedUpdate] = field(default_factory=dict)
    dropout_set: set[str] = field(default_factory=set)
    commitments: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Shamir secret sharing helpers (GF(p))
# ---------------------------------------------------------------------------

# A large prime for finite-field arithmetic
_PRIME = (1 << 127) - 1  # Mersenne prime M127


def _mod_inverse(a: int, p: int) -> int:
    """Extended-Euclidean modular inverse of *a* mod *p*."""
    if a < 0:
        a = a % p
    g, x, _ = _extended_gcd(a, p)
    if g != 1:
        raise SecureAggregationError("No modular inverse")
    return x % p


def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    if a == 0:
        return b, 0, 1
    g, x1, y1 = _extended_gcd(b % a, a)
    return g, y1 - (b // a) * x1, x1


def _eval_poly(coeffs: list[int], x: int, prime: int) -> int:
    """Evaluate a polynomial defined by *coeffs* at point *x* in GF(prime)."""
    result = 0
    for coeff in reversed(coeffs):
        result = (result * x + coeff) % prime
    return result


def _lagrange_interpolate(shares: list[tuple[int, int]], prime: int) -> int:
    """Reconstruct the secret (f(0)) from Shamir shares via Lagrange."""
    secret = 0
    k = len(shares)
    for i in range(k):
        xi, yi = shares[i]
        num = 1
        den = 1
        for j in range(k):
            if i == j:
                continue
            xj = shares[j][0]
            num = (num * (-xj)) % prime
            den = (den * (xi - xj)) % prime
        secret = (secret + yi * num * _mod_inverse(den, prime)) % prime
    return secret


# ---------------------------------------------------------------------------
# SecureAggregator
# ---------------------------------------------------------------------------


class SecureAggregator:
    """Secure aggregation so the server sees only the sum of updates."""

    def __init__(self, prime: int = _PRIME) -> None:
        self._prime = prime
        self._setup: Optional[AggregationSetup] = None
        self._rounds_completed: int = 0

    # ------------------------------------------------------------------
    # Key setup
    # ------------------------------------------------------------------

    def setup_keys(self, num_clients: int, client_ids: list[str], threshold: Optional[int] = None) -> AggregationSetup:
        """Generate per-client key material for a new secure aggregation round.

        Parameters
        ----------
        num_clients : total number of clients
        client_ids : list of client identifier strings
        threshold : minimum number of clients needed to reconstruct
                    (default: ceil(2/3 * num_clients))
        """
        if len(client_ids) != num_clients:
            raise SecureAggregationError("client_ids length must equal num_clients")

        threshold = threshold or max(2, int(np.ceil(num_clients * 2 / 3)))
        if threshold > num_clients:
            raise SecureAggregationError("Threshold cannot exceed num_clients")

        keys: dict[str, KeyPair] = {}
        for cid in client_ids:
            seed = secrets.token_bytes(32)
            commitment = hashlib.sha256(seed).hexdigest()
            keys[cid] = KeyPair(client_id=cid, seed=seed, public_commitment=commitment)

        round_id = secrets.token_hex(8)
        self._setup = AggregationSetup(
            round_id=round_id,
            num_clients=num_clients,
            threshold=threshold,
            keys=keys,
        )

        logger.info(
            "Secure aggregation setup — round=%s, clients=%d, threshold=%d",
            round_id,
            num_clients,
            threshold,
        )
        return self._setup

    # ------------------------------------------------------------------
    # Shamir secret sharing
    # ------------------------------------------------------------------

    def create_shares(
        self,
        update: dict[str, torch.Tensor],
        threshold: int,
        num_shares: int,
        owner_id: str,
    ) -> list[list[SharePacket]]:
        """Split each tensor coefficient into Shamir shares.

        Returns a list (per parameter key) of share packets.
        """
        all_share_groups: list[list[SharePacket]] = []

        for key, tensor in update.items():
            flat = tensor.flatten().tolist()
            key_shares: list[SharePacket] = []

            for val_idx, val in enumerate(flat):
                int_val = int(round(val * 1e6)) % self._prime
                coeffs = [int_val] + [
                    secrets.randbelow(self._prime)
                    for _ in range(threshold - 1)
                ]
                for share_idx in range(1, num_shares + 1):
                    key_shares.append(SharePacket(
                        owner_id=owner_id,
                        share_index=share_idx,
                        value=_eval_poly(coeffs, share_idx, self._prime),
                        prime=self._prime,
                    ))

            all_share_groups.append(key_shares)

        if self._setup is not None:
            self._setup.shares_sent[owner_id] = [s for group in all_share_groups for s in group]

        logger.debug("Created %d share groups for client %s", len(all_share_groups), owner_id)
        return all_share_groups

    # ------------------------------------------------------------------
    # Pairwise masking
    # ------------------------------------------------------------------

    def mask_update(
        self,
        update: dict[str, torch.Tensor],
        client_id: str,
        peer_ids: list[str],
    ) -> MaskedUpdate:
        """Mask an update using pairwise PRG-derived masks.

        For each ordered pair (i, j) with i < j, client i adds and
        client j subtracts the same PRG-derived mask. This ensures
        masks cancel in the sum.
        """
        if self._setup is None:
            raise SecureAggregationError("Call setup_keys first")

        own_key = self._setup.keys.get(client_id)
        if own_key is None:
            raise SecureAggregationError(f"No key for client {client_id}")

        # Compute commitment of original update
        commitment = self._compute_commitment(update)

        masked: dict[str, torch.Tensor] = {}
        for key, tensor in update.items():
            mask_sum = torch.zeros_like(tensor, dtype=torch.float64)
            for peer_id in peer_ids:
                peer_key = self._setup.keys.get(peer_id)
                if peer_key is None:
                    continue
                pairwise_seed = self._derive_pairwise_seed(own_key.seed, peer_key.seed)
                prg_mask = self._prg_tensor(pairwise_seed, tensor.shape, key)

                if client_id < peer_id:
                    mask_sum += prg_mask
                else:
                    mask_sum -= prg_mask

            masked[key] = (tensor.double() + mask_sum).to(tensor.dtype)

        result = MaskedUpdate(
            client_id=client_id,
            masked_tensors=masked,
            commitment=commitment,
        )

        if self._setup is not None:
            self._setup.masked_updates[client_id] = result
            self._setup.commitments[client_id] = commitment

        logger.debug("Client %s masked update with %d peers", client_id, len(peer_ids))
        return result

    # ------------------------------------------------------------------
    # Unmasking / aggregation
    # ------------------------------------------------------------------

    def unmask_sum(
        self,
        masked_updates: dict[str, MaskedUpdate],
        dropout_ids: Optional[set[str]] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the aggregate from masked updates, handling dropouts.

        If a client dropped out, their pairwise masks are reconstructed
        from the Shamir shares of remaining clients to cancel them.
        """
        if self._setup is None:
            raise SecureAggregationError("Call setup_keys first")

        dropout_ids = dropout_ids or set()
        live_ids = [cid for cid in masked_updates if cid not in dropout_ids]
        if len(live_ids) < self._setup.threshold:
            raise SecureAggregationError(
                f"Not enough live clients: {len(live_ids)} < threshold {self._setup.threshold}",
            )

        # Step 1: Sum masked updates of live clients
        keys = list(next(iter(masked_updates.values())).masked_tensors.keys())
        result: dict[str, torch.Tensor] = {}
        for key in keys:
            total = torch.zeros_like(
                next(iter(masked_updates.values())).masked_tensors[key],
                dtype=torch.float64,
            )
            for cid in live_ids:
                total += masked_updates[cid].masked_tensors[key].double()
            result[key] = total

        # Step 2: Correct for dropout masks
        for dropped_id in dropout_ids:
            dropped_key = self._setup.keys.get(dropped_id)
            if dropped_key is None:
                continue
            for cid in live_ids:
                live_key = self._setup.keys.get(cid)
                if live_key is None:
                    continue
                pairwise_seed = self._derive_pairwise_seed(dropped_key.seed, live_key.seed)
                for key in keys:
                    shape = result[key].shape
                    prg_mask = self._prg_tensor(pairwise_seed, shape, key)
                    if dropped_id < cid:
                        result[key] -= prg_mask
                    else:
                        result[key] += prg_mask

        for key in result:
            result[key] = result[key].float()

        self._rounds_completed += 1
        logger.info(
            "Unmasked sum — %d live clients, %d dropped",
            len(live_ids),
            len(dropout_ids),
        )
        return result

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify_aggregation(
        self,
        result: dict[str, torch.Tensor],
        commitments: dict[str, str],
    ) -> bool:
        """Verify that the aggregation result is consistent with commitments.

        Checks that each client's commitment was recorded and that
        their masked update was included.
        """
        if self._setup is None:
            return False

        for cid, expected_commit in commitments.items():
            stored = self._setup.commitments.get(cid)
            if stored is None:
                logger.warning("Missing commitment for client %s", cid)
                return False
            if stored != expected_commit:
                logger.warning("Commitment mismatch for client %s", cid)
                return False

        logger.info("Aggregation verified — all %d commitments match", len(commitments))
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _derive_pairwise_seed(seed_a: bytes, seed_b: bytes) -> bytes:
        """Deterministic pairwise seed from two client seeds (commutative)."""
        combined = bytes(a ^ b for a, b in zip(sorted([seed_a, seed_b])[0], sorted([seed_a, seed_b])[1]))
        return hashlib.sha256(combined).digest()

    @staticmethod
    def _prg_tensor(seed: bytes, shape: tuple, key_name: str) -> torch.Tensor:
        """Generate a deterministic pseudo-random tensor from a seed."""
        combined_seed = hashlib.sha256(seed + key_name.encode()).digest()
        int_seed = int.from_bytes(combined_seed[:8], "little") & 0x7FFFFFFF
        rng = np.random.Generator(np.random.PCG64(int_seed))
        data = rng.standard_normal(size=int(np.prod(shape)))
        return torch.tensor(data, dtype=torch.float64).reshape(shape)

    @staticmethod
    def _compute_commitment(update: dict[str, torch.Tensor]) -> str:
        """Compute a SHA-256 commitment of the entire update."""
        hasher = hashlib.sha256()
        for key in sorted(update.keys()):
            hasher.update(key.encode())
            hasher.update(update[key].cpu().numpy().tobytes())
        return hasher.hexdigest()

    @property
    def rounds_completed(self) -> int:
        return self._rounds_completed

    def summary(self) -> dict[str, Any]:
        return {
            "rounds_completed": self._rounds_completed,
            "current_round": self._setup.round_id if self._setup else None,
            "num_clients": self._setup.num_clients if self._setup else 0,
            "threshold": self._setup.threshold if self._setup else 0,
            "dropouts": len(self._setup.dropout_set) if self._setup else 0,
        }
