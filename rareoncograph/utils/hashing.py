"""
Hashing utilities for RareOncoGraph.

Provides:
- content_hash      — deterministic SHA-256 of structured data
- feature_hash      — hash a feature vector to a fixed-size integer space
- lsh_signature     — locality-sensitive hash (random-hyperplane)
- cache_key         — build a stable cache key from mixed inputs
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# content_hash
# ---------------------------------------------------------------------------


def content_hash(obj: Any, *, algorithm: str = "sha256") -> str:
    """Return a deterministic hex-digest for *obj*.

    The object is serialised to sorted JSON.  Non-JSON-native types
    (sets, tuples, bytes, numpy arrays) are converted first.

    Parameters
    ----------
    obj:
        Any JSON-serialisable (or convertible) Python object.
    algorithm:
        Hashlib algorithm name.  Default ``sha256``.
    """
    normalised = _normalise(obj)
    payload = json.dumps(normalised, sort_keys=True, separators=(",", ":")).encode("utf-8")
    h = hashlib.new(algorithm, payload)
    return h.hexdigest()


def _normalise(obj: Any) -> Any:
    """Recursively convert sets, tuples, bytes, numpy types to JSON-safe."""
    if isinstance(obj, dict):
        return {str(k): _normalise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_normalise(v) for v in obj)
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


# ---------------------------------------------------------------------------
# feature_hash
# ---------------------------------------------------------------------------


def feature_hash(
    features: dict[str, float | int | str],
    *,
    n_buckets: int = 2**16,
) -> np.ndarray:
    """Hash-trick encoding of a sparse feature dictionary.

    Each feature name is hashed to a bucket index, and its value is
    accumulated there (strings count as 1.0).  Returns a dense vector
    of length *n_buckets*.
    """
    vec = np.zeros(n_buckets, dtype=np.float64)
    for name, val in features.items():
        idx = int(hashlib.md5(name.encode("utf-8")).hexdigest(), 16) % n_buckets
        sign = 1 if (idx % 2 == 0) else -1
        if isinstance(val, str):
            sub_idx = int(hashlib.md5(f"{name}={val}".encode("utf-8")).hexdigest(), 16) % n_buckets
            vec[sub_idx] += sign * 1.0
        else:
            vec[idx] += sign * float(val)
    return vec


# ---------------------------------------------------------------------------
# lsh_signature
# ---------------------------------------------------------------------------


class LSHHasher:
    """Random-hyperplane locality-sensitive hasher for cosine similarity."""

    def __init__(self, dim: int, n_hashes: int = 128, seed: int = 42) -> None:
        rng = np.random.RandomState(seed)
        self._planes = rng.randn(n_hashes, dim).astype(np.float32)

    def signature(self, vec: np.ndarray) -> bytes:
        """Return a compact binary signature for *vec*."""
        projections = self._planes @ vec.astype(np.float32)
        bits = (projections > 0).astype(np.uint8)
        return np.packbits(bits).tobytes()

    def hamming(self, sig_a: bytes, sig_b: bytes) -> int:
        """Hamming distance between two signatures."""
        a = np.frombuffer(sig_a, dtype=np.uint8)
        b = np.frombuffer(sig_b, dtype=np.uint8)
        xor = np.bitwise_xor(a, b)
        return int(sum(bin(byte).count("1") for byte in xor))


def lsh_signature(
    vec: np.ndarray,
    *,
    n_hashes: int = 128,
    seed: int = 42,
) -> bytes:
    """One-shot convenience: compute an LSH signature for *vec*."""
    hasher = LSHHasher(dim=len(vec), n_hashes=n_hashes, seed=seed)
    return hasher.signature(vec)


# ---------------------------------------------------------------------------
# cache_key
# ---------------------------------------------------------------------------


def cache_key(*parts: Any, prefix: str = "", algorithm: str = "sha256") -> str:
    """Build a stable cache key string from heterogeneous inputs.

    Each part is normalised and hashed.  The returned key has the format
    ``<prefix>:<hex_digest>``.

    Parameters
    ----------
    parts:
        Positional arguments of any JSON-serialisable type.
    prefix:
        Optional namespace prefix prepended to the key.
    algorithm:
        Hashlib algorithm for the digest.
    """
    normalised = [_normalise(p) for p in parts]
    payload = json.dumps(normalised, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.new(algorithm, payload).hexdigest()
    return f"{prefix}:{digest}" if prefix else digest


# ---------------------------------------------------------------------------
# Stable integer hash (for partitioning / sharding)
# ---------------------------------------------------------------------------


def stable_int_hash(value: str, *, mod: int = 1024) -> int:
    """Deterministic integer hash suitable for sharding / partitioning."""
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    (num,) = struct.unpack(">Q", digest[:8])
    return num % mod


# ---------------------------------------------------------------------------
# Fingerprint for deduplication
# ---------------------------------------------------------------------------


def fingerprint(text: str, *, n_shingles: int = 3, n_hashes: int = 64, seed: int = 0) -> frozenset[int]:
    """MinHash fingerprint of *text* for near-duplicate detection.

    Splits *text* into character n-grams (shingles), then computes
    *n_hashes* min-hash values.
    """
    shingles = {text[i : i + n_shingles] for i in range(len(text) - n_shingles + 1)}
    if not shingles:
        return frozenset()

    rng = np.random.RandomState(seed)
    a = rng.randint(1, 2**31 - 1, size=n_hashes)
    b = rng.randint(0, 2**31 - 1, size=n_hashes)
    p = 2**31 - 1

    sig: list[int] = []
    for i in range(n_hashes):
        min_val = min((a[i] * hash(s) + b[i]) % p for s in shingles)
        sig.append(int(min_val))
    return frozenset(sig)


def jaccard_from_fingerprints(fp_a: frozenset[int], fp_b: frozenset[int]) -> float:
    """Estimate Jaccard similarity from two MinHash fingerprints."""
    if not fp_a or not fp_b:
        return 0.0
    return len(fp_a & fp_b) / max(len(fp_a | fp_b), 1)
