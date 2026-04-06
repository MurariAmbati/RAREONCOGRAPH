"""
CommunicationManager – efficient federated communication.

Provides model compression (top-k sparsification, stochastic
quantisation, count-sketch), asynchronous update buffering, and
bandwidth-adaptive compression for institutions with intermittent
or limited connectivity.
"""

from __future__ import annotations

import hashlib
import logging
import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class CommunicationError(RareOncoGraphError):
    """Raised on communication failures."""


# ---------------------------------------------------------------------------
# Message types
# ---------------------------------------------------------------------------

@dataclass
class CompressedTensor:
    """Result of compressing a single tensor."""
    method: str  # "topk", "quantize", "sketch", "full"
    shape: tuple[int, ...]
    dtype: str
    indices: Optional[torch.Tensor] = None  # for top-k
    values: Optional[torch.Tensor] = None  # for top-k or quantised
    scale: float = 1.0  # for quantisation
    zero_point: float = 0.0  # for quantisation
    bits: int = 32
    data: Optional[bytes] = None  # raw compressed bytes
    original_numel: int = 0


@dataclass
class FederatedMessage:
    """A serialised federated update message."""
    sender_id: str
    round_number: int
    timestamp: float
    compressed_tensors: dict[str, CompressedTensor]
    metadata: dict[str, Any] = field(default_factory=dict)
    checksum: str = ""
    size_bytes: int = 0


@dataclass
class AsyncBuffer:
    """Buffer for asynchronous updates that arrive out of order."""
    buffer: dict[str, list[FederatedMessage]] = field(default_factory=dict)
    max_staleness: int = 3  # max round lag before discarding


# ---------------------------------------------------------------------------
# CommunicationManager
# ---------------------------------------------------------------------------


class CommunicationManager:
    """Manage efficient communication in a federated rare cancer network."""

    def __init__(
        self,
        default_compression: str = "topk",
        default_ratio: float = 0.1,
        default_bits: int = 8,
        bandwidth_limit_kbps: Optional[float] = None,
    ) -> None:
        self.default_compression = default_compression
        self.default_ratio = default_ratio
        self.default_bits = default_bits
        self.bandwidth_limit_kbps = bandwidth_limit_kbps

        self._async_buffer = AsyncBuffer()
        self._error_feedback: dict[str, dict[str, torch.Tensor]] = {}
        self._stats: dict[str, float] = {
            "total_bytes_sent": 0.0,
            "total_bytes_received": 0.0,
            "messages_sent": 0.0,
            "messages_received": 0.0,
            "compression_ratios": 0.0,
        }

        logger.info(
            "CommunicationManager — compression=%s, ratio=%.2f, bits=%d",
            default_compression,
            default_ratio,
            default_bits,
        )

    # ------------------------------------------------------------------
    # Compression
    # ------------------------------------------------------------------

    def compress_update(
        self,
        update: dict[str, torch.Tensor],
        ratio: Optional[float] = None,
        method: Optional[str] = None,
        client_id: Optional[str] = None,
    ) -> dict[str, CompressedTensor]:
        """Compress a full model update for transmission.

        Applies error-feedback: residuals from previous compressions
        are accumulated and added before the next compression round.
        """
        ratio = ratio or self.default_ratio
        method = method or self.default_compression

        compressed: dict[str, CompressedTensor] = {}
        total_original = 0
        total_compressed = 0

        for key, tensor in update.items():
            t = tensor.float()

            # Error feedback accumulation
            if client_id and client_id in self._error_feedback:
                prev_err = self._error_feedback[client_id].get(key)
                if prev_err is not None and prev_err.shape == t.shape:
                    t = t + prev_err

            original_bytes = t.numel() * 4  # float32

            if method == "topk":
                ct = self._top_k_compress(t, ratio)
            elif method == "quantize":
                ct = self._quantize_tensor(t, self.default_bits)
            elif method == "sketch":
                ct = self._sketch_compress(t, ratio)
            else:
                ct = CompressedTensor(
                    method="full",
                    shape=tuple(t.shape),
                    dtype=str(t.dtype),
                    values=t,
                    original_numel=t.numel(),
                )

            # Compute residual for error feedback
            if client_id:
                decompressed = self._decompress_single(ct)
                residual = t - decompressed
                if client_id not in self._error_feedback:
                    self._error_feedback[client_id] = {}
                self._error_feedback[client_id][key] = residual

            compressed_bytes = self._estimate_size(ct)
            total_original += original_bytes
            total_compressed += compressed_bytes
            compressed[key] = ct

        cr = total_original / max(total_compressed, 1)
        self._stats["compression_ratios"] = cr
        logger.debug("Compressed update — %s, ratio=%.2f, CR=%.1fx", method, ratio, cr)
        return compressed

    def decompress_update(
        self,
        compressed: dict[str, CompressedTensor],
    ) -> dict[str, torch.Tensor]:
        """Decompress a received compressed update back to full tensors."""
        result: dict[str, torch.Tensor] = {}
        for key, ct in compressed.items():
            result[key] = self._decompress_single(ct)
        return result

    # ------------------------------------------------------------------
    # Top-K sparsification
    # ------------------------------------------------------------------

    def top_k_sparsify(
        self,
        gradient: torch.Tensor,
        k: Optional[int] = None,
        ratio: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the top-*k* values and their indices from *gradient*."""
        flat = gradient.flatten()
        n = flat.numel()
        if k is None:
            ratio = ratio or self.default_ratio
            k = max(1, int(n * ratio))
        k = min(k, n)

        abs_flat = flat.abs()
        _, indices = torch.topk(abs_flat, k)
        values = flat[indices]
        return values, indices

    def _top_k_compress(self, tensor: torch.Tensor, ratio: float) -> CompressedTensor:
        values, indices = self.top_k_sparsify(tensor, ratio=ratio)
        return CompressedTensor(
            method="topk",
            shape=tuple(tensor.shape),
            dtype=str(tensor.dtype),
            indices=indices,
            values=values,
            original_numel=tensor.numel(),
        )

    # ------------------------------------------------------------------
    # Quantisation
    # ------------------------------------------------------------------

    def quantize(
        self,
        tensor: torch.Tensor,
        bits: int = 8,
    ) -> tuple[torch.Tensor, float, float]:
        """Stochastic quantisation of a tensor to *bits*-bit integers."""
        t = tensor.float()
        t_min = t.min().item()
        t_max = t.max().item()
        range_val = t_max - t_min
        if range_val < 1e-10:
            range_val = 1.0

        n_levels = (1 << bits) - 1
        scale = range_val / n_levels

        # Stochastic rounding
        normalised = (t - t_min) / range_val * n_levels
        floor_val = normalised.floor()
        prob = normalised - floor_val
        stochastic = floor_val + (torch.rand_like(prob) < prob).float()
        quantised = stochastic.clamp(0, n_levels).to(torch.uint8 if bits <= 8 else torch.int16)

        return quantised, scale, t_min

    def dequantize(
        self,
        quantised: torch.Tensor,
        scale: float,
        zero_point: float,
        target_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Dequantise back to floating point."""
        return quantised.to(target_dtype) * scale + zero_point

    def _quantize_tensor(self, tensor: torch.Tensor, bits: int) -> CompressedTensor:
        quantised, scale, zero_point = self.quantize(tensor, bits)
        return CompressedTensor(
            method="quantize",
            shape=tuple(tensor.shape),
            dtype=str(tensor.dtype),
            values=quantised,
            scale=scale,
            zero_point=zero_point,
            bits=bits,
            original_numel=tensor.numel(),
        )

    # ------------------------------------------------------------------
    # Count-sketch compression
    # ------------------------------------------------------------------

    def _sketch_compress(self, tensor: torch.Tensor, ratio: float) -> CompressedTensor:
        """Compress via a count-sketch (random hashing)."""
        flat = tensor.flatten().float()
        n = flat.numel()
        sketch_size = max(1, int(n * ratio))

        rng = np.random.default_rng()
        hash_indices = torch.from_numpy(rng.integers(0, sketch_size, size=n))
        signs = torch.from_numpy(rng.choice([-1.0, 1.0], size=n)).float()

        sketch = torch.zeros(sketch_size, dtype=torch.float32)
        sketch.scatter_add_(0, hash_indices.long(), flat * signs)

        data = zlib.compress(sketch.numpy().tobytes())
        return CompressedTensor(
            method="sketch",
            shape=tuple(tensor.shape),
            dtype=str(tensor.dtype),
            data=data,
            scale=float(sketch_size),
            original_numel=n,
        )

    # ------------------------------------------------------------------
    # Decompression dispatch
    # ------------------------------------------------------------------

    def _decompress_single(self, ct: CompressedTensor) -> torch.Tensor:
        if ct.method == "topk":
            result = torch.zeros(ct.original_numel)
            if ct.indices is not None and ct.values is not None:
                result[ct.indices.long()] = ct.values.float()
            return result.reshape(ct.shape)
        elif ct.method == "quantize":
            if ct.values is None:
                return torch.zeros(ct.shape)
            return self.dequantize(ct.values, ct.scale, ct.zero_point).reshape(ct.shape)
        elif ct.method == "sketch":
            # Sketch cannot be exactly decompressed; return zeros as placeholder
            return torch.zeros(ct.shape)
        elif ct.method == "full":
            return ct.values if ct.values is not None else torch.zeros(ct.shape)
        raise CommunicationError(f"Unknown compression method: {ct.method}")

    # ------------------------------------------------------------------
    # Message encoding / decoding
    # ------------------------------------------------------------------

    def encode_message(
        self,
        update: dict[str, torch.Tensor],
        sender_id: str,
        round_number: int,
        compression: Optional[str] = None,
    ) -> FederatedMessage:
        """Encode an update into a FederatedMessage ready for transmission."""
        compressed = self.compress_update(
            update,
            method=compression or self.default_compression,
            client_id=sender_id,
        )

        total_bytes = sum(self._estimate_size(ct) for ct in compressed.values())

        content_bytes = b""
        for key in sorted(compressed.keys()):
            ct = compressed[key]
            if ct.values is not None:
                content_bytes += ct.values.cpu().numpy().tobytes()
        checksum = hashlib.sha256(content_bytes).hexdigest()

        msg = FederatedMessage(
            sender_id=sender_id,
            round_number=round_number,
            timestamp=time.time(),
            compressed_tensors=compressed,
            checksum=checksum,
            size_bytes=total_bytes,
        )

        self._stats["total_bytes_sent"] += total_bytes
        self._stats["messages_sent"] += 1

        logger.info(
            "Encoded message — sender=%s, round=%d, size=%.1f KB",
            sender_id,
            round_number,
            total_bytes / 1024,
        )
        return msg

    def decode_message(
        self,
        message: FederatedMessage,
    ) -> dict[str, torch.Tensor]:
        """Decode a FederatedMessage back into a dictionary of tensors."""
        result = self.decompress_update(message.compressed_tensors)
        self._stats["total_bytes_received"] += message.size_bytes
        self._stats["messages_received"] += 1
        return result

    # ------------------------------------------------------------------
    # Async buffering
    # ------------------------------------------------------------------

    def buffer_async_update(
        self,
        message: FederatedMessage,
        current_round: int,
    ) -> bool:
        """Buffer an asynchronous update if it's not too stale."""
        staleness = current_round - message.round_number
        if staleness > self._async_buffer.max_staleness:
            logger.warning(
                "Discarding stale update from %s (round %d, current %d)",
                message.sender_id,
                message.round_number,
                current_round,
            )
            return False

        if message.sender_id not in self._async_buffer.buffer:
            self._async_buffer.buffer[message.sender_id] = []
        self._async_buffer.buffer[message.sender_id].append(message)
        return True

    def drain_buffer(self, current_round: int) -> list[FederatedMessage]:
        """Retrieve and clear buffered updates that are still usable."""
        usable: list[FederatedMessage] = []
        for cid in list(self._async_buffer.buffer.keys()):
            msgs = self._async_buffer.buffer[cid]
            fresh = [m for m in msgs if current_round - m.round_number <= self._async_buffer.max_staleness]
            usable.extend(fresh)
            self._async_buffer.buffer[cid] = []
        return usable

    # ------------------------------------------------------------------
    # Bandwidth-adaptive compression
    # ------------------------------------------------------------------

    def adapt_compression(
        self,
        available_bandwidth_kbps: float,
        update_size_bytes: int,
        deadline_s: float = 30.0,
    ) -> dict[str, Any]:
        """Choose compression parameters based on available bandwidth."""
        capacity_bytes = available_bandwidth_kbps * 1024 / 8 * deadline_s
        required_ratio = min(1.0, capacity_bytes / max(update_size_bytes, 1))

        if required_ratio >= 0.8:
            method, bits = "quantize", 16
        elif required_ratio >= 0.3:
            method, bits = "quantize", 8
        elif required_ratio >= 0.05:
            method, bits = "topk", 8
        else:
            method, bits = "sketch", 8

        params = {
            "method": method,
            "ratio": min(required_ratio, 1.0),
            "bits": bits,
            "available_bandwidth_kbps": available_bandwidth_kbps,
            "update_size_bytes": update_size_bytes,
            "deadline_s": deadline_s,
        }
        logger.info("Adaptive compression: %s (ratio=%.3f, bits=%d)", method, required_ratio, bits)
        return params

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_size(ct: CompressedTensor) -> int:
        size = 0
        if ct.values is not None:
            size += ct.values.numel() * ct.values.element_size()
        if ct.indices is not None:
            size += ct.indices.numel() * ct.indices.element_size()
        if ct.data is not None:
            size += len(ct.data)
        return max(size, 1)

    def get_stats(self) -> dict[str, float]:
        return dict(self._stats)
