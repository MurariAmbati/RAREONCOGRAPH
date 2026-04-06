"""
Model quantization for deployment.

Implements post-training static/dynamic INT8 quantization,
quantization-aware training (QAT), mixed-precision FP16/INT8
configuration, and performance benchmarking utilities.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class QuantizationResult:
    """Outcome of a quantization procedure."""
    model: nn.Module
    original_size_mb: float = 0.0
    quantized_size_mb: float = 0.0
    compression_ratio: float = 0.0
    original_accuracy: float = 0.0
    quantized_accuracy: float = 0.0
    latency_original_ms: float = 0.0
    latency_quantized_ms: float = 0.0
    method: str = ""


@dataclass
class BenchmarkReport:
    """Aggregated benchmark across multiple quantization strategies."""
    entries: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        if not self.entries:
            return {}
        best = min(self.entries, key=lambda e: e.get("accuracy_drop", float("inf")))
        return {"best_method": best.get("method"), "entries": self.entries}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _model_size_mb(model: nn.Module) -> float:
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.nelement() * p.element_size()
    for b in model.buffers():
        total_bytes += b.nelement() * b.element_size()
    return total_bytes / (1024 * 1024)


def _accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        preds = logits.argmax(dim=-1)
    return (preds == y).float().mean().item()


def _measure_latency(model: nn.Module, sample: torch.Tensor, n_runs: int = 50) -> float:
    """Average inference latency in milliseconds."""
    model.eval()
    # warm-up
    with torch.no_grad():
        for _ in range(5):
            model(sample)
    times: list[float] = []
    with torch.no_grad():
        for _ in range(n_runs):
            start = time.perf_counter()
            model(sample)
            times.append((time.perf_counter() - start) * 1000)
    return sum(times) / len(times)


def _calibrate(model: nn.Module, loader: DataLoader) -> None:
    """Run calibration data through a prepared quantised model."""
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            model(xb)


# ---------------------------------------------------------------------------
# ModelQuantizer
# ---------------------------------------------------------------------------

class ModelQuantizer:
    """Post-training and quantization-aware training toolkit.

    Parameters
    ----------
    device : str
        Torch device for FP32 operations (quantised models run on CPU).
    calibration_batches : int
        Number of batches for static quantization calibration.
    qat_epochs : int
        Default QAT training epochs.
    learning_rate : float
        Optimiser LR for QAT fine-tuning.
    """

    def __init__(
        self,
        device: str = "cpu",
        calibration_batches: int = 32,
        qat_epochs: int = 10,
        learning_rate: float = 1e-4,
    ) -> None:
        self.device = torch.device(device)
        self.calibration_batches = calibration_batches
        self.qat_epochs = qat_epochs
        self.lr = learning_rate

    # -- post-training static quantization ---------------------------------

    def post_training_quantize(
        self,
        model: nn.Module,
        data: dict[str, torch.Tensor],
        backend: str = "x86",
    ) -> QuantizationResult:
        """Post-training static INT8 quantization with calibration.

        The model is prepared with observers, calibrated on a subset of
        *data*, then converted to a fully quantised representation.
        """
        model = copy.deepcopy(model).cpu().eval()
        x = data["x"].cpu()
        y = data["y"].cpu()

        result = QuantizationResult(model=model, method="post_training_static_int8")
        result.original_size_mb = _model_size_mb(model)
        result.original_accuracy = _accuracy(model, x, y)
        result.latency_original_ms = _measure_latency(model, x[:1])

        # fuse common patterns if possible
        try:
            model = torch.ao.quantization.fuse_modules(model, [["0", "1"]], inplace=False)
        except Exception:
            pass  # not all architectures have fusable patterns

        model.qconfig = torch.ao.quantization.get_default_qconfig(backend)
        torch.ao.quantization.prepare(model, inplace=True)

        # calibrate
        dataset = TensorDataset(x, y)
        loader = DataLoader(dataset, batch_size=64, shuffle=False)
        batches = 0
        model.eval()
        with torch.no_grad():
            for xb, _ in loader:
                model(xb)
                batches += 1
                if batches >= self.calibration_batches:
                    break

        torch.ao.quantization.convert(model, inplace=True)

        result.model = model
        result.quantized_size_mb = _model_size_mb(model)
        result.compression_ratio = result.original_size_mb / max(result.quantized_size_mb, 1e-6)
        result.quantized_accuracy = _accuracy(model, x, y)
        result.latency_quantized_ms = _measure_latency(model, x[:1])

        logger.info(
            "Post-training INT8: size %.2f->%.2f MB  acc %.4f->%.4f  latency %.2f->%.2f ms",
            result.original_size_mb, result.quantized_size_mb,
            result.original_accuracy, result.quantized_accuracy,
            result.latency_original_ms, result.latency_quantized_ms,
        )
        return result

    # -- quantization-aware training ---------------------------------------

    def quantization_aware_train(
        self,
        model: nn.Module,
        data: dict[str, torch.Tensor],
        epochs: Optional[int] = None,
        backend: str = "x86",
    ) -> QuantizationResult:
        """Quantization-Aware Training (QAT).

        Inserts fake-quantize modules, fine-tunes the model for *epochs*,
        then converts to true quantised weights.
        """
        epochs = epochs or self.qat_epochs
        model = copy.deepcopy(model).cpu()
        x = data["x"].cpu()
        y = data["y"].cpu()

        result = QuantizationResult(model=model, method="quantization_aware_training")
        result.original_size_mb = _model_size_mb(model)
        result.original_accuracy = _accuracy(model, x, y)
        result.latency_original_ms = _measure_latency(model, x[:1])

        # prepare QAT
        model.train()
        model.qconfig = torch.ao.quantization.get_default_qat_qconfig(backend)
        torch.ao.quantization.prepare_qat(model, inplace=True)

        dataset = TensorDataset(x, y)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        optimiser = Adam(model.parameters(), lr=self.lr)

        for epoch in range(epochs):
            epoch_loss = 0.0
            model.train()
            for xb, yb in loader:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item() * xb.size(0)
            avg = epoch_loss / len(dataset)
            if (epoch + 1) % max(epochs // 5, 1) == 0:
                logger.info("QAT epoch %d/%d  loss=%.4f", epoch + 1, epochs, avg)

        # convert to quantised model
        model.eval()
        torch.ao.quantization.convert(model, inplace=True)

        result.model = model
        result.quantized_size_mb = _model_size_mb(model)
        result.compression_ratio = result.original_size_mb / max(result.quantized_size_mb, 1e-6)
        result.quantized_accuracy = _accuracy(model, x, y)
        result.latency_quantized_ms = _measure_latency(model, x[:1])

        logger.info(
            "QAT: size %.2f->%.2f MB  acc %.4f->%.4f",
            result.original_size_mb, result.quantized_size_mb,
            result.original_accuracy, result.quantized_accuracy,
        )
        return result

    # -- mixed precision config -------------------------------------------

    def mixed_precision_config(
        self,
        model: nn.Module,
        sensitive_layers: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Generate a mixed-precision configuration.

        Layers listed in *sensitive_layers* remain FP32; all others are
        marked for INT8 quantization.  Returns a config dict that can be
        applied with ``torch.ao.quantization`` per-layer qconfigs.
        """
        sensitive_layers = sensitive_layers or []
        int8_qconfig = torch.ao.quantization.get_default_qconfig("x86")

        layer_configs: dict[str, Any] = {}
        fp32_count = 0
        int8_count = 0

        for name, mod in model.named_modules():
            if not isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                continue
            if any(s in name for s in sensitive_layers):
                layer_configs[name] = {"dtype": "fp32", "qconfig": None}
                fp32_count += 1
            else:
                layer_configs[name] = {"dtype": "int8", "qconfig": int8_qconfig}
                int8_count += 1

        logger.info("Mixed-precision config: %d FP32 layers, %d INT8 layers", fp32_count, int8_count)
        return {
            "layer_configs": layer_configs,
            "fp32_layers": fp32_count,
            "int8_layers": int8_count,
            "sensitive_layers": sensitive_layers,
        }

    # -- dynamic quantization ---------------------------------------------

    def dynamic_quantize(
        self,
        model: nn.Module,
        data: Optional[dict[str, torch.Tensor]] = None,
    ) -> QuantizationResult:
        """Dynamic quantization (weights quantised, activations at runtime).

        No calibration data required.  Applies to ``nn.Linear`` and
        ``nn.LSTM`` layers.
        """
        model = copy.deepcopy(model).cpu().eval()
        result = QuantizationResult(model=model, method="dynamic_int8")
        result.original_size_mb = _model_size_mb(model)

        if data is not None:
            x, y = data["x"].cpu(), data["y"].cpu()
            result.original_accuracy = _accuracy(model, x, y)
            result.latency_original_ms = _measure_latency(model, x[:1])

        quantised = torch.ao.quantization.quantize_dynamic(
            model,
            {nn.Linear, nn.LSTM},
            dtype=torch.qint8,
        )

        result.model = quantised
        result.quantized_size_mb = _model_size_mb(quantised)
        result.compression_ratio = result.original_size_mb / max(result.quantized_size_mb, 1e-6)

        if data is not None:
            result.quantized_accuracy = _accuracy(quantised, x, y)
            result.latency_quantized_ms = _measure_latency(quantised, x[:1])

        logger.info(
            "Dynamic INT8: size %.2f->%.2f MB (%.1fx compression)",
            result.original_size_mb, result.quantized_size_mb, result.compression_ratio,
        )
        return result

    # -- benchmark --------------------------------------------------------

    def benchmark_quantized(
        self,
        model: nn.Module,
        data: dict[str, torch.Tensor],
        methods: Optional[list[str]] = None,
    ) -> BenchmarkReport:
        """Benchmark multiple quantization methods side by side.

        Parameters
        ----------
        model : nn.Module
            Baseline FP32 model.
        data : dict
            Must contain ``"x"`` and ``"y"``.
        methods : list[str], optional
            Subset of ``["dynamic", "static", "qat"]``.  Defaults to all.
        """
        methods = methods or ["dynamic", "static", "qat"]
        report = BenchmarkReport()
        x, y = data["x"].cpu(), data["y"].cpu()
        baseline_acc = _accuracy(model.cpu().eval(), x, y)
        baseline_size = _model_size_mb(model)
        baseline_lat = _measure_latency(model, x[:1])

        dispatch = {
            "dynamic": self.dynamic_quantize,
            "static": self.post_training_quantize,
            "qat": self.quantization_aware_train,
        }

        for method_name in methods:
            fn = dispatch.get(method_name)
            if fn is None:
                logger.warning("Unknown quantization method: %s", method_name)
                continue
            try:
                res = fn(model, data)
                entry = {
                    "method": method_name,
                    "original_size_mb": baseline_size,
                    "quantized_size_mb": res.quantized_size_mb,
                    "compression_ratio": res.compression_ratio,
                    "original_accuracy": baseline_acc,
                    "quantized_accuracy": res.quantized_accuracy,
                    "accuracy_drop": baseline_acc - res.quantized_accuracy,
                    "latency_original_ms": baseline_lat,
                    "latency_quantized_ms": res.latency_quantized_ms,
                    "speedup": baseline_lat / max(res.latency_quantized_ms, 1e-6),
                }
                report.entries.append(entry)
                logger.info(
                    "Benchmark %s: acc_drop=%.4f  compression=%.1fx  speedup=%.1fx",
                    method_name, entry["accuracy_drop"],
                    entry["compression_ratio"], entry["speedup"],
                )
            except Exception as exc:
                logger.error("Benchmark %s failed: %s", method_name, exc)
                report.entries.append({"method": method_name, "error": str(exc)})

        return report
