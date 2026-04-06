"""
Serialization utilities for RareOncoGraph.

Provides:
- model_to_json / model_from_json     — Pydantic model ↔ JSON string
- model_to_yaml / model_from_yaml     — Pydantic model ↔ YAML string
- model_to_msgpack / model_from_msgpack — Pydantic model ↔ MessagePack bytes
- numpy_to_json / numpy_from_json     — numpy array ↔ JSON-safe dict
- tensor_to_json / tensor_from_json   — torch Tensor ↔ JSON-safe dict
- serialize / deserialize             — auto-dispatch by type
"""

from __future__ import annotations

import base64
import datetime
import enum
import json
import logging
from typing import Any, Type, TypeVar

import numpy as np
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom JSON encoder
# ---------------------------------------------------------------------------


class _ExtendedEncoder(json.JSONEncoder):
    """JSON encoder with support for numpy, datetime, enum, bytes, set."""

    def default(self, o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return {"__type__": "ndarray", "dtype": str(o.dtype), "data": o.tolist()}
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, (datetime.datetime, datetime.date)):
            return {"__type__": "datetime", "iso": o.isoformat()}
        if isinstance(o, datetime.timedelta):
            return {"__type__": "timedelta", "seconds": o.total_seconds()}
        if isinstance(o, enum.Enum):
            return {"__type__": "enum", "class": type(o).__name__, "value": o.value}
        if isinstance(o, bytes):
            return {"__type__": "bytes", "b64": base64.b64encode(o).decode("ascii")}
        if isinstance(o, set):
            return {"__type__": "set", "items": sorted(o, key=str)}
        if isinstance(o, frozenset):
            return {"__type__": "frozenset", "items": sorted(o, key=str)}
        return super().default(o)


def _object_hook(d: dict) -> Any:
    """Reconstruct custom types from JSON dicts."""
    t = d.get("__type__")
    if t == "ndarray":
        return np.array(d["data"], dtype=d["dtype"])
    if t == "datetime":
        return datetime.datetime.fromisoformat(d["iso"])
    if t == "timedelta":
        return datetime.timedelta(seconds=d["seconds"])
    if t == "bytes":
        return base64.b64decode(d["b64"])
    if t == "set":
        return set(d["items"])
    if t == "frozenset":
        return frozenset(d["items"])
    return d


# ---------------------------------------------------------------------------
# Pydantic ↔ JSON
# ---------------------------------------------------------------------------


def model_to_json(model: BaseModel, *, indent: int = 2) -> str:
    """Serialize a Pydantic model to a JSON string."""
    data = model.model_dump(mode="python")
    return json.dumps(data, cls=_ExtendedEncoder, indent=indent, ensure_ascii=False)


def model_from_json(json_str: str, model_class: Type[T]) -> T:
    """Deserialize a JSON string into a Pydantic model."""
    data = json.loads(json_str, object_hook=_object_hook)
    return model_class.model_validate(data)


# ---------------------------------------------------------------------------
# Pydantic ↔ YAML
# ---------------------------------------------------------------------------


def model_to_yaml(model: BaseModel) -> str:
    """Serialize a Pydantic model to a YAML string."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required: pip install pyyaml") from exc
    data = model.model_dump(mode="python")
    # Convert numpy/datetime/etc via JSON round-trip
    json_safe = json.loads(json.dumps(data, cls=_ExtendedEncoder))
    return yaml.dump(json_safe, default_flow_style=False, allow_unicode=True)


def model_from_yaml(yaml_str: str, model_class: Type[T]) -> T:
    """Deserialize a YAML string into a Pydantic model."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required: pip install pyyaml") from exc
    data = yaml.safe_load(yaml_str)
    return model_class.model_validate(data)


# ---------------------------------------------------------------------------
# Pydantic ↔ MessagePack
# ---------------------------------------------------------------------------


def model_to_msgpack(model: BaseModel) -> bytes:
    """Serialize a Pydantic model to MessagePack bytes."""
    try:
        import msgpack
    except ImportError as exc:
        raise ImportError("msgpack is required: pip install msgpack") from exc
    data = model.model_dump(mode="python")
    json_safe = json.loads(json.dumps(data, cls=_ExtendedEncoder))
    return msgpack.packb(json_safe, use_bin_type=True)


def model_from_msgpack(data: bytes, model_class: Type[T]) -> T:
    """Deserialize MessagePack bytes into a Pydantic model."""
    try:
        import msgpack
    except ImportError as exc:
        raise ImportError("msgpack is required: pip install msgpack") from exc
    unpacked = msgpack.unpackb(data, raw=False)
    return model_class.model_validate(unpacked)


# ---------------------------------------------------------------------------
# Numpy ↔ JSON
# ---------------------------------------------------------------------------


def numpy_to_json(arr: np.ndarray) -> dict[str, Any]:
    """Convert a numpy array to a JSON-serializable dict."""
    return {
        "__type__": "ndarray",
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "data": base64.b64encode(arr.tobytes()).decode("ascii"),
    }


def numpy_from_json(d: dict[str, Any]) -> np.ndarray:
    """Reconstruct a numpy array from a dict produced by numpy_to_json."""
    raw = base64.b64decode(d["data"])
    arr = np.frombuffer(raw, dtype=d["dtype"])
    return arr.reshape(d["shape"])


# ---------------------------------------------------------------------------
# Torch Tensor ↔ JSON
# ---------------------------------------------------------------------------


def tensor_to_json(tensor: Any) -> dict[str, Any]:
    """Convert a PyTorch Tensor to a JSON-serializable dict."""
    import torch

    arr: np.ndarray = tensor.detach().cpu().numpy()
    return {
        "__type__": "tensor",
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "data": base64.b64encode(arr.tobytes()).decode("ascii"),
    }


def tensor_from_json(d: dict[str, Any]) -> Any:
    """Reconstruct a PyTorch Tensor from a dict produced by tensor_to_json."""
    import torch

    raw = base64.b64decode(d["data"])
    arr = np.frombuffer(raw, dtype=d["dtype"]).reshape(d["shape"])
    return torch.from_numpy(arr.copy())


# ---------------------------------------------------------------------------
# Auto-dispatch serialize / deserialize
# ---------------------------------------------------------------------------


def serialize(obj: Any, *, format: str = "json") -> str | bytes:
    """Serialize *obj* to the specified format.

    Supported formats: ``"json"``, ``"yaml"``, ``"msgpack"``.
    """
    if isinstance(obj, BaseModel):
        if format == "json":
            return model_to_json(obj)
        if format == "yaml":
            return model_to_yaml(obj)
        if format == "msgpack":
            return model_to_msgpack(obj)
    # fallback: plain JSON via extended encoder
    if format == "json":
        return json.dumps(obj, cls=_ExtendedEncoder, indent=2, ensure_ascii=False)
    raise ValueError(f"Unsupported format: {format}")


def deserialize(
    data: str | bytes,
    model_class: Type[T] | None = None,
    *,
    format: str = "json",
) -> Any:
    """Deserialize *data* from the specified format.

    If *model_class* is provided, the result is validated as that Pydantic model.
    """
    if model_class is not None:
        if format == "json":
            return model_from_json(data, model_class)  # type: ignore[arg-type]
        if format == "yaml":
            return model_from_yaml(data, model_class)  # type: ignore[arg-type]
        if format == "msgpack":
            return model_from_msgpack(data, model_class)  # type: ignore[arg-type]
    if format == "json":
        return json.loads(data, object_hook=_object_hook)  # type: ignore[arg-type]
    raise ValueError(f"Unsupported format: {format}")
