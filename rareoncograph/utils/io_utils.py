"""
I/O utilities for RareOncoGraph.

Provides:
- read_json / write_json   — async JSON file I/O
- read_yaml / write_yaml   — async YAML file I/O
- read_tsv / write_tsv     — async TSV file I/O
- read_gzip_text           — decompress + read gzipped text
- write_gzip_text          — compress + write gzipped text
- atomic_write             — write to a temp file then rename (crash-safe)
- ensure_dir               — mkdir -p helper
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------


def ensure_dir(path: str | Path) -> Path:
    """Create *path* (and parents) if it doesn't exist.  Returns the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


async def read_json(path: str | Path) -> Any:
    """Read and parse a JSON file asynchronously via thread executor."""
    import asyncio

    def _read() -> Any:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    return await asyncio.get_running_loop().run_in_executor(None, _read)


async def write_json(
    path: str | Path,
    data: Any,
    *,
    indent: int = 2,
    atomic: bool = True,
) -> Path:
    """Write *data* as JSON.  Uses atomic write by default."""
    import asyncio

    p = Path(path)

    def _write() -> None:
        payload = json.dumps(data, indent=indent, default=str, ensure_ascii=False)
        if atomic:
            _atomic_write_text(p, payload)
        else:
            ensure_dir(p.parent)
            p.write_text(payload, encoding="utf-8")

    await asyncio.get_running_loop().run_in_executor(None, _write)
    return p


# ---------------------------------------------------------------------------
# YAML
# ---------------------------------------------------------------------------


async def read_yaml(path: str | Path) -> Any:
    """Read and parse a YAML file."""
    import asyncio

    def _read() -> Any:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML is required for YAML I/O: pip install pyyaml") from exc
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    return await asyncio.get_running_loop().run_in_executor(None, _read)


async def write_yaml(
    path: str | Path,
    data: Any,
    *,
    atomic: bool = True,
) -> Path:
    """Write *data* as YAML."""
    import asyncio

    p = Path(path)

    def _write() -> None:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML is required for YAML I/O: pip install pyyaml") from exc
        payload = yaml.dump(data, default_flow_style=False, allow_unicode=True)
        if atomic:
            _atomic_write_text(p, payload)
        else:
            ensure_dir(p.parent)
            p.write_text(payload, encoding="utf-8")

    await asyncio.get_running_loop().run_in_executor(None, _write)
    return p


# ---------------------------------------------------------------------------
# TSV
# ---------------------------------------------------------------------------


async def read_tsv(path: str | Path, *, has_header: bool = True) -> list[dict[str, str]] | list[list[str]]:
    """Read a TSV file.  Returns list-of-dicts when *has_header* is True."""
    import asyncio

    def _read() -> list[dict[str, str]] | list[list[str]]:
        with open(path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh, delimiter="\t")
            rows = list(reader)
        if not rows:
            return []
        if has_header:
            header = rows[0]
            return [dict(zip(header, row)) for row in rows[1:]]
        return rows

    return await asyncio.get_running_loop().run_in_executor(None, _read)


async def write_tsv(
    path: str | Path,
    rows: list[dict[str, Any]] | list[list[Any]],
    *,
    header: list[str] | None = None,
    atomic: bool = True,
) -> Path:
    """Write rows to a TSV file."""
    import asyncio

    p = Path(path)

    def _write() -> None:
        buf = io.StringIO()
        if rows and isinstance(rows[0], dict):
            fieldnames = header or list(rows[0].keys())  # type: ignore[union-attr]
            writer = csv.DictWriter(buf, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)  # type: ignore[arg-type]
        else:
            writer_list = csv.writer(buf, delimiter="\t")
            if header:
                writer_list.writerow(header)
            for row in rows:
                writer_list.writerow(row)
        payload = buf.getvalue()
        if atomic:
            _atomic_write_text(p, payload)
        else:
            ensure_dir(p.parent)
            p.write_text(payload, encoding="utf-8")

    await asyncio.get_running_loop().run_in_executor(None, _write)
    return p


# ---------------------------------------------------------------------------
# Gzip
# ---------------------------------------------------------------------------


async def read_gzip_text(path: str | Path, encoding: str = "utf-8") -> str:
    """Read a gzip-compressed text file."""
    import asyncio

    def _read() -> str:
        with gzip.open(path, "rt", encoding=encoding) as fh:
            return fh.read()

    return await asyncio.get_running_loop().run_in_executor(None, _read)


async def write_gzip_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    level: int = 6,
) -> Path:
    """Write text to a gzip-compressed file."""
    import asyncio

    p = Path(path)

    def _write() -> None:
        ensure_dir(p.parent)
        with gzip.open(p, "wt", encoding=encoding, compresslevel=level) as fh:
            fh.write(text)

    await asyncio.get_running_loop().run_in_executor(None, _write)
    return p


# ---------------------------------------------------------------------------
# Atomic write
# ---------------------------------------------------------------------------


def atomic_write(path: str | Path, data: bytes | str) -> Path:
    """Write *data* atomically: write to temp file, then rename.

    This guarantees that a crash mid-write cannot corrupt the target file.
    """
    p = Path(path)
    if isinstance(data, str):
        _atomic_write_text(p, data)
    else:
        _atomic_write_bytes(p, data)
    return p


def _atomic_write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
