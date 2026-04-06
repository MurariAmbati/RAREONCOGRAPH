"""
OpenPBTA data loader for the S3-hosted Open Pediatric Brain Tumor Atlas.

Reads TSV and MAF files from ``s3://d3b-openaccess-us-east-1-prd-pbta/``
and parses them into typed Pydantic models.  Supports reading from local
mirrors as well.

File layout (typical release):
    pbta-histologies.tsv
    pbta-snv-consensus-mutation.maf.tsv.gz
    pbta-fusion-putative-oncogenic.tsv
    pbta-cnv-consensus.seg.gz
    pbta-gene-expression-rsem-tpm.polya.rds  (not used here)
"""

from __future__ import annotations

import csv
import gzip
import io
import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import httpx

from rareoncograph.adapters.pediatric.openpbta.models import (
    OpenPBTACNV,
    OpenPBTAFusion,
    OpenPBTAHistology,
    OpenPBTAMutation,
    OpenPBTASample,
)
from rareoncograph.exceptions import (
    AdapterError,
    DataTransformError,
    SourceUnavailableError,
)

logger = logging.getLogger(__name__)

_S3_BUCKET_URL = "https://d3b-openaccess-us-east-1-prd-pbta.s3.amazonaws.com"

# Default file names within a release directory
_DEFAULT_FILES = {
    "histologies": "pbta-histologies.tsv",
    "mutations": "pbta-snv-consensus-mutation.maf.tsv.gz",
    "fusions": "pbta-fusion-putative-oncogenic.tsv",
    "cnv": "pbta-cnv-consensus.seg.gz",
}


class OpenPBTALoader:
    """Loader for the Open Pediatric Brain Tumor Atlas data.

    Reads TSV/MAF files either from S3 (the public bucket) or from a
    local directory mirror.  Decompresses gzipped files transparently.

    Parameters
    ----------
    base_url:
        S3 bucket URL (or local file path prefix).
    release:
        Release tag or subdirectory (e.g. ``"v23"``).
    local_dir:
        When set, files are read from this local directory instead of S3.
    timeout:
        HTTP timeout in seconds for S3 downloads.
    """

    def __init__(
        self,
        base_url: str = _S3_BUCKET_URL,
        release: str = "current",
        local_dir: Optional[Union[str, Path]] = None,
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._release = release
        self._local_dir = Path(local_dir) if local_dir else None
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def open(self) -> None:
        """Create the HTTP client for S3 downloads."""
        if self._local_dir is None and self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=15.0),
                follow_redirects=True,
                headers={"User-Agent": "RareOncoGraph/0.1"},
            )
        logger.info(
            "OpenPBTALoader ready (source=%s, release=%s)",
            self._local_dir or self._base_url,
            self._release,
        )

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------------
    # Raw file reading
    # ------------------------------------------------------------------

    async def _read_file_bytes(self, filename: str) -> bytes:
        """Read raw bytes for a dataset file, from S3 or local disk."""
        if self._local_dir:
            path = self._local_dir / filename
            if not path.exists():
                raise SourceUnavailableError(
                    f"Local file not found: {path}",
                    details={"path": str(path)},
                )
            return path.read_bytes()

        url = f"{self._base_url}/{self._release}/{filename}"
        if self._client is None:
            await self.open()
        assert self._client is not None

        logger.info("OpenPBTALoader: downloading %s", url)
        resp = await self._client.get(url)
        if resp.status_code != 200:
            raise SourceUnavailableError(
                f"Failed to download {url}: HTTP {resp.status_code}",
                details={"url": url, "status": resp.status_code},
            )
        return resp.content

    async def _read_tsv(
        self, filename: str, *, max_rows: Optional[int] = None
    ) -> list[dict[str, str]]:
        """Read a TSV (optionally gzipped) file and return rows as dicts."""
        raw = await self._read_file_bytes(filename)
        if filename.endswith(".gz"):
            raw = gzip.decompress(raw)
        text = raw.decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(text), delimiter="\t")
        rows: list[dict[str, str]] = []
        for i, row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break
            rows.append(row)
        logger.info("OpenPBTALoader: parsed %d rows from %s", len(rows), filename)
        return rows

    # ------------------------------------------------------------------
    # Typed loaders
    # ------------------------------------------------------------------

    async def load_histologies(
        self,
        *,
        filename: Optional[str] = None,
        max_rows: Optional[int] = None,
    ) -> list[OpenPBTAHistology]:
        """Load histology / clinical metadata."""
        fname = filename or _DEFAULT_FILES["histologies"]
        rows = await self._read_tsv(fname, max_rows=max_rows)
        records: list[OpenPBTAHistology] = []
        for row in rows:
            try:
                # Convert numeric fields
                clean = dict(row)
                for int_field in ("age_at_diagnosis_days", "OS_days", "EFS_days"):
                    val = clean.get(int_field)
                    if val and val not in ("", "NA", "None"):
                        try:
                            clean[int_field] = int(float(val))
                        except (ValueError, TypeError):
                            clean[int_field] = None
                    else:
                        clean[int_field] = None
                records.append(OpenPBTAHistology.model_validate(clean))
            except Exception:
                logger.debug("Skipping invalid histology row", exc_info=True)
        logger.info("OpenPBTALoader: loaded %d histology records", len(records))
        return records

    async def load_samples(
        self,
        *,
        filename: Optional[str] = None,
        max_rows: Optional[int] = None,
    ) -> list[OpenPBTASample]:
        """Load sample metadata (derived from the histologies file)."""
        histologies = await self.load_histologies(
            filename=filename, max_rows=max_rows
        )
        seen: set[str] = set()
        samples: list[OpenPBTASample] = []
        for h in histologies:
            if h.sample_id and h.sample_id not in seen:
                seen.add(h.sample_id)
                samples.append(
                    OpenPBTASample(
                        sample_id=h.sample_id,
                        participant_id=h.participant_id,
                        cohort=h.cohort,
                    )
                )
        logger.info("OpenPBTALoader: extracted %d unique samples", len(samples))
        return samples

    async def load_mutations(
        self,
        *,
        filename: Optional[str] = None,
        sample_ids: Optional[set[str]] = None,
        gene_symbols: Optional[set[str]] = None,
        max_rows: Optional[int] = None,
    ) -> list[OpenPBTAMutation]:
        """Load somatic mutations from consensus MAF.

        Parameters
        ----------
        filename:
            Override the default MAF file path.
        sample_ids:
            Filter to specific samples.
        gene_symbols:
            Filter to specific genes.
        max_rows:
            Cap on records to parse.
        """
        fname = filename or _DEFAULT_FILES["mutations"]
        rows = await self._read_tsv(fname, max_rows=max_rows)
        records: list[OpenPBTAMutation] = []
        for row in rows:
            if sample_ids and row.get("Tumor_Sample_Barcode", "") not in sample_ids:
                continue
            if gene_symbols and row.get("Hugo_Symbol", "") not in gene_symbols:
                continue
            try:
                clean = dict(row)
                for int_field in (
                    "Entrez_Gene_Id", "Start_Position", "End_Position",
                    "t_depth", "t_alt_count", "t_ref_count", "n_depth",
                ):
                    val = clean.get(int_field)
                    if val and val not in ("", "NA", "None", "."):
                        try:
                            clean[int_field] = int(float(val))
                        except (ValueError, TypeError):
                            clean[int_field] = None
                    else:
                        clean[int_field] = None
                vaf = clean.get("VAF")
                if vaf and vaf not in ("", "NA", "None", "."):
                    try:
                        clean["VAF"] = float(vaf)
                    except (ValueError, TypeError):
                        clean["VAF"] = None
                else:
                    clean["VAF"] = None
                records.append(OpenPBTAMutation.model_validate(clean))
            except Exception:
                logger.debug("Skipping invalid mutation row", exc_info=True)
        logger.info("OpenPBTALoader: loaded %d mutation records", len(records))
        return records

    async def load_fusions(
        self,
        *,
        filename: Optional[str] = None,
        sample_ids: Optional[set[str]] = None,
        max_rows: Optional[int] = None,
    ) -> list[OpenPBTAFusion]:
        """Load putative oncogenic gene fusions."""
        fname = filename or _DEFAULT_FILES["fusions"]
        rows = await self._read_tsv(fname, max_rows=max_rows)
        records: list[OpenPBTAFusion] = []
        for row in rows:
            if sample_ids and row.get("Sample", "") not in sample_ids:
                continue
            try:
                records.append(OpenPBTAFusion.model_validate(row))
            except Exception:
                logger.debug("Skipping invalid fusion row", exc_info=True)
        logger.info("OpenPBTALoader: loaded %d fusion records", len(records))
        return records

    async def load_cnvs(
        self,
        *,
        filename: Optional[str] = None,
        sample_ids: Optional[set[str]] = None,
        gene_symbols: Optional[set[str]] = None,
        max_rows: Optional[int] = None,
    ) -> list[OpenPBTACNV]:
        """Load consensus copy-number variants."""
        fname = filename or _DEFAULT_FILES["cnv"]
        rows = await self._read_tsv(fname, max_rows=max_rows)
        records: list[OpenPBTACNV] = []
        for row in rows:
            if sample_ids and row.get("Kids_First_Biospecimen_ID", "") not in sample_ids:
                continue
            if gene_symbols and row.get("gene_symbol", "") not in gene_symbols:
                continue
            try:
                clean = dict(row)
                for int_field in ("start", "end", "num_probes"):
                    val = clean.get(int_field)
                    if val and val not in ("", "NA", "None", "."):
                        try:
                            clean[int_field] = int(float(val))
                        except (ValueError, TypeError):
                            clean[int_field] = None
                    else:
                        clean[int_field] = None
                for float_field in ("copy.number", "seg.mean", "ploidy"):
                    val = clean.get(float_field)
                    if val and val not in ("", "NA", "None", "."):
                        try:
                            clean[float_field] = float(val)
                        except (ValueError, TypeError):
                            clean[float_field] = None
                    else:
                        clean[float_field] = None
                records.append(OpenPBTACNV.model_validate(clean))
            except Exception:
                logger.debug("Skipping invalid CNV row", exc_info=True)
        logger.info("OpenPBTALoader: loaded %d CNV records", len(records))
        return records
