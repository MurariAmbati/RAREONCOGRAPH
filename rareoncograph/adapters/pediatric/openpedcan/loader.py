"""
OpenPedCan data loader for multi-cohort pediatric cancer data.

Downloads and parses release files from the OpenPedCan figshare/GitHub
release archives.  Supports reading histology TSV, consensus MAF,
fusions, and gene-level expression matrices across CBTTC, PNOC, GMKF,
and TARGET cohorts.
"""

from __future__ import annotations

import csv
import gzip
import io
import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import httpx

from rareoncograph.adapters.pediatric.openpedcan.models import (
    PedCanExpression,
    PedCanFusion,
    PedCanMutation,
    PedCanSample,
)
from rareoncograph.exceptions import (
    AdapterError,
    DataTransformError,
    SourceUnavailableError,
)

logger = logging.getLogger(__name__)

# Default base URL for OpenPedCan figshare data releases
_FIGSHARE_BASE = "https://figshare.com/ndownloader/articles"

# Default file names in a release archive
_DEFAULT_FILES = {
    "histologies": "histologies.tsv",
    "mutations": "snv-consensus-plus-hotspots.maf.tsv.gz",
    "fusions": "fusion-putative-oncogenic.tsv",
    "expression_tpm": "gene-expression-rsem-tpm-collapsed.rds",  # not tsv — we use long-format
    "expression_long": "gene-counts-rsem-expected_count-collapsed.tsv.gz",
}

# Supported pediatric cohorts
SUPPORTED_COHORTS = {"CBTTC", "PNOC", "GMKF", "TARGET", "DGD", "PBTA", "ALL"}


class OpenPedCanLoader:
    """Loader for OpenPedCan multi-cohort pediatric cancer data.

    Reads TSV / MAF files from figshare release downloads or a local
    directory mirror.  Compressed files are transparently decompressed.

    Parameters
    ----------
    base_url:
        Base download URL for the release.
    release_id:
        Figshare article/release identifier.
    local_dir:
        Read from a local directory instead of downloading.
    timeout:
        HTTP timeout in seconds.
    """

    def __init__(
        self,
        base_url: str = _FIGSHARE_BASE,
        release_id: str = "latest",
        local_dir: Optional[Union[str, Path]] = None,
        timeout: float = 180.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._release_id = release_id
        self._local_dir = Path(local_dir) if local_dir else None
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def open(self) -> None:
        """Initialise the HTTP client (if not using local files)."""
        if self._local_dir is None and self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=15.0),
                follow_redirects=True,
                headers={"User-Agent": "RareOncoGraph/0.1"},
            )
        logger.info(
            "OpenPedCanLoader ready (source=%s, release=%s)",
            self._local_dir or self._base_url,
            self._release_id,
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
        """Read raw bytes from a data file."""
        if self._local_dir:
            path = self._local_dir / filename
            if not path.exists():
                raise SourceUnavailableError(
                    f"Local file not found: {path}",
                    details={"path": str(path)},
                )
            return path.read_bytes()

        url = f"{self._base_url}/{self._release_id}/files/{filename}"
        if self._client is None:
            await self.open()
        assert self._client is not None

        logger.info("OpenPedCanLoader: downloading %s", url)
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
        """Read a TSV (optionally gzipped) into a list of dicts."""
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
        logger.info("OpenPedCanLoader: parsed %d rows from %s", len(rows), filename)
        return rows

    # ------------------------------------------------------------------
    # Typed loaders
    # ------------------------------------------------------------------

    def _clean_int(self, value: Optional[str]) -> Optional[int]:
        """Parse a string to int, returning None on failure."""
        if not value or value in ("", "NA", "None", "."):
            return None
        try:
            return int(float(value))
        except (ValueError, TypeError):
            return None

    def _clean_float(self, value: Optional[str]) -> Optional[float]:
        """Parse a string to float, returning None on failure."""
        if not value or value in ("", "NA", "None", "."):
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    async def load_samples(
        self,
        *,
        filename: Optional[str] = None,
        cohort_filter: Optional[str] = None,
        max_rows: Optional[int] = None,
    ) -> list[PedCanSample]:
        """Load sample/histology metadata, optionally filtered by cohort."""
        fname = filename or _DEFAULT_FILES["histologies"]
        rows = await self._read_tsv(fname, max_rows=max_rows)
        records: list[PedCanSample] = []
        for row in rows:
            if cohort_filter and (row.get("cohort", "") or "").upper() != cohort_filter.upper():
                continue
            try:
                clean = dict(row)
                clean["age_at_diagnosis_days"] = self._clean_int(clean.get("age_at_diagnosis_days"))
                clean["os_days"] = self._clean_int(clean.get("OS_days"))
                clean["efs_days"] = self._clean_int(clean.get("EFS_days"))
                records.append(PedCanSample.model_validate(clean))
            except Exception:
                logger.debug("Skipping invalid sample row", exc_info=True)
        logger.info("OpenPedCanLoader: loaded %d samples", len(records))
        return records

    async def load_mutations(
        self,
        *,
        filename: Optional[str] = None,
        sample_ids: Optional[set[str]] = None,
        gene_symbols: Optional[set[str]] = None,
        cohort_filter: Optional[str] = None,
        max_rows: Optional[int] = None,
    ) -> list[PedCanMutation]:
        """Load somatic mutations from consensus MAF."""
        fname = filename or _DEFAULT_FILES["mutations"]
        rows = await self._read_tsv(fname, max_rows=max_rows)
        records: list[PedCanMutation] = []
        for row in rows:
            if sample_ids and row.get("Tumor_Sample_Barcode", "") not in sample_ids:
                continue
            if gene_symbols and row.get("Hugo_Symbol", "") not in gene_symbols:
                continue
            try:
                clean = dict(row)
                for int_f in ("Entrez_Gene_Id", "Start_Position", "End_Position", "t_depth", "t_alt_count"):
                    clean[int_f] = self._clean_int(clean.get(int_f))
                clean["vaf"] = self._clean_float(clean.get("VAF") or clean.get("vaf"))
                if cohort_filter:
                    clean["cohort"] = cohort_filter
                records.append(PedCanMutation.model_validate(clean))
            except Exception:
                logger.debug("Skipping invalid mutation row", exc_info=True)
        logger.info("OpenPedCanLoader: loaded %d mutations", len(records))
        return records

    async def load_fusions(
        self,
        *,
        filename: Optional[str] = None,
        sample_ids: Optional[set[str]] = None,
        max_rows: Optional[int] = None,
    ) -> list[PedCanFusion]:
        """Load putative oncogenic gene fusions."""
        fname = filename or _DEFAULT_FILES["fusions"]
        rows = await self._read_tsv(fname, max_rows=max_rows)
        records: list[PedCanFusion] = []
        for row in rows:
            if sample_ids and row.get("Sample", "") not in sample_ids:
                continue
            try:
                records.append(PedCanFusion.model_validate(row))
            except Exception:
                logger.debug("Skipping invalid fusion row", exc_info=True)
        logger.info("OpenPedCanLoader: loaded %d fusions", len(records))
        return records

    async def load_expression(
        self,
        *,
        filename: Optional[str] = None,
        sample_ids: Optional[set[str]] = None,
        gene_symbols: Optional[set[str]] = None,
        max_rows: Optional[int] = None,
    ) -> list[PedCanExpression]:
        """Load gene-level expression data in long format.

        The OpenPedCan expression files are large; use *sample_ids*
        and *gene_symbols* filters aggressively.
        """
        fname = filename or _DEFAULT_FILES["expression_long"]
        rows = await self._read_tsv(fname, max_rows=max_rows)
        records: list[PedCanExpression] = []
        for row in rows:
            sid = row.get("sample_id", row.get("Kids_First_Biospecimen_ID", ""))
            gene = row.get("gene_symbol", row.get("Hugo_Symbol", ""))
            if sample_ids and sid not in sample_ids:
                continue
            if gene_symbols and gene not in gene_symbols:
                continue
            try:
                tpm = self._clean_float(row.get("tpm") or row.get("TPM"))
                counts_raw = row.get("expected_count") or row.get("counts")
                counts = self._clean_int(counts_raw)
                records.append(
                    PedCanExpression(
                        sample_id=sid,
                        gene_symbol=gene,
                        ensembl_id=row.get("ensembl_id") or row.get("gene_id"),
                        tpm=tpm,
                        counts=counts,
                        cohort=row.get("cohort"),
                        cancer_group=row.get("cancer_group"),
                    )
                )
            except Exception:
                logger.debug("Skipping invalid expression row", exc_info=True)
        logger.info("OpenPedCanLoader: loaded %d expression records", len(records))
        return records
