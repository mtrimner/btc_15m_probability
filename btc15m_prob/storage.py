"""Storage helpers for compact 1-second snapshot files and model artifacts."""

from __future__ import annotations

import csv
import gzip
import logging
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from .utils import ensure_dir

LOGGER = logging.getLogger(__name__)


class SnapshotBatchWriter:
    """Writes batches of dictionaries to either Parquet or CSV.GZ.

    Parquet is preferred when `pyarrow` is installed. CSV.GZ is the fallback because it
    keeps dependencies light and still compresses well enough for laptop-scale testing.
    """

    def __init__(
        self,
        output_dir: str | Path,
        prefix: str,
        session_id: str,
        file_format: str = "auto",
        batch_size: int = 1_000,
    ) -> None:
        self.output_dir = ensure_dir(output_dir)
        self.prefix = prefix
        self.session_id = session_id
        self.batch_size = batch_size
        self.buffer: list[dict] = []

        resolved = file_format.lower()
        if resolved == "auto":
            resolved = "parquet" if _pyarrow_available() else "csv.gz"
        if resolved not in {"parquet", "csv.gz"}:
            raise ValueError(f"Unsupported file format: {file_format}")
        self.file_format = resolved

    def add_row(self, row: dict) -> None:
        self.buffer.append(row)
        if len(self.buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        if self.file_format == "parquet":
            self._flush_parquet()
        else:
            self._flush_csv_gz()
        self.buffer.clear()

    def close(self) -> None:
        self.flush()

    def _bucket_path(self, start_second_ts: int, end_second_ts: int) -> Path:
        suffix = "parquet" if self.file_format == "parquet" else "csv.gz"
        name = (
            f"{self.prefix}_{self.session_id}_"
            f"{start_second_ts}_{end_second_ts}.{suffix}"
        )
        return self.output_dir / name

    def _flush_parquet(self) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - runtime dependency
            raise RuntimeError(
                "pyarrow is required for parquet output. Install requirements.txt or use --format csv.gz."
            ) from exc

        start_ts = int(self.buffer[0]["second_ts"])
        end_ts = int(self.buffer[-1]["second_ts"])
        path = self._bucket_path(start_ts, end_ts)
        frame = pd.DataFrame(self.buffer)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        pq.write_table(table, path, compression="zstd")
        LOGGER.info("Wrote %s rows to %s", len(frame), path)

    def _flush_csv_gz(self) -> None:
        start_ts = int(self.buffer[0]["second_ts"])
        end_ts = int(self.buffer[-1]["second_ts"])
        path = self._bucket_path(start_ts, end_ts)
        frame = pd.DataFrame(self.buffer)
        fieldnames = list(frame.columns)
        with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.buffer)
        LOGGER.info("Wrote %s rows to %s", len(frame), path)


class JsonlGzipWriter:
    """Optional short-retention raw message writer."""

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        ensure_dir(self.output_path.parent)
        self._handle = gzip.open(self.output_path, "wt", encoding="utf-8")

    def write_line(self, payload: str) -> None:
        self._handle.write(payload)
        if not payload.endswith("\n"):
            self._handle.write("\n")

    def close(self) -> None:
        self._handle.close()


def _pyarrow_available() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def discover_snapshot_files(path: str | Path) -> list[Path]:
    root = Path(path)
    if root.is_file():
        return [root]
    files = sorted(root.rglob("*.parquet")) + sorted(root.rglob("*.csv.gz"))
    return sorted(files)


def read_snapshot_files(paths: Sequence[str | Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.suffix == ".parquet":
            frames.append(pd.read_parquet(path))
        elif path.name.endswith(".csv.gz"):
            frames.append(pd.read_csv(path))
        else:
            raise ValueError(f"Unsupported input file: {path}")
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    return frame


def read_snapshot_directory(path: str | Path) -> pd.DataFrame:
    files = discover_snapshot_files(path)
    return read_snapshot_files(files)


def save_dataframe(df: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    ensure_dir(path.parent)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif path.name.endswith(".csv.gz"):
        df.to_csv(path, index=False, compression="gzip")
    elif path.suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError("Output must end in .parquet, .csv, or .csv.gz")
    return path
