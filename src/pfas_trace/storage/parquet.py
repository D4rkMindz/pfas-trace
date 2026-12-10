"""Parquet files as table storage, e.g. DATA_DIR/features.parquet (local or on S3)."""
from collections.abc import Mapping, Sequence

import pandas as pd
import pyarrow.parquet as pq
from upath import UPath

from pfas_trace.storage.base import TableNotFound, TableStorage


class ParquetStorage(TableStorage):
    """Maps table names to parquet files, local or remote (UPath, e.g. s3://)."""

    def __init__(self, files: Mapping[str, UPath]):
        self._files = dict(files)

    def _path(self, table: str) -> UPath:
        path = self._files.get(table)
        if path is None or not path.exists():
            raise TableNotFound(
                f"No parquet file for table {table!r} (expected {path}). "
                "Run `make features` first (extracts the features with 26H.DENG)."
            )
        return path

    def columns(self, table: str) -> list[str]:
        # pandas/pyarrow don't take a remote UPath, but they read from its file handle.
        with self._path(table).open("rb") as file:
            return pq.read_schema(file).names

    def read_table(
        self,
        table: str,
        columns: Sequence[str] | None = None,
        max_rows: int | None = None,
    ) -> pd.DataFrame:
        self._check_columns(table, columns)
        with self._path(table).open("rb") as file:
            df = pd.read_parquet(file, columns=list(columns) if columns else None)
        return df if max_rows is None else df.head(max_rows)

    def version(self, table: str) -> str:
        return str(self._path(table).stat().st_mtime_ns)

    def write_table(self, table: str, df: pd.DataFrame) -> None:
        path = self._files[table]
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary name first so an interrupted write never replaces the table.
        partial = path.with_suffix(".partial")
        with partial.open("wb") as file:
            df.to_parquet(file, index=False)
        partial.rename(path)
