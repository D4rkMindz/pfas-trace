"""Feature table for training and evaluation, from local parquet or the 26H.DENG BigQuery warehouse.

Both backends hold the output of `pfas_trace.transform.load_and_transform` (26H.DENG runs a
copy of it in `pfas_import.ingestion.transform`), so callers get the same frame from either.

    from pfas_trace.repository.features import FeatureRepository

    features = FeatureRepository.from_settings("bigquery")
    split = features.train_test(matrix="Groundwater")
    split.train, split.test
"""
# Python 3.13 evaluates annotations eagerly; this defers them like 3.14 does (`-> FeatureRepository`).
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import pandas as pd

from pfas_trace.split import TrainTestSplit, split_by_group
from pfas_trace.storage.base import MissingColumns, TableStorage

FEATURE_TABLE = "pfas_features"

TARGET_COLUMN = "pfas_sum"
# Describe a measurement but are not model inputs.
METADATA_COLUMNS = ("date", "lat", "lon", "name", "city", "matrix", "unit", "type", "sector")
LOCATION_COLUMN = "name"

# BigQuery returns rows in no fixed order. Sorting makes runs reproducible across backends;
# rows that tie on these columns are exact duplicates in the current data.
_ROW_ORDER = ("date", "name", "lat", "lon", "matrix", TARGET_COLUMN)


class FeatureRepository:
    def __init__(self, storage: TableStorage):
        self._storage = storage

    @classmethod
    def from_settings(
        cls, backend: Literal["parquet", "bigquery"] | None = None
    ) -> FeatureRepository:
        """Build the repository on `backend` ("parquet" or "bigquery"), or on FEATURE_STORAGE."""
        # Imported here so the repository loads without a .env (see storage/__init__.py).
        from pfas_trace.storage.factory import get_storage

        return cls(get_storage(backend))

    def columns(self) -> list[str]:
        return self._storage.columns(FEATURE_TABLE)

    def feature_columns(self) -> list[str]:
        """Model input columns: everything except the target and the metadata."""
        excluded = {TARGET_COLUMN, *METADATA_COLUMNS}
        return [column for column in self.columns() if column not in excluded]

    def features(
        self,
        matrix: str | None = None,
        columns: Sequence[str] | None = None,
        max_rows: int | None = None,
    ) -> pd.DataFrame:
        """Return feature rows in a stable order.

        Args:
            matrix: Keep only one sample matrix, e.g. "Groundwater". PFAS sums of
                different matrices use different units (ng/l, ng/kg), so most models
                should train on one matrix at a time.
            columns: Columns to read; all when None. Row order and the matrix
                filter read their columns in addition.
            max_rows: Read at most this many rows (before filtering), for quick looks.

        Raises:
            TableNotFound: The feature table does not exist in the backend.
            MissingColumns: The table lacks a requested column, e.g. `matrix` in a
                table published before 26H.DENG kept the metadata columns.
        """
        available = set(self.columns())
        if matrix is not None and "matrix" not in available:
            raise MissingColumns(FEATURE_TABLE, ["matrix"])

        read_columns = None
        if columns is not None:
            helpers = [c for c in _ROW_ORDER if c in available]
            if matrix is not None:
                helpers.append("matrix")
            read_columns = list(dict.fromkeys([*columns, *helpers]))

        df = self._storage.read_table(FEATURE_TABLE, columns=read_columns, max_rows=max_rows)

        if matrix is not None:
            df = df.loc[df["matrix"] == matrix]

        order = [c for c in _ROW_ORDER if c in df.columns]
        df = df.sort_values(order, kind="mergesort").reset_index(drop=True)

        return df if columns is None else df[list(columns)]

    def train_test(
        self,
        matrix: str | None = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> TrainTestSplit:
        """Split the features by sampling location (see `pfas_trace.split`)."""
        return split_by_group(
            self.features(matrix=matrix),
            group_column=LOCATION_COLUMN,
            test_size=test_size,
            random_state=random_state,
        )
