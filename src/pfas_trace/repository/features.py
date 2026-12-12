"""Feature table and facility tokens for training and evaluation, from local parquet or BigQuery.

26H.DENG (`pfas_import`) is the only feature extractor. Both backends hold the output of its
`domain.features.transform_all`: the BigQuery tables it publishes, or its import files copied to
`data/` by `make features`. Callers get the same frames from either.

    from pfas_trace.repository.features import FacilityTokenRepository, FeatureRepository

    features = FeatureRepository.from_settings("bigquery")
    split = features.train_test(matrix="Groundwater")
    split.train, split.test

    tokens = FacilityTokenRepository.from_settings("bigquery").tokens()  # join on location_id
"""
# Python 3.13 evaluates annotations eagerly; this defers them like 3.14 does (`-> FeatureRepository`).
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import pandas as pd

from pfas_trace.split import TrainTestSplit, split_by_group
from pfas_trace.storage.base import MissingColumns, TableStorage

FEATURE_TABLE = "pfas_features"
FACILITY_TOKENS_TABLE = "pfas_facility_tokens"
SUBSTANCES_TABLE = "pfas_substances"

TARGET_COLUMN = "pfas_sum"
# Describe a measurement but are not model inputs. `location_id` joins the facility tokens, `sample_id` the
# substances. The lab protocol (`month`, `n_substances`, `dataset_name`) stays out of the inputs: a map point has
# none. `n_substances` is NA where a sample's list of substances is unknown or holds mostly detections.
METADATA_COLUMNS = (
    "date", "lat", "lon", "name", "city", "matrix", "unit", "type", "sector", "location_id", "publication_date",
    "month", "n_substances", "dataset_name", "sample_id",
)
# Model inputs that describe the measurement instead of its sources; `feature_columns` leaves them out.
CONTEXT_COLUMNS = ("year",)
LOCATION_COLUMN = "name"
LOCATION_ID_COLUMN = "location_id"
TOKEN_COLUMNS = (
    "location_id", "rank", "source_group", "category", "type", "distance_km", "bearing_sin", "bearing_cos",
)
SUBSTANCE_COLUMNS = ("sample_id", "substance", "value", "detected")

# BigQuery returns rows in no fixed order. Sorting makes runs reproducible across backends; `sample_id` (when
# published) breaks the ties of samples that share the other columns.
_ROW_ORDER = ("date", "name", "lat", "lon", "matrix", TARGET_COLUMN, "sample_id")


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
        """Source feature columns (distance and band counts per source group).

        Everything except the target, the metadata and the context columns (`context_columns`).
        """
        excluded = {TARGET_COLUMN, *METADATA_COLUMNS, *CONTEXT_COLUMNS}
        return [column for column in self.columns() if column not in excluded]

    def context_columns(self) -> list[str]:
        """Context inputs present in the table (`year`); empty for a table published before it existed."""
        available = set(self.columns())
        return [column for column in CONTEXT_COLUMNS if column in available]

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


class FacilityTokenRepository:
    """The nearest facilities per measurement location (`pfas_facility_tokens`), one row per (location, rank)."""

    def __init__(self, storage: TableStorage):
        self._storage = storage

    @classmethod
    def from_settings(
        cls, backend: Literal["parquet", "bigquery"] | None = None
    ) -> FacilityTokenRepository:
        """Build the repository on `backend` ("parquet" or "bigquery"), or on FEATURE_STORAGE."""
        from pfas_trace.storage.factory import get_storage

        return cls(get_storage(backend))

    def tokens(self) -> pd.DataFrame:
        """All tokens, sorted by location and rank (rank 1 = nearest facility).

        Raises:
            TableNotFound: The token table does not exist in the backend.
            MissingColumns: The table lacks one of TOKEN_COLUMNS.
        """
        df = self._storage.read_table(FACILITY_TOKENS_TABLE, columns=list(TOKEN_COLUMNS))
        return df.sort_values([LOCATION_ID_COLUMN, "rank"], kind="mergesort").reset_index(drop=True)


class SubstanceRepository:
    """The substances each sample's lab analysed (`pfas_substances`), one row per (sample, substance): `value` is
    the detected value, 0 when not detected. Joins the feature rows on `sample_id`."""

    def __init__(self, storage: TableStorage):
        self._storage = storage

    @classmethod
    def from_settings(
        cls, backend: Literal["parquet", "bigquery"] | None = None
    ) -> SubstanceRepository:
        """Build the repository on `backend` ("parquet" or "bigquery"), or on FEATURE_STORAGE."""
        from pfas_trace.storage.factory import get_storage

        return cls(get_storage(backend))

    def substances(self) -> pd.DataFrame:
        """All rows, sorted by sample and substance.

        Raises:
            TableNotFound: The substance table does not exist in the backend.
            MissingColumns: The table lacks one of SUBSTANCE_COLUMNS.
        """
        df = self._storage.read_table(SUBSTANCES_TABLE, columns=list(SUBSTANCE_COLUMNS))
        return df.sort_values(["sample_id", "substance"], kind="mergesort").reset_index(drop=True)
