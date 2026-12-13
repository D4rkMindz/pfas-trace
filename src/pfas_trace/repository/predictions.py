"""Model predictions, written by the predictor and read by the API: `pfas_predictions` (one row per location, matrix
and year) and, for a per-chemical champion, `pfas_substance_predictions` (one row per location, matrix, year and
chemical)."""
from __future__ import annotations

from typing import Literal

import pandas as pd

from pfas_trace.storage.base import MissingColumns, TableStorage

PREDICTION_TABLE = "pfas_predictions"
# `p_present` and `present` (the green label) are null for a champion without one.
PREDICTION_COLUMNS = (
    "location_id", "matrix", "year", "prediction", "value", "low", "high",
    "p_nonzero", "p_present", "present", "model_version", "features_version",
)
SUBSTANCE_PREDICTION_TABLE = "pfas_substance_predictions"
SUBSTANCE_PREDICTION_COLUMNS = (
    "location_id", "matrix", "year", "substance", "p_detected", "p_analysed", "value", "model_version",
    "features_version",
)


class PredictionRepository:
    def __init__(self, storage: TableStorage):
        self._storage = storage

    @classmethod
    def from_settings(cls, backend: Literal["parquet", "bigquery"] | None = None) -> PredictionRepository:
        """Build the repository on `backend`, writing to `Settings.PREDICTION_DATASET` on BigQuery."""
        from pfas_trace.config import settings
        from pfas_trace.storage.factory import get_storage

        return cls(get_storage(backend, dataset=settings.PREDICTION_DATASET))

    def predictions(self) -> pd.DataFrame:
        """All predictions. Raises TableNotFound before the first write."""
        return self._storage.read_table(PREDICTION_TABLE)

    def version(self) -> str:
        return self._storage.version(PREDICTION_TABLE)

    def write(self, df: pd.DataFrame) -> None:
        """Replace the table with `df`. Raises MissingColumns when a column of §5.1 is absent."""
        self._write(PREDICTION_TABLE, PREDICTION_COLUMNS, df)

    def substance_predictions(self) -> pd.DataFrame:
        """All per-chemical predictions. Raises TableNotFound before the first write."""
        return self._storage.read_table(SUBSTANCE_PREDICTION_TABLE)

    def write_substances(self, df: pd.DataFrame) -> None:
        """Replace the per-chemical table with `df` (empty for a champion of the sum)."""
        self._write(SUBSTANCE_PREDICTION_TABLE, SUBSTANCE_PREDICTION_COLUMNS, df)

    def _write(self, table: str, columns: tuple[str, ...], df: pd.DataFrame) -> None:
        missing = set(columns) - set(df.columns)
        if missing:
            raise MissingColumns(table, list(missing))
        self._storage.write_table(table, df[list(columns)])
