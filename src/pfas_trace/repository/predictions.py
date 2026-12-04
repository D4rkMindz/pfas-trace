"""Model predictions (`pfas_predictions`), written by the predictor and read by the API."""
from __future__ import annotations

from typing import Literal

import pandas as pd

from pfas_trace.storage.base import MissingColumns, TableStorage

PREDICTION_TABLE = "pfas_predictions"
PREDICTION_COLUMNS = (
    "location_id", "matrix", "year", "prediction", "value", "low", "high",
    "p_nonzero", "model_version", "features_version",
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
        missing = set(PREDICTION_COLUMNS) - set(df.columns)
        if missing:
            raise MissingColumns(PREDICTION_TABLE, list(missing))
        self._storage.write_table(PREDICTION_TABLE, df[list(PREDICTION_COLUMNS)])
