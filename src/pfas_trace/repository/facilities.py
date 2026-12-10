"""Facility table (`pfas_facilities`), read only."""
from __future__ import annotations

from typing import Literal

import pandas as pd

from pfas_trace.storage.base import TableStorage

FACILITY_TABLE = "pfas_facilities"


class FacilityRepository:
    def __init__(self, storage: TableStorage):
        self._storage = storage

    @classmethod
    def from_settings(cls, backend: Literal["parquet", "bigquery"] | None = None) -> FacilityRepository:
        """Build the repository on `backend` ("parquet" or "bigquery"), or on FEATURE_STORAGE."""
        from pfas_trace.storage.factory import get_storage

        return cls(get_storage(backend))

    def facilities(self) -> pd.DataFrame:
        """All facilities. Raises TableNotFound when the table does not exist."""
        return self._storage.read_table(FACILITY_TABLE)
