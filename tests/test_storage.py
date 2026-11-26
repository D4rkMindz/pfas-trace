"""Tests for table versions and writes on parquet and BigQuery (fake client, no network)."""
from datetime import datetime, timezone

import pandas as pd
import pytest
from upath import UPath

from pfas_trace.repository import FacilityRepository, PredictionRepository
from pfas_trace.repository.predictions import PREDICTION_COLUMNS
from pfas_trace.storage.base import MissingColumns, TableNotFound
from pfas_trace.storage.bigquery import BigQueryStorage
from pfas_trace.storage.parquet import ParquetStorage


def _predictions() -> pd.DataFrame:
    return pd.DataFrame({c: [1.0, 2.0] for c in PREDICTION_COLUMNS})


@pytest.fixture
def storage(tmp_path) -> ParquetStorage:
    return ParquetStorage({
        "pfas_predictions": UPath(tmp_path / "predictions.parquet"),
        "pfas_facilities": UPath(tmp_path / "facilities.parquet"),
    })


def test_parquet_round_trip_and_version_changes(storage):
    df = pd.DataFrame({"a": [1, 2]})
    storage.write_table("pfas_facilities", df)
    first = storage.version("pfas_facilities")
    pd.testing.assert_frame_equal(storage.read_table("pfas_facilities"), df)
    storage.write_table("pfas_facilities", df)
    assert storage.version("pfas_facilities") != first


def test_parquet_missing_table_errors(storage):
    with pytest.raises(TableNotFound):
        storage.version("pfas_predictions")


def test_repositories_on_parquet(storage):
    storage.write_table("pfas_facilities", pd.DataFrame({"a": [1]}))
    assert len(FacilityRepository(storage).facilities()) == 1

    repository = PredictionRepository(storage)
    with pytest.raises(MissingColumns):
        repository.write(_predictions().drop(columns=["low"]))
    repository.write(_predictions())
    assert list(repository.predictions().columns) == list(PREDICTION_COLUMNS)
    assert repository.version()


class _Job:
    def result(self):
        return None


class _FakeClient:
    def __init__(self):
        self.loads = []

    def get_table(self, table_id):
        return type("T", (), {"modified": datetime(2026, 1, 1, tzinfo=timezone.utc)})()

    def load_table_from_dataframe(self, df, table_id, job_config):
        self.loads.append((table_id, job_config))
        return _Job()


def test_bigquery_version_and_write_table():
    client = _FakeClient()
    bq = BigQueryStorage("proj", "ds", client=client)
    assert bq.version("t") == str(int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000))
    bq.write_table("t", pd.DataFrame({"a": [1]}))
    table_id, config = client.loads[0]
    assert table_id == "proj.ds.t"
    assert config.write_disposition == "WRITE_TRUNCATE"
