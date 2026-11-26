"""Shared test setup: isolates `pfas_trace.config` from `.env`, MLflow servers and the real data folder.

`pfas_trace.config` builds `Settings()` at import. Environment variables override `.env`, so this
module points MLFLOW_TRACKING_URI at a throwaway sqlite file and DATA_DIR at a temporary folder
before any test module imports `pfas_trace`.
"""
import os
import tempfile
from pathlib import Path

import pytest
import torch

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="pfas_trace_tests_"))
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{_TEST_ROOT / 'mlflow.db'}"
os.environ["DATA_DIR"] = str(_TEST_ROOT / "data")
os.environ["FEATURE_STORAGE"] = "parquet"
os.environ["BIGQUERY_CACHE"] = "false"


@pytest.fixture(autouse=True)
def _seed() -> None:
    """Seed torch before every test so random model weights are reproducible."""
    torch.manual_seed(0)

