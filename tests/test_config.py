from pathlib import Path

from upath import UPath

from pfas_trace.config import PROJECT_ROOT, Settings, relative_path


def test_defaults():
    s = Settings()
    assert s.PREDICTION_DATASET == "pfas_trace"
    assert s.MLFLOW_MODEL_NAME == "pfas-trace"
    assert s.MLFLOW_MODEL_ALIAS == "champion"
    assert s.SNAPSHOT_POLL_SECONDS == 60
    assert s.PREDICTOR_POLL_SECONDS == 600
    assert s.GEO_DIR == str(PROJECT_ROOT / "web" / "public" / "geo")


def test_env_override(monkeypatch):
    monkeypatch.setenv("PREDICTION_DATASET", "pfas_trace_dev")
    assert Settings().PREDICTION_DATASET == "pfas_trace_dev"


def test_relative_path_hides_the_checkout_and_keeps_other_paths():
    assert relative_path(PROJECT_ROOT / "data" / "x.parquet") == Path("data/x.parquet")
    assert relative_path(UPath(PROJECT_ROOT / "data")) == Path("data")
    assert relative_path("/elsewhere/data") == "/elsewhere/data"
    assert relative_path("s3://pfas-trace/data") == "s3://pfas-trace/data"
