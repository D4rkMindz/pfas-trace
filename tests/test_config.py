from pfas_trace.config import PROJECT_ROOT, Settings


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
