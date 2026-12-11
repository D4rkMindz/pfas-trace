"""Champion loading and family-aware inputs against tiny models logged to the sqlite MLflow of conftest.py."""
import mlflow
import numpy as np
import pandas as pd
import pytest

from pfas_trace.model import Champion, UnsupportedChampion
from helpers import FAMILIES, fake_features, fake_tokens, train_champion


@pytest.fixture(scope="module", params=FAMILIES)
def trained(request):
    name, run_id = train_champion(request.param)
    return request.param, name, run_id


def test_predict_reproduces_logged_test_predictions(trained):
    family, name, run_id = trained
    champion = Champion.load(name, "champion")
    assert champion.family == family
    assert champion.version == "1" and champion.run_id == run_id

    logged = pd.read_parquet(mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="evaluation/test_predictions.parquet"))
    frame, tokens = fake_features(), fake_tokens()
    test_rows = frame.merge(logged[["name", "date", "lat", "lon", "matrix", "y_pred"]],
                            on=["name", "date", "lat", "lon", "matrix"])
    assert len(test_rows) == len(logged)

    out = champion.predict(test_rows, tokens)
    np.testing.assert_allclose(out["prediction"], test_rows["y_pred"], atol=1e-4)
    assert (out["low"] <= out["high"]).all() and (out["low"] >= 0).all()
    assert ("attention" in out) == (family == "facility_tokens")
    assert out.index.equals(test_rows.index)


def test_sklearn_with_matrix_input_is_unsupported():
    name, _ = train_champion("sklearn", with_matrix=True)
    with pytest.raises(UnsupportedChampion):
        Champion.load(name, "champion")


def test_sklearn_without_signature_is_unsupported():
    name, _ = train_champion("sklearn", signed=False)
    with pytest.raises(UnsupportedChampion, match="signature"):
        Champion.load(name, "champion")


def test_exported_graph_model_predicts_without_extras():
    name, run_id = train_champion("source_grid_context", pickled=False)
    out = Champion.load(name, "champion").predict(fake_features(), fake_tokens())
    assert out["prediction"].notna().all() and out["p_nonzero"].isna().all()
