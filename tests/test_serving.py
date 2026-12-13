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


def test_sklearn_with_matrix_input_predicts_by_matrix_name():
    name, run_id = train_champion("sklearn", with_matrix=True)
    logged = pd.read_parquet(mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="evaluation/test_predictions.parquet"))
    keys = ["name", "date", "lat", "lon", "matrix"]
    rows = fake_features().merge(logged[[*keys, "y_pred"]], on=keys)
    # Plain strings, as the API and pfas_features give them; the model was fitted on a Categorical.
    out = Champion.load(name, "champion").predict(rows.astype({"matrix": str}), fake_tokens())
    np.testing.assert_allclose(out["prediction"], rows["y_pred"], atol=1e-9)
    by_matrix = out["prediction"].groupby(rows["matrix"]).mean()
    assert by_matrix["Groundwater"] - by_matrix["Surface water"] > 1  # the matrix was used, not read as missing


def test_sklearn_with_context_columns_serves_its_logged_predictions():
    name, run_id = train_champion("sklearn", with_matrix=True,
                                  context_columns=["year", "month", "n_substances", "dataset_name"])
    logged = pd.read_parquet(mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="evaluation/test_predictions.parquet"))
    keys = ["name", "date", "lat", "lon", "matrix"]
    rows = fake_features().merge(logged[[*keys, "y_pred"]], on=keys)
    out = Champion.load(name, "champion").predict(rows, fake_tokens())
    np.testing.assert_allclose(out["prediction"], rows["y_pred"], atol=1e-9)


def test_sklearn_without_signature_is_unsupported():
    name, _ = train_champion("sklearn", signed=False)
    with pytest.raises(UnsupportedChampion, match="signature"):
        Champion.load(name, "champion")


def test_exported_graph_model_predicts_without_extras():
    name, run_id = train_champion("source_grid_context", pickled=False)
    out = Champion.load(name, "champion").predict(fake_features(), fake_tokens())
    assert out["prediction"].notna().all() and out["p_nonzero"].isna().all()


def test_source_transformer_champion_has_no_facility_attention():
    name, run_id = train_champion("source_grid_context", transformer=True)
    champion = Champion.load(name, "champion")
    logged = pd.read_parquet(mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="evaluation/test_predictions.parquet"))
    test_rows = fake_features().merge(logged[["name", "date", "lat", "lon", "matrix", "y_pred"]],
                                      on=["name", "date", "lat", "lon", "matrix"])
    out = champion.predict(test_rows, fake_tokens())
    np.testing.assert_allclose(out["prediction"], test_rows["y_pred"], atol=1e-4)
    assert "attention" not in out


@pytest.mark.parametrize("family", ["source_grid_context", "simple_cnn"])
def test_champion_with_all_context_columns_rebuilds_its_training_inputs(family):
    columns = ["year", "month", "n_substances", "dataset_name"]
    name, run_id = train_champion(family, context_columns=columns)
    champion = Champion.load(name, "champion")
    assert champion.family == family
    assert list(champion.preprocessors["context"].feature_names_in_) == columns
    logged = pd.read_parquet(mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="evaluation/test_predictions.parquet"))
    test_rows = fake_features().merge(logged[["name", "date", "lat", "lon", "matrix", "y_pred"]],
                                      on=["name", "date", "lat", "lon", "matrix"])
    out = champion.predict(test_rows, fake_tokens())
    np.testing.assert_allclose(out["prediction"], test_rows["y_pred"], atol=1e-4)


@pytest.mark.parametrize("family", ["sklearn", "source_grid"])
def test_per_chemical_champion_serves_its_logged_sum_label_and_chemicals(family):
    name, run_id = train_champion(family, chemicals=True)
    champion = Champion.load(name, "champion")
    keys = ["name", "date", "lat", "lon", "matrix"]
    logged = pd.read_parquet(mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="evaluation/test_predictions.parquet"))
    frame = fake_features().merge(logged[[*keys, "y_pred", "p_present", "present"]], on=keys)

    outputs = champion.outputs(frame, fake_tokens())
    out = champion.predict(frame, fake_tokens(), outputs)
    table = champion.chemical_predictions(outputs)

    np.testing.assert_allclose(out["prediction"], frame["y_pred"], atol=1e-4)
    np.testing.assert_allclose(out["p_present"], frame["p_present"], atol=1e-4)
    assert (out["present"] == frame["present"]).all()
    assert len(table) == 2 * len(frame)
    assert table["substance"].tolist()[:2] == ["PFOA", "PFOS"] and table["row"].tolist()[:4] == [0, 0, 1, 1]
    assert table[["p_detected", "p_analysed"]].stack().between(0, 1).all() and (table["value"] >= 0).all()
