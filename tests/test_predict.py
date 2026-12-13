"""Batch predictor against tiny champions in sqlite MLflow and parquet storage."""
import pandas as pd
import pytest

from helpers import fake_features, fake_tokens, train_champion
from pfas_trace import predict
from pfas_trace.model import Champion
from pfas_trace.repository.features import FACILITY_TOKENS_TABLE, FEATURE_TABLE
from pfas_trace.repository.predictions import PREDICTION_COLUMNS, SUBSTANCE_PREDICTION_COLUMNS, PredictionRepository
from pfas_trace.storage.factory import get_storage


@pytest.fixture(scope="module")
def trained():
    return train_champion("facility_tokens")


@pytest.fixture
def env(trained, tmp_path, monkeypatch):
    from pfas_trace.config import settings
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path))
    storage = get_storage("parquet")
    storage.write_table(FEATURE_TABLE, fake_features())
    storage.write_table(FACILITY_TOKENS_TABLE, fake_tokens())
    return storage, PredictionRepository(storage), trained


def test_score_all(trained):
    champion = Champion.load(trained[0], "champion")
    out = predict.score_all(fake_features(), fake_tokens(), champion, "v1")
    assert len(out) == 3 * 2 * 5
    assert set(PREDICTION_COLUMNS) <= set(out.columns)
    assert out["year"].dtype == "int64" and not out.duplicated(["location_id", "matrix", "year"]).any()
    assert (out["features_version"] == "v1").all() and (out["model_version"] == "1").all()


def test_watch_skips_when_versions_match_and_failure_keeps_table(env):
    storage, repo, (name, _) = env
    assert predict.watch_round(storage, repo, name, "champion") is True
    before = repo.predictions()
    assert predict.watch_round(storage, repo, name, "champion") is False

    storage.write_table(FEATURE_TABLE, fake_features())  # new version
    def boom(*a):
        raise RuntimeError("x")
    assert predict.watch_round(storage, repo, name, "champion", load=boom) is False
    pd.testing.assert_frame_equal(repo.predictions(), before)


@pytest.mark.parametrize("family, chemicals", [("sklearn", False), ("facility_tokens", False), ("sklearn", True),
                                               ("source_grid", True)])
def test_serving_check(family, chemicals, env):
    storage, _, _ = env
    name, run_id = train_champion(family, chemicals=chemicals)
    champion = Champion.load(name, "champion")
    assert predict.serving_check(run_id, storage=storage, champion=champion) < predict.SERVING_TOLERANCE


def test_serving_check_across_backend_dtypes(env):
    storage, _, (name, run_id) = env
    served = fake_features()  # the run logged naive dates and float64; serve UTC dates and float32
    served["date"] = served["date"].dt.tz_localize("UTC")
    storage.write_table(FEATURE_TABLE, served.astype({"lat": "float32", "lon": "float32"}))
    assert predict.serving_check(run_id, storage=storage, champion=Champion.load(name, "champion")) < predict.SERVING_TOLERANCE


def test_serving_check_with_two_measurements_of_one_key(env):
    import mlflow
    from pfas_trace.model.training import log_test_predictions
    storage, _, _ = env
    name, run_id = train_champion("source_grid_context", context_columns=["year", "month", "n_substances", "dataset_name"])
    champion = Champion.load(name, "champion")
    keys = ["name", "date", "lat", "lon", "matrix"]
    logged = pd.read_parquet(mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="evaluation/test_predictions.parquet"))
    test_rows = fake_features().merge(logged[keys], on=keys)
    # the same station, day and matrix measured again by another programme with another compound count
    twin = test_rows.iloc[[0]].assign(n_substances=pd.array([99], dtype="Int16"), dataset_name="other")
    both = pd.concat([test_rows, twin], ignore_index=True)
    pred = champion.predict(both, fake_tokens())["prediction"].to_numpy()
    assert abs(pred[0] - pred[-1]) > predict.SERVING_TOLERANCE  # the twin really gets another prediction
    storage.write_table(FEATURE_TABLE, pd.concat([fake_features(), twin], ignore_index=True))
    with mlflow.start_run(run_id=run_id):
        log_test_predictions(both[keys].assign(y_pred=pred))
    assert predict.serving_check(run_id, storage=storage, champion=champion) < predict.SERVING_TOLERANCE


def test_serving_check_of_unregistered_run(env):
    import mlflow
    storage, _, _ = env
    name, run_id = train_champion("source_grid_context")
    client = mlflow.MlflowClient()
    client.delete_registered_model_alias(name, "champion")
    client.delete_registered_model(name)
    assert predict.serving_check(run_id, storage=storage) < predict.SERVING_TOLERANCE


def test_promote_registers_the_run_model_and_moves_the_alias(env):
    storage, _, _ = env
    name, run_id = train_champion("source_grid_context")
    version = predict.promote(run_id, name, "champion", storage=storage)
    assert version == "2"
    assert Champion.load(name, "champion").run_id == run_id


def test_a_per_chemical_champion_scores_its_label_and_every_chemical_per_key():
    name, _ = train_champion("source_grid", chemicals=True)
    champion = Champion.load(name, "champion")

    table, chemicals = predict.score_with_chemicals(fake_features(), fake_tokens(), champion, "v1")

    assert table["present"].notna().all() and table["p_present"].between(0, 1).all()
    assert list(chemicals.columns) == list(SUBSTANCE_PREDICTION_COLUMNS)
    per_key = chemicals.astype({"matrix": str}).groupby(["location_id", "matrix", "year"])["substance"].apply(list)
    assert len(per_key) == len(table) and per_key.map(lambda names: sorted(names) == ["PFOA", "PFOS"]).all()
    assert (chemicals["features_version"] == "v1").all() and (chemicals["model_version"] == "1").all()


def test_a_repeated_version_is_one_category_and_null_without_a_version():
    assert predict._repeated("1", 3).tolist() == ["1", "1", "1"]
    assert predict._repeated(None, 2).isna().all()


def test_run_once_writes_both_tables_and_an_empty_chemical_table_for_a_champion_of_the_sum(env):
    storage, repo, (name, _) = env

    predict.run_once(storage, repo, Champion.load(name, "champion"))

    assert repo.predictions()["present"].isna().all()
    chemicals = repo.substance_predictions()
    assert chemicals.empty and list(chemicals.columns) == list(SUBSTANCE_PREDICTION_COLUMNS)
