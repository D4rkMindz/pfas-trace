"""Batch predictor: scores every (location_id, matrix, year) of pfas_features with the champion (§7)."""
from __future__ import annotations

import logging
import time

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from pfas_trace.model.serving import Champion
from pfas_trace.repository.features import FEATURE_TABLE, FacilityTokenRepository, FeatureRepository
from pfas_trace.repository.predictions import PredictionRepository
from pfas_trace.storage.base import TableNotFound, TableStorage

log = logging.getLogger(__name__)
SERVING_TOLERANCE = 1e-4
_KEY = ["location_id", "matrix", "year"]


def score_all(features: pd.DataFrame, tokens: pd.DataFrame, champion: Champion, features_version: str) -> pd.DataFrame:
    """The §5.1 table: one row per unique (location_id, matrix, year) of `features`."""
    frame = features.drop_duplicates(_KEY).reset_index(drop=True)
    out = champion.predict(frame, tokens)
    result = frame[_KEY].astype({"location_id": "int64", "year": "int64"})
    for col in ("prediction", "value", "low", "high", "p_nonzero"):  # NaN p_nonzero (exported graph) stays null
        result[col] = out[col].to_numpy(dtype="float64")
    result["model_version"] = champion.version
    result["features_version"] = features_version
    return result


def run_once(storage: TableStorage, predictions: PredictionRepository, champion: Champion) -> int:
    """Score the current features and replace pfas_predictions; returns the row count."""
    version = storage.version(FEATURE_TABLE)
    features = FeatureRepository(storage).features()
    tokens = FacilityTokenRepository(storage).tokens()
    table = score_all(features, tokens, champion, version)  # scored fully before the write: no partial output
    predictions.write(table)
    log.info("Wrote %d predictions (model %s, features %s)", len(table), champion.version, version)
    return len(table)


def watch_round(storage: TableStorage, predictions: PredictionRepository, name: str, alias: str, load=Champion.load) -> bool:
    """One watch round: score when the features or the alias changed. Never raises; returns True when it wrote."""
    try:
        alias_version = str(MlflowClient().get_model_version_by_alias(name, alias).version)
        try:
            held = predictions.predictions()[["features_version", "model_version"]].iloc[0]
            if held["features_version"] == storage.version(FEATURE_TABLE) and held["model_version"] == alias_version:
                return False
        except (TableNotFound, IndexError):
            pass
        run_once(storage, predictions, load(name, alias))
        return True
    except Exception:
        log.exception("Prediction round failed, retrying next round")
        return False


def watch(poll_seconds: int | None = None) -> None:
    from pfas_trace.config import settings
    from pfas_trace.storage.factory import get_storage

    storage, predictions = get_storage(), PredictionRepository.from_settings()
    while True:
        watch_round(storage, predictions, settings.MLFLOW_MODEL_NAME, settings.MLFLOW_MODEL_ALIAS)
        time.sleep(poll_seconds or settings.PREDICTOR_POLL_SECONDS)


def predict_once() -> int:
    from pfas_trace.config import settings
    from pfas_trace.storage.factory import get_storage

    champion = Champion.load(settings.MLFLOW_MODEL_NAME, settings.MLFLOW_MODEL_ALIAS)
    return run_once(get_storage(), PredictionRepository.from_settings(), champion)


def serving_check(run_id: str, storage: TableStorage | None = None, champion: Champion | None = None) -> float:
    """Max abs difference between the current serving predictions and the run's logged test predictions."""
    from pfas_trace.storage.factory import get_storage

    storage = storage or get_storage()
    champion = champion or Champion.from_run(run_id)  # the run itself: no alias exists yet before the first release
    logged = pd.read_parquet(mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="evaluation/test_predictions.parquet"))
    keys = ["name", "date", "lat", "lon", "matrix"]
    features = FeatureRepository(storage).features()
    # The run may have trained on the other backend: BigQuery has UTC dates and float64, DENG parquet naive and float32.
    naive = lambda s: s.dt.tz_convert(None) if s.dt.tz is not None else s  # noqa: E731
    features["date"], logged["date"] = naive(features["date"]), naive(logged["date"])
    logged = logged.astype({"lat": features["lat"].dtype, "lon": features["lon"].dtype})
    rows = features.merge(logged[keys].drop_duplicates(), on=keys)
    if rows.empty:
        raise ValueError(f"No feature rows match the test rows of run {run_id}")
    out = champion.predict(rows, FacilityTokenRepository(storage).tokens())
    # A key can hold several measurements whose context (programme, compound count) differs, so a row-to-row join
    # would pair them crosswise: compare the mean prediction per key.
    served = rows[keys].assign(y_pred=out["prediction"].to_numpy()).groupby(keys)["y_pred"].mean()
    expected = logged.groupby(keys)["y_pred"].mean().reindex(served.index)
    return float((served - expected).abs().max(skipna=False))


def promote(run_id: str, name: str, alias: str, storage: TableStorage | None = None) -> str:
    """Serving-check the model of `run_id`, register it as `name` and point `alias` at it; returns the version."""
    diff = serving_check(run_id, storage)
    if diff >= SERVING_TOLERANCE:
        raise ValueError(f"Run {run_id} fails the serving check: max abs difference {diff:.3e}")
    client = MlflowClient()
    # Not runs:/<id>/model: training logs the model under the run name, and MLflow 3 keeps it outside the run.
    model_id = client.get_run(run_id).outputs.model_outputs[-1].model_id
    version = mlflow.register_model(f"models:/{model_id}", name).version
    client.set_registered_model_alias(name, alias, version)
    return str(version)
