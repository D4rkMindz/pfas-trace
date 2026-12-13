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
from pfas_trace.repository.predictions import SUBSTANCE_PREDICTION_COLUMNS, PredictionRepository
from pfas_trace.storage.base import TableNotFound, TableStorage

log = logging.getLogger(__name__)
SERVING_TOLERANCE = 1e-4
_KEY = ["location_id", "matrix", "year"]


def score_all(features: pd.DataFrame, tokens: pd.DataFrame, champion: Champion, features_version: str) -> pd.DataFrame:
    """The §5.1 table: one row per unique (location_id, matrix, year) of `features`."""
    return score_with_chemicals(features, tokens, champion, features_version)[0]


def score_with_chemicals(
    features: pd.DataFrame, tokens: pd.DataFrame, champion: Champion, features_version: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The §5.1 table and the per-chemical table (one row per key and chemical; empty for a champion of the sum)."""
    frame = features.drop_duplicates(_KEY).reset_index(drop=True)
    outputs = champion.outputs(frame, tokens)
    out = champion.predict(frame, tokens, outputs)
    keys = frame[_KEY].astype({"location_id": "int64", "year": "int64"})
    result = keys.copy()
    # NaN p_nonzero (exported graph) and p_present (no green label) stay null.
    for col in ("prediction", "value", "low", "high", "p_nonzero", "p_present"):
        result[col] = out[col].to_numpy(dtype="float64") if col in out else np.nan
    result["present"] = out["present"].astype("boolean") if "present" in out else pd.array([pd.NA] * len(out), "boolean")
    result["model_version"] = champion.version
    result["features_version"] = features_version

    chemicals = champion.chemical_predictions(outputs)
    if chemicals is None:
        return result, _no_chemicals()
    # The key columns repeated per chemical; the matrix as a category, so 25 million rows stay small.
    rows = chemicals.pop("row").to_numpy()
    chemical_keys = keys.astype({"matrix": "category"}).iloc[rows].reset_index(drop=True)
    chemicals = pd.concat([chemical_keys, chemicals], axis=1)
    chemicals["model_version"] = _repeated(champion.version, len(chemicals))
    chemicals["features_version"] = _repeated(features_version, len(chemicals))
    return result, chemicals


def _repeated(value: str | None, n: int) -> pd.Categorical:
    """`value` in `n` rows (null for None), built from codes: a list of 27 million strings took 1.2 GB more."""
    categories = [] if value is None else [value]
    return pd.Categorical.from_codes(np.full(n, len(categories) - 1, dtype=np.int8), categories=categories)


def _no_chemicals() -> pd.DataFrame:
    """The per-chemical table of a champion of the sum: empty, with the column types of a full one (BigQuery cannot
    load a column without a type)."""
    types = dict(zip(SUBSTANCE_PREDICTION_COLUMNS, (
        "int64", "string", "int64", "string", "float32", "float32", "float32", "string", "string")))
    return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in types.items()})


def run_once(storage: TableStorage, predictions: PredictionRepository, champion: Champion) -> int:
    """Score the current features and replace pfas_predictions and pfas_substance_predictions; returns the row count
    of pfas_predictions."""
    version = storage.version(FEATURE_TABLE)
    # One row per key right away: the 730k measurements would stay in memory for the whole scoring (0.9 GB).
    features = FeatureRepository(storage).features().drop_duplicates(_KEY)
    tokens = FacilityTokenRepository(storage).tokens()
    # Scored fully before the writes: no partial output.
    table, chemicals = score_with_chemicals(features, tokens, champion, version)
    predictions.write(table)
    predictions.write_substances(chemicals)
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
