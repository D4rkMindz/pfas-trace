"""Fake pfas_features data and tiny trained champions for the serving, predictor and API tests."""
import uuid
from unittest import mock

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingRegressor

from pfas_trace.model import preprocessing, training
from pfas_trace.model.cnn import OptimizedCNN, Simple1DCNN
from pfas_trace.model.training import Split, TrainConfig, fit_and_log
from pfas_trace.model.transformer import FacilityTransformer, OptimizedSourceTransformer

SOURCES = ("airport", "plant")
MATRICES = ("Groundwater", "Surface water")
FAMILIES = ("sklearn", "simple_cnn", "source_grid", "source_grid_context", "facility_tokens")
K = 4
SKOPS_TRUSTED = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "functools.partial",
    "sklearn.utils.validation.check_array",
]


def fake_features() -> pd.DataFrame:
    """60 rows: 3 locations x 2 matrices x years 2018-2022, 2 source groups."""
    rng = np.random.default_rng(0)
    rows = [
        {"name": f"station{loc}", "location_id": loc, "lat": 45.0 + loc, "lon": 2.0 + loc, "matrix": matrix,
         "year": year, "date": pd.Timestamp(year=year, month=1 + 6 * (loc % 2), day=1 + loc)}
        for loc in range(3) for matrix in MATRICES for year in range(2018, 2023)
    ] * 2
    frame = pd.DataFrame(rows)
    frame["date"] = frame["date"] + pd.to_timedelta(np.repeat([0, 40], len(frame) // 2), unit="D")
    for source in SOURCES:
        frame[f"{source}_distance_min"] = rng.uniform(0, 150, len(frame))
        for band in ("0_1km", "1_2km", "2_5km", "5_25km", "25_50km"):
            frame[f"{source}_count_{band}"] = rng.integers(0, 5, len(frame)).astype(float)
        frame[f"{source}_density_2km"] = rng.exponential(0.3, len(frame))
    frame["pfas_sum"] = np.where(rng.random(len(frame)) < 0.5, 0.0, np.expm1(rng.random(len(frame)) * 3))
    return frame


def fake_tokens() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = [
        {"location_id": loc, "rank": rank, "source_group": SOURCES[rank % 2], "category": f"c{rank % 2}",
         "type": f"t{rank}", "distance_km": 1.0 + 10 * rank + loc, "bearing_sin": float(np.sin(a)),
         "bearing_cos": float(np.cos(a))}
        for loc in range(3) for rank in range(1, K) for a in [rng.uniform(0, 6)]
    ]
    return pd.DataFrame(rows)


def _split(X, frame) -> Split:
    return Split(X=X.astype(np.float32), y=preprocessing.log_target(frame),
                 matrix=frame["matrix"].to_numpy(), frame=frame)


def _log_exported_model(model, example, name) -> None:
    mlflow.pytorch.log_model(model.to("cpu").eval(), name=name, serialization_format="pt2", input_example=example)


def train_champion(family: str, name: str | None = None, with_matrix: bool = False, pickled: bool = True,
                   signed: bool = True, transformer: bool = False) -> tuple[str, str]:
    """Train and log one tiny model of `family`, register it, set alias `champion`; returns (name, run_id).

    `with_matrix=True` (sklearn only) logs a model whose signature has a `matrix` input.
    `transformer=True` (source_grid_context only) trains an OptimizedSourceTransformer instead of the OptimizedCNN.
    """
    frame, tokens = fake_features(), fake_tokens()
    features = [c for c in frame.columns if c.endswith(tuple(preprocessing.SOURCE_FEATURE_SUFFIXES))]
    sources, grid = preprocessing.source_grid_columns(features)
    fit_df, val_df, test_df = frame, frame.iloc[::3], frame.iloc[1::3]
    config = TrainConfig(max_epochs=1, patience=1, batch_size=32, eval_batch_size=64)
    name = name or f"champion-{uuid.uuid4().hex[:8]}"
    mlflow.set_experiment("serving-tests")

    if family == "sklearn":
        def inputs(df):
            X = df[features]
            return X.assign(matrix=pd.Categorical(df["matrix"], categories=list(MATRICES))) if with_matrix else X
        # With a matrix input, the matrix shifts the target, so the model really splits on it.
        shift = 3.0 * (fit_df["matrix"] == MATRICES[0]).to_numpy() if with_matrix else 0.0
        model = HistGradientBoostingRegressor(max_iter=5, categorical_features="from_dtype").fit(
            inputs(fit_df), preprocessing.log_target(fit_df) + shift)
        pred = model.predict(inputs(test_df))
        y = preprocessing.log_target(test_df)
        with mlflow.start_run() as run:
            mlflow.sklearn.log_model(model, name="model", signature=infer_signature(inputs(test_df), pred) if signed else None,
                                     skops_trusted_types=SKOPS_TRUSTED)
            table = test_df[["name", "date", "lat", "lon", "matrix", "pfas_sum"]].reset_index(drop=True)
            training.log_test_predictions(table.assign(y_true=y, y_pred=pred, residual=pred - y))
        run_id = run.info.run_id
    else:
        matrix_encoder = preprocessing.MatrixEncoder().fit(fit_df["matrix"])
        context = preprocessing.make_context_preprocessor().fit(fit_df[["year"]].astype("float64"))
        if family == "simple_cnn":
            pre = preprocessing.make_simple_preprocessor().fit(fit_df[features])
            def build(df): return pre.transform(df[features])
            model = Simple1DCNN(n_features=len(features), conv_channels=(4,), kernel_size=3)
            preprocessors = {"features": pre}
        elif family in ("source_grid", "source_grid_context"):
            gp = preprocessing.make_source_grid_preprocessor(grid).fit(fit_df[grid])
            use_context = family == "source_grid_context"
            def build(df):
                parts = [gp.transform(df[grid]), matrix_encoder.transform(df["matrix"])]
                if use_context:
                    parts.append(context.transform(df[["year"]].astype("float64")))
                return np.column_stack(parts)
            n_source_features = len(preprocessing.SOURCE_FEATURE_SUFFIXES)
            if transformer and use_context:
                year_edges = sorted(set(context.transform(fit_df[["year"]].astype("float64")).ravel()))
                model = OptimizedSourceTransformer(len(sources), matrix_encoder.n_indices, n_source_features=n_source_features,
                                                   year_edges=year_edges, d_model=8, n_heads=2, n_layers=1,
                                                   ffn_dim=16, hidden_units=(8,))
            else:
                model = OptimizedCNN(len(sources), matrix_encoder.n_indices, n_context=int(use_context),
                                     n_source_features=n_source_features, encoder_channels=(4,), source_embedding_dim=4, matrix_embedding_dim=2,
                                     hidden_units=(8,))
            preprocessors = {"source_grid": gp, "matrix_encoder": matrix_encoder}
            if use_context:
                preprocessors["context"] = context
        elif family == "facility_tokens":
            te = preprocessing.FacilityTokenEncoder(k=K).fit(tokens, fit_df["location_id"])
            def build(df):
                return np.column_stack([te.transform(df["location_id"], tokens), matrix_encoder.transform(df["matrix"]),
                                        context.transform(df[["year"]].astype("float64"))])
            model = FacilityTransformer(matrix_encoder.n_indices, te.n_indices, te.pad_indices, k=K, n_context=1,
                                        d_model=8, n_heads=2, n_layers=1, ffn_dim=16, hidden_units=(8,))
            preprocessors = {"facility_tokens": te, "matrix_encoder": matrix_encoder, "context": context}
        else:
            raise ValueError(family)
        # fit_and_log logs pickle (keeps `outputs`); pickled=False logs an exported graph (forward only), as older runs did.
        with mock.patch.object(training, "_log_model", training._log_model if pickled else _log_exported_model):
            result = fit_and_log(model, _split(build(fit_df), fit_df), _split(build(val_df), val_df),
                                 _split(build(test_df), test_df), config, run_name=family,
                                 preprocessors=preprocessors)
        run_id = result.run_id

    model_id = MlflowClient().get_run(run_id).outputs.model_outputs[-1].model_id  # as Champion.from_run
    mlflow.register_model(f"models:/{model_id}", name)
    MlflowClient().set_registered_model_alias(name, "champion", "1")
    return name, run_id
