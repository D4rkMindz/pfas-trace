"""Tests for the MLflow tags `fit_and_log` sets, on a sqlite tracking store in tmp_path."""
import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
import torch

from pfas_trace.model import training
from pfas_trace.model.cnn import OptimizedCNN
from pfas_trace.model.training import Split, TrainConfig, fit_and_log
from pfas_trace.model.transformer import SourceTransformer

N_SOURCES = 2
N_MATRICES = 2


def _split(n: int, seed: int) -> Split:
    rng = np.random.default_rng(seed)
    grid = rng.normal(size=(n, N_SOURCES * 4))
    matrix_index = rng.integers(0, N_MATRICES, size=(n, 1))
    X = np.hstack([grid, matrix_index]).astype(np.float32)
    y = np.where(rng.random(n) < 0.5, 0.0, rng.random(n) * 3).astype(np.float32)
    matrix = np.where(matrix_index[:, 0] == 0, "Groundwater", "Surface water")
    frame = pd.DataFrame({
        "name": [f"s{i}" for i in range(n)],
        "matrix": matrix,
        "pfas_sum": np.expm1(y),
    })
    return Split(X=X, y=y, matrix=matrix, frame=frame)


@pytest.fixture
def mlflow_experiment(tmp_path, monkeypatch):
    """Point MLflow at a sqlite store and an artifact folder in tmp_path; train on CPU."""
    monkeypatch.setattr(training, "pick_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(training, "_log_model", lambda model, example, name: None)
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment_id = mlflow.create_experiment("tests", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=experiment_id)
    yield
    if mlflow.active_run() is not None:
        mlflow.end_run()
    mlflow.set_tracking_uri(previous_uri)


@pytest.mark.parametrize(
    ("tags", "expected_family"),
    [(None, "cnn"), ({"model_family": "transformer"}, "transformer")],
    ids=["default", "override"],
)
def test_fit_and_log_sets_model_family_tag(mlflow_experiment, tags, expected_family):
    model = OptimizedCNN(N_SOURCES, N_MATRICES, encoder_channels=(4,), hidden_units=(8,))
    config = TrainConfig(max_epochs=1, patience=1, batch_size=8, eval_batch_size=64)

    result = fit_and_log(
        model, _split(16, 0), _split(8, 1), _split(8, 2), config, run_name="tag-test", tags=tags,
    )

    run = mlflow.get_run(result.run_id)
    assert run.data.tags["model_family"] == expected_family


def _tiny_fit(config, fit=None):
    model = OptimizedCNN(N_SOURCES, N_MATRICES, encoder_channels=(4,), hidden_units=(8,))
    return fit_and_log(model, fit or _split(16, 0), _split(8, 1), _split(8, 2), config, run_name="refit-test")


def test_refit_on_val_trains_on_fit_and_val_rows(mlflow_experiment):
    config = TrainConfig(max_epochs=3, patience=3, batch_size=8, eval_batch_size=64, refit_on_val=True)

    result = _tiny_fit(config)

    assert result.metrics["refit_epochs"] == result.metrics["best_epoch"]
    assert "best_fit_rmse" in result.metrics and "fit_gap" in result.metrics
    assert mlflow.get_run(result.run_id).data.params["n_refit_rows"] == "24"


def test_refit_schedule_spans_best_epoch(mlflow_experiment, monkeypatch):
    total_steps = []
    one_cycle = torch.optim.lr_scheduler.OneCycleLR

    def recording_one_cycle(optimizer, **kwargs):
        total_steps.append(kwargs["total_steps"])
        return one_cycle(optimizer, **kwargs)

    monkeypatch.setattr(torch.optim.lr_scheduler, "OneCycleLR", recording_one_cycle)
    # learning_rate=0 keeps the weights, so epoch 1 stays the best epoch.
    model = SourceTransformer(N_SOURCES, N_MATRICES, n_source_features=4, n_context=0, d_model=8, n_heads=2,
                              n_layers=1, ffn_dim=16, hidden_units=(8,))
    config = TrainConfig(max_epochs=5, patience=1, batch_size=8, eval_batch_size=64, learning_rate=0.0,
                         scheduler="onecycle", refit_on_val=True)

    result = fit_and_log(model, _split(16, 0), _split(8, 1), _split(8, 2), config, run_name="refit-schedule-test")

    assert result.metrics["best_epoch"] == 1
    # stage 1: 5 epochs of 2 batches (16 fit rows); stage 2: 1 epoch of 3 batches (24 fit + val rows)
    assert total_steps == [10, 3]


def test_refit_on_val_rejects_sample_weights(mlflow_experiment):
    fit = _split(16, 0)
    fit.weight = np.ones(16, dtype=np.float32)
    config = TrainConfig(max_epochs=1, patience=1, batch_size=8, refit_on_val=True)

    with pytest.raises(ValueError):
        _tiny_fit(config, fit)


def test_fit_gap_without_refit(mlflow_experiment):
    config = TrainConfig(max_epochs=1, patience=1, batch_size=8, eval_batch_size=64)

    metrics = _tiny_fit(config).metrics

    assert metrics["fit_gap"] == pytest.approx(metrics["best_val_rmse"] - metrics["best_fit_rmse"])
    assert "refit_epochs" not in metrics


@pytest.mark.parametrize(("min_epochs", "expected_epochs"), [(0, 2), (4, 4)])
def test_min_epochs_delays_early_stopping(mlflow_experiment, min_epochs, expected_epochs):
    # learning_rate=0 keeps the weights, so the validation RMSE never improves after epoch 1.
    model = SourceTransformer(N_SOURCES, N_MATRICES, n_source_features=4, n_context=0, d_model=8, n_heads=2,
                              n_layers=1, ffn_dim=16, hidden_units=(8,))
    config = TrainConfig(max_epochs=6, patience=1, min_epochs=min_epochs, batch_size=8, eval_batch_size=64,
                         learning_rate=0.0)

    result = fit_and_log(model, _split(16, 0), _split(8, 1), _split(8, 2), config, run_name="min-epochs-test")

    assert result.metrics["epochs_trained"] == expected_epochs


def _chemical_split(n: int, seed: int) -> Split:
    """`_split` with three chemicals (the last one never analysed) and every tenth panel unknown."""
    split = _split(n, seed)
    values = np.column_stack([split.y, np.zeros(n), np.full(n, np.nan)]).astype(np.float32)
    values[::10] = np.nan
    split.y_chemicals = values
    split.frame["year"] = 2020
    return split


def test_per_chemical_model_logs_its_label_own_panel_rmse_and_chemical_table(mlflow_experiment):
    model = OptimizedCNN(N_SOURCES, N_MATRICES, encoder_channels=(4,), hidden_units=(8,), chemicals=("A", "B", "C"))
    config = TrainConfig(max_epochs=2, patience=2, batch_size=32, eval_batch_size=64, refit_on_val=True)

    result = fit_and_log(
        model, _chemical_split(120, 0), _chemical_split(200, 1), _chemical_split(60, 2), config, run_name="chemicals",
    )

    assert {"own_panel_rmse", "green_ok", "pfas_ok", "label_ok", "val_label_ok", "green_auc"} <= set(result.metrics)
    assert "val_own_panel_rmse" in result.history
    assert {"y_pred_own", "p_present", "present"} <= set(result.predictions)
    assert result.predictions["y_pred_own"].isna().sum() == 6  # the unknown panels
    artifacts = mlflow.artifacts.download_artifacts(run_id=result.run_id)
    table = pd.read_csv(f"{artifacts}/evaluation/test_per_chemical.csv")
    assert table["chemical"].tolist() == ["A", "B", "C"]
    decision = joblib.load(f"{artifacts}/decision/green.joblib")
    assert decision.matrices == ["Groundwater", "Surface water"]
