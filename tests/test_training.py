"""Tests for the MLflow tags `fit_and_log` sets, on a sqlite tracking store in tmp_path."""
import mlflow
import numpy as np
import pandas as pd
import pytest
import torch

from pfas_trace.model import training
from pfas_trace.model.cnn import OptimizedCNN
from pfas_trace.model.training import Split, TrainConfig, fit_and_log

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
