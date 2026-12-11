"""Tests for batched model outputs, permutation importance and attention summaries."""
import numpy as np
import pandas as pd
import pytest
import torch

from pfas_trace.model.analysis import attention_share, model_outputs, paired_station_bootstrap, permutation_importance
from pfas_trace.model.cnn import OptimizedCNN, RegressionCNN


class FirstColumn(RegressionCNN):
    """Predicts column 0 as is, so every other column has no influence on the prediction."""

    def outputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"prediction": x[:, 0]}


def _rows(n: int = 64, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3)).astype(np.float32)
    return X, X[:, 0].copy()


# --- model_outputs ----------------------------------------------------------------------------------

def _optimized_inputs(n: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    grid = rng.normal(size=(n, 3 * 4))
    matrix = rng.integers(0, 2, size=(n, 1))
    return np.hstack([grid, matrix]).astype(np.float32)


def test_model_outputs_returns_every_output_as_numpy():
    model = OptimizedCNN(3, 2, encoder_channels=(4,), hidden_units=(8,))
    out = model_outputs(model, _optimized_inputs(10))
    assert set(out) == {"prediction", "logit", "level", "p_nonzero"}
    for value in out.values():
        assert isinstance(value, np.ndarray)
        assert value.shape == (10,)


def test_model_outputs_restricts_to_keys():
    model = OptimizedCNN(3, 2, encoder_channels=(4,), hidden_units=(8,))
    out = model_outputs(model, _optimized_inputs(10), keys=["prediction", "p_nonzero"])
    assert set(out) == {"prediction", "p_nonzero"}


@pytest.mark.parametrize("batch_size", [1, 3, 7, 100])
def test_model_outputs_does_not_depend_on_batch_size(batch_size):
    model = OptimizedCNN(3, 2, encoder_channels=(4,), hidden_units=(8,))
    X = _optimized_inputs(10)
    reference = model_outputs(model, X, batch_size=8192)
    batched = model_outputs(model, X, batch_size=batch_size)
    for key, value in reference.items():
        np.testing.assert_allclose(batched[key], value, rtol=1e-5, atol=1e-6, err_msg=key)


def test_model_outputs_of_a_parameterless_model():
    X, _ = _rows(5)
    out = model_outputs(FirstColumn(), X, batch_size=2)
    np.testing.assert_array_equal(out["prediction"], X[:, 0])


# --- permutation_importance -------------------------------------------------------------------------

GROUPS = {"ignored": [1, 2], "used": [0]}


def test_permutation_importance_columns_and_order():
    X, y = _rows()
    result = permutation_importance(FirstColumn(), X, y, GROUPS)
    assert list(result.columns) == ["group", "rmse_increase", "std"]
    assert len(result) == len(GROUPS)
    assert set(result["group"]) == set(GROUPS)
    assert result["rmse_increase"].is_monotonic_decreasing
    assert result["group"].iloc[0] == "used"


def test_permutation_importance_of_ignored_columns_is_zero():
    X, y = _rows()
    result = permutation_importance(FirstColumn(), X, y, GROUPS).set_index("group")
    assert result.loc["ignored", "rmse_increase"] == pytest.approx(0.0, abs=1e-6)
    assert result.loc["ignored", "std"] == pytest.approx(0.0, abs=1e-6)
    assert result.loc["used", "rmse_increase"] > 0.5


def test_permutation_importance_matches_a_manual_shuffle():
    X, y = _rows()
    result = permutation_importance(FirstColumn(), X, y, {"used": [0]}, n_repeats=1, seed=7)
    # Baseline RMSE is 0, so the increase is the RMSE of the shuffled column against the original.
    permutation = np.random.default_rng(7).permutation(len(X))
    expected = np.sqrt(np.mean((X[permutation, 0] - y) ** 2))
    assert result.loc[0, "rmse_increase"] == pytest.approx(expected, rel=1e-5)
    assert result.loc[0, "std"] == 0.0


def test_permutation_importance_is_deterministic_for_a_seed():
    X, y = _rows()
    first = permutation_importance(FirstColumn(), X, y, GROUPS, n_repeats=3, seed=3)
    second = permutation_importance(FirstColumn(), X, y, GROUPS, n_repeats=3, seed=3)
    pd.testing.assert_frame_equal(first, second)


def test_permutation_importance_leaves_the_input_unchanged():
    X, y = _rows()
    original = X.copy()
    permutation_importance(FirstColumn(), X, y, GROUPS)
    np.testing.assert_array_equal(X, original)


# --- attention_share --------------------------------------------------------------------------------

ATTENTION = np.array([
    [0.5, 0.2, 0.1, 0.0],
    [0.1, 0.3, 0.4, 0.1],
])


def test_attention_share_with_shared_labels():
    labels = np.array(["a", "b", "a", "c"])
    result = attention_share(ATTENTION, labels)

    assert list(result.columns) == ["share", "per_token", "tokens"]
    assert list(result.index) == ["a", "b", "c"]  # sorted by share, descending
    assert result.loc["a", "share"] == pytest.approx(((0.5 + 0.1) + (0.1 + 0.4)) / 2)
    assert result.loc["b", "share"] == pytest.approx((0.2 + 0.3) / 2)
    assert result.loc["c", "share"] == pytest.approx((0.0 + 0.1) / 2)
    assert result.loc["a", "per_token"] == pytest.approx((0.5 + 0.1 + 0.1 + 0.4) / 4)
    assert result.loc["c", "per_token"] == pytest.approx(0.05)
    assert result.loc["a", "tokens"] == 4
    assert result.loc["b", "tokens"] == 2
    assert result.loc["c", "tokens"] == 2


def test_attention_share_with_per_row_labels_and_mask():
    labels = np.array([
        ["x", "y", "y", "x"],
        ["y", "y", "x", "x"],
    ])
    mask = np.array([
        [True, True, False, False],
        [True, True, True, False],
    ])
    result = attention_share(ATTENTION, labels, mask)

    assert result.loc["y", "share"] == pytest.approx((0.2 + (0.1 + 0.3)) / 2)
    assert result.loc["x", "share"] == pytest.approx((0.5 + 0.4) / 2)
    assert result.loc["y", "per_token"] == pytest.approx((0.2 + 0.1 + 0.3) / 3)
    assert result.loc["x", "per_token"] == pytest.approx((0.5 + 0.4) / 2)
    assert result.loc["y", "tokens"] == 3
    assert result.loc["x", "tokens"] == 2
    assert list(result.index) == ["x", "y"]


def test_attention_share_excludes_masked_tokens_even_with_high_attention():
    labels = np.array(["a", "b", "c", "d"])
    attention = np.array([[0.1, 0.2, 0.0, 0.7]])
    mask = np.array([[True, True, True, False]])
    result = attention_share(attention, labels, mask)
    assert "d" not in result.index
    assert result.index[0] == "b"


# --- paired_station_bootstrap -----------------------------------------------------------------------

STATIONS = np.repeat(["a", "b", "c", "d"], [1, 2, 3, 4])


def test_paired_station_bootstrap_of_a_constant_improvement():
    y = np.arange(10.0)
    result = paired_station_bootstrap(y, y, y + 1.0, STATIONS, n_boot=50)
    assert list(result.columns) == ["rmse", "mae"] and len(result) == 50
    np.testing.assert_allclose(result["rmse"], -1.0)  # every resample: RMSE 0 against RMSE 1
    np.testing.assert_allclose(result["mae"], -1.0)


def test_paired_station_bootstrap_resamples_whole_stations():
    y = np.zeros(10)
    # The prediction misses only at station "d" (4 rows), the reference nowhere.
    prediction = np.where(STATIONS == "d", 2.0, 0.0)
    result = paired_station_bootstrap(y, prediction, y, STATIONS, n_boot=200, seed=1)
    # A resample holds 0..4 copies of "d" among 4 stations, so MAE = 2 * rows of d / rows; never a partial station.
    shares = result["mae"] / 2.0
    assert ((shares >= 0) & (shares <= 1)).all() and (shares == 0).any() and (shares > 0.5).any()
    np.testing.assert_allclose(result["rmse"], np.sqrt(4.0 * shares))
