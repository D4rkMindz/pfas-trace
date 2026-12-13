"""Tests for the per-chemical targets and the green rule."""
import contextlib

import numpy as np
import pandas as pd
import pytest

from pfas_trace.model import chemicals as chemicals_module
from pfas_trace.model.chemicals import (
    ONE_THREAD_ROWS,
    GreenDecision,
    PerChemicalHGB,
    chemical_metrics,
    chemical_targets,
    chemicals_of,
    green_rates,
    panel_sum,
    pick_threshold,
    served_sum,
)


def _frame() -> pd.DataFrame:
    # Sample 7's panel is unknown: its list may hold only detections.
    return pd.DataFrame({"sample_id": [5, 7, 9], "n_substances": [2, None, 1]})


def _substances() -> pd.DataFrame:
    return pd.DataFrame({
        "sample_id": [5, 5, 7, 9, 11],
        "substance": pd.Categorical(["PFOS", "PFOA", "PFNA", "PFOS", "PFHxS"]),
        "value": [3.0, 0.0, 8.0, 1.0, 2.0],
    })


def test_chemicals_are_those_of_known_panels_in_the_frame_sorted():
    assert chemicals_of(_frame(), _substances()) == ["PFOA", "PFOS"]


def test_targets_are_log1p_values_and_nan_outside_the_panel_or_for_unknown_panels():
    Y = chemical_targets(_frame(), _substances(), ["PFNA", "PFOA", "PFOS"])

    expected = np.array([[np.nan, 0.0, np.log1p(3.0)], [np.nan] * 3, [np.nan, np.nan, np.log1p(1.0)]])
    np.testing.assert_allclose(Y, expected, rtol=1e-6)


def test_targets_need_unique_sample_ids():
    with pytest.raises(Exception):
        chemical_targets(pd.DataFrame({"sample_id": [5, 5], "n_substances": [1, 1]}), _substances(), ["PFOS"])


def test_panel_sum_is_the_chance_of_any_detection_times_the_log_of_the_sum_given_one():
    p = np.array([[0.5, 0.5, 0.9], [0.0, 0.0, 0.0]])
    level = np.log1p(np.array([[2.0, 4.0, 100.0], [5.0, 5.0, 5.0]]))
    panel = np.array([[True, True, False], [True, True, True]])

    total, p_any = panel_sum(p, level, panel)

    # Row 0: P(any) = 1 - 0.5 * 0.5; expected sum 0.5 * 2 + 0.5 * 4 = 3, so 3 / 0.75 = 4 given any detection.
    np.testing.assert_allclose(p_any, [0.75, 0.0])
    np.testing.assert_allclose(total, [0.75 * np.log1p(4.0), 0.0])
    assert panel_sum(p, level)[0][0] > total[0]  # the complete panel adds the third chemical


def test_green_rates_count_green_below_the_threshold():
    score = np.array([0.1, 0.2, 0.6, 0.4, 0.9])
    detected = np.array([False, False, False, True, True])

    assert green_rates(score, detected, 0.5) == pytest.approx((2 / 3, 1 / 2))


def test_threshold_keeps_both_rates_at_80_percent_when_it_can():
    # The best mean (0.85) has one rate at 70%; green below 0.40 keeps both at 80%.
    green = [0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.30, 0.50, 0.51]
    pfas = [0.20, 0.21, 0.40, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    score, detected = np.array(green + pfas), np.repeat([False, True], 10)

    threshold, both = pick_threshold(score, detected)

    assert both
    assert threshold == 0.40
    assert green_rates(score, detected, threshold) == pytest.approx((0.8, 0.8))


def test_threshold_falls_back_to_the_best_mean_and_says_so():
    green, pfas = [0.1, 0.2, 0.3, 0.6, 0.9], [0.4, 0.5, 0.7, 0.8, 1.0]
    score, detected = np.array(green + pfas), np.repeat([False, True], 5)

    threshold, both = pick_threshold(score, detected)

    assert not both
    assert green_rates(score, detected, threshold) == pytest.approx((0.6, 1.0))


def _per_chemical_data(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Chemical 0 is detected where x > 0; chemical 1 is detected 5 times; chemical 2 is analysed only where x > 0.
    The last 50 rows have an unknown panel."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 1))
    Y = np.zeros((n, 3))
    Y[:, 0] = np.where(x[:, 0] > 0, 2.0 + x[:, 0], 0.0)
    Y[:5, 1] = 1.0
    Y[:, 2] = np.where(x[:, 0] > 0, 0.0, np.nan)
    Y[-50:] = np.nan
    return x, Y


def test_per_chemical_hgb_learns_panel_detection_and_value_and_serves_their_sum():
    x, Y = _per_chemical_data()
    model = PerChemicalHGB(chemicals=["A", "B", "C"], min_rows=20).fit(x, Y)

    out = model.outputs(np.array([[-1.0], [1.0]]))

    assert out["p_chemical"][:, 0].tolist() == pytest.approx([0, 1], abs=0.05)
    assert out["level_chemical"][1, 0] == pytest.approx(3.0, abs=0.3)
    assert out["panel_chemical"][:, 2].tolist() == pytest.approx([0, 1], abs=0.05)
    # Chemical B has 5 detections: its parts are the training rate and mean.
    assert out["p_chemical"][:, 1].tolist() == pytest.approx([5 / 550] * 2)
    assert out["level_chemical"][:, 1].tolist() == pytest.approx([1.0, 1.0])
    np.testing.assert_allclose(out["prediction"], served_sum(out)[0])
    np.testing.assert_allclose(model.predict(np.array([[-1.0], [1.0]])), out["prediction"])


def test_per_chemical_hgb_scores_small_batches_on_one_thread(monkeypatch):
    x, Y = _per_chemical_data()
    model = PerChemicalHGB(chemicals=["A", "B", "C"], min_rows=20).fit(x, Y)
    limits = []
    monkeypatch.setattr(chemicals_module, "threadpool_limits",
                        lambda limit, user_api: limits.append((limit, user_api)) or contextlib.nullcontext())

    model.outputs(x[:1])  # a map click
    model.outputs(np.zeros((ONE_THREAD_ROWS, 1)))  # a batch

    assert limits == [(1, "openmp"), (None, "openmp")]


def test_per_chemical_hgb_without_enough_rows_is_the_panel_only_baseline():
    x, Y = _per_chemical_data()
    out = PerChemicalHGB(chemicals=["A", "B", "C"], min_rows=float("inf")).fit(x, Y).outputs(np.array([[-1.0], [1.0]]))

    assert np.ptp(out["prediction"]) == 0
    assert out["panel_chemical"][0, 2] == pytest.approx((x[:550, 0] > 0).mean())


def test_green_decision_picks_its_threshold_out_of_fold_and_scores_new_rows():
    rng = np.random.default_rng(1)
    n = 2000
    detected = rng.random(n) < 0.3
    p = np.where(detected, 0.7, 0.2)[:, None] + rng.normal(0, 0.1, size=(n, 1)).clip(-0.15, 0.15)
    outputs = {"p_chemical": p, "level_chemical": np.ones((n, 1)), "panel_chemical": np.ones((n, 1))}
    matrix, year = np.array(["Groundwater", "Surface water"])[rng.integers(0, 2, n)], np.full(n, 2020.0)

    decision = GreenDecision(["Groundwater", "Surface water"]).fit(outputs, matrix, year, detected, np.arange(n) % 97)
    score = decision.score(outputs, matrix, year)

    assert decision.both_80
    assert green_rates(score, detected, decision.threshold) >= (0.95, 0.95)


def test_chemical_metrics_rate_each_chemical_where_it_counts():
    y = np.array([[0.0, np.nan], [1.0, np.nan], [2.0, 0.0], [np.nan, np.nan]])
    outputs = {
        "panel_chemical": np.array([[0.9, 0.1], [0.9, 0.2], [0.8, 0.9], [0.5, 0.5]]),
        "p_chemical": np.array([[0.1, 0.5], [0.8, 0.5], [0.9, 0.5], [0.5, 0.5]]),
        "level_chemical": np.array([[0.0, 0.0], [1.5, 0.0], [2.0, 0.0], [0.0, 0.0]]),
    }

    table = chemical_metrics(outputs, y, ["A", "B"]).set_index("chemical")

    assert table.loc["A", ["n_analysed", "n_detected"]].tolist() == [3, 2]
    assert table.loc["A", "detect_auc"] == 1.0
    assert table.loc["A", "level_rmse"] == pytest.approx(np.sqrt(0.25 / 2))
    assert np.isnan(table.loc["A", "panel_auc"])  # analysed in every known row
    assert table.loc["B", "panel_auc"] == 1.0
    assert np.isnan(table.loc["B", "detect_auc"]) and np.isnan(table.loc["B", "level_rmse"])
