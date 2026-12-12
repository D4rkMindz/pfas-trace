"""Tests for the per-chemical targets and the green rule."""
import numpy as np
import pandas as pd
import pytest

from pfas_trace.model.chemicals import chemical_targets, chemicals_of, green_rates, panel_sum, pick_threshold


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
