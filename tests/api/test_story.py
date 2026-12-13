import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pfas_trace.api import story
from pfas_trace.api.story import build_story, levels

# 20 rows. loc 0 (dept 0, next to the producer): 12 water rows. loc 1 (dept 1, far away): 6 water + 2 sediment.
LOC0 = [("Surface water", 2020, v) for v in (0, 0, 50, 200, 600)] + \
       [("Surface water", 2021, v) for v in (10, 100, 500, 0, 0)] + [("Groundwater", 2021, v) for v in (0, 1000)]
LOC1 = [("Surface water", 2020, v) for v in (0, 0, 0)] + [("Surface water", 2021, v) for v in (0, 0, 20)] + \
       [("Sediment", 2021, 5), ("Sediment", 2021, 0)]


def snap(near=(2, 30), far=(60, 70), loc1_2021_zero=False):
    rows = [(0, m, y, v, *near) for m, y, v in LOC0] + [(1, m, y, 0 if loc1_2021_zero and y == 2021 else v, *far)
                                                         for m, y, v in LOC1]
    f = pd.DataFrame(rows, columns=["location_id", "matrix", "year", "pfas_sum", "producer_distance_min", "user_distance_min"])
    f["lon"], f["lat"] = np.where(f["location_id"] == 0, 2.0, 5.0), 46.0
    return SimpleNamespace(
        features=f,
        locations=pd.DataFrame({"dept": [0, 1]}),
        departements=[{"index": i, "code": f"0{i + 1}"} for i in range(3)],
        matrices=[{"code": 0, "name": "Surface water", "unit": "ng/l", "unit_group": "water"},
                  {"code": 1, "name": "Groundwater", "unit": "ng/l", "unit_group": "water"},
                  {"code": 2, "name": "Sediment", "unit": "ng/kg", "unit_group": "solid"}],
        thresholds={"water": [100.0, 500.0], "solid": [10.0, 20.0]},
        facilities=pd.DataFrame({"class": [0, 1, 2, 2], "group": [0, 1, 2, 255]}),
        facility_table=pd.DataFrame({"facility_id": [0, 1, 2, 3], "lon": [2.0, 2.0, 5.0, 5.0], "lat": [46.01] * 4,
                                     "name": ["P", "U", "A", "B"], "city": ["C"] * 4}),
        source_groups=[{"code": 0, "label": "Production facilities"}, {"code": 1, "label": "Known users"},
                       {"code": 2, "label": "Airport"}],
        champion=SimpleNamespace(model=SimpleNamespace(chemicals=("PFOA", "PFOS", "TFA"))))


TEST = pd.DataFrame({
    "matrix": ["Surface water", "Surface water", "Sediment", "Sediment"],
    "y_true": np.log1p([0, 50, 5, 5]), "y_pred": np.log1p([0, 150, 5, 15])})
EVAL = ({"r2": 0.5, "rmse": 1.0, "green_ok": 0.82, "pfas_ok": 0.81}, TEST)


def test_levels():
    assert levels(np.array([0, 50, 100, 500, 501]), [100, 500]).tolist() == [1, 2, 3, 3, 4]


def test_places_matrices_sources(monkeypatch):
    s = build_story(snap(), EVAL)
    assert s["places"] == {"count": 2, "first_year": 2020, "last_year": 2021, "samples": 20, "last_full_year": 2021}
    assert s["below_detection"] == pytest.approx(10 / 18)
    assert s["matrices"] == [{"code": 0, "key": "surface", "samples": 16}, {"code": 1, "key": "ground", "samples": 2},
                             {"code": 2, "key": "sediment", "samples": 2}]
    assert s["sources"] == {"classes": {"producers": 1, "users": 1, "presumptive": 2},
                            "groups": [{"group": "Production facilities", "count": 1}, {"group": "Known users", "count": 1},
                                       {"group": "Airport", "count": 1}]}
    json.dumps(s)


def test_distance_and_years():
    s = build_story(snap(), EVAL)
    assert s["distance"]["le5"] == {"samples": 12, "detection_share": pytest.approx(7 / 12), "median": 30.0}
    assert s["distance"]["gt50"] == {"samples": 6, "detection_share": pytest.approx(1 / 6), "median": 0.0}
    assert s["distance"]["5_25"] == {"samples": 0, "detection_share": 0.0, "median": 0.0}
    assert s["years"] == [{"year": 2020, "samples": 8, "detection_share": 3 / 8},
                          {"year": 2021, "samples": 10, "detection_share": 0.5}]


def test_distance_uses_nearest_of_producer_and_user():
    s = build_story(snap(near=(40, 3)), EVAL)
    assert s["distance"]["le5"]["samples"] == 12


def test_guards_both_outcomes():
    assert build_story(snap(), EVAL)["guards"] == {"near_higher": True, "detection_rising": True}
    # near/far swapped: the far-from-sources side now has the detections; 2021 share drops to 0.3
    s = snap(near=(60, 70), far=(2, 30), loc1_2021_zero=True)
    s.features.loc[s.features["pfas_sum"] == 10, "pfas_sum"] = 0
    g = build_story(s, EVAL)["guards"]
    assert g == {"near_higher": False, "detection_rising": False}


def test_last_full_year_skips_thin_year():
    s = snap()
    f = s.features
    thin = f[f["year"] == 2021].head(1).assign(year=2022)  # 1 sample in 2022 vs median 9 per year
    s.features = pd.concat([f, thin])
    assert build_story(s, EVAL)["places"]["last_full_year"] == 2021


def test_hotspot(monkeypatch):
    assert build_story(snap(), EVAL)["hotspot"] is None  # 12 samples < 20
    monkeypatch.setattr(story, "HOTSPOT_MIN_SAMPLES", 12)
    assert build_story(snap(), EVAL)["hotspot"] == {
        "facility_id": 0, "name": "P", "city": "C", "lon": 2.0, "lat": pytest.approx(46.01), "median": 30.0, "samples": 12}


def test_model():
    assert build_story(snap(), EVAL)["model"] == {
        "r2": 0.5, "rmse": 1.0, "typical_factor": pytest.approx(np.e), "level_mismatch_share": 0.5,
        "chemicals": 3, "green_ok": 0.82, "pfas_ok": 0.81}


def test_model_of_the_sum_has_no_chemicals():
    s = snap()
    s.champion.model = SimpleNamespace()
    m = build_story(s, ({"r2": 0.5, "rmse": 1.0}, TEST))["model"]
    assert (m["chemicals"], m["green_ok"], m["pfas_ok"]) == (None, None, None)


def test_protocol():
    s = snap()
    assert build_story(s, EVAL)["protocol"] is None  # a feature table without the protocol columns
    s.features["dataset_name"] = np.where(s.features["location_id"] == 0, "Naiades", "ADES")
    s.features["n_substances"] = pd.array([20] * 10 + [None] * 4 + [3, 3, 60, 60, 60, 60], dtype="Int64")
    assert build_story(s, EVAL)["protocol"] == {"programmes": 2, "known_share": 0.8, "substances_min": 3,
                                                "substances_median": 20, "substances_max": 60}


def test_departements_including_empty():
    d = build_story(snap(), EVAL)["departements"]
    assert d[0] == {"code": "01", "samples": 12, "shares": [5 / 12, 2 / 12, 3 / 12, 2 / 12], "level": 4}
    assert d[1] == {"code": "02", "samples": 6, "shares": [5 / 6, 1 / 6, 0, 0], "level": 2}
    assert d[2] == {"code": "03", "samples": 0, "shares": [0, 0, 0, 0], "level": None}
