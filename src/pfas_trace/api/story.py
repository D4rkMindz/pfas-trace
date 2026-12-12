"""§8.3: the /api/story statistics, pure functions of a Snapshot."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from pfas_trace.api.snapshot import NO_DEPT, WATER_UNIT, Snapshot

KEYS = {"Surface water": "surface", "Groundwater": "ground", "Drinking water": "drinking"}
BANDS = (("le5", 5), ("5_25", 25), ("25_50", 50), ("gt50", math.inf))
HOTSPOT_KM, HOTSPOT_MIN_SAMPLES, EARTH_KM = 5.0, 20, 6371.0
# An area's level: the highest level that at least this share of its samples reach (départements, map cells).
REACH = 0.1


def levels(values: np.ndarray, thresholds: list[float]) -> np.ndarray:
    """1 = not detected, then 2..4 by the two thresholds (§1): 2 below t1, 3 up to t2, 4 above."""
    v = np.asarray(values, dtype=float)
    return np.where(v > 0, 2 + (v >= thresholds[0]) + (v > thresholds[1]), 1)


def _xyz(lon, lat) -> np.ndarray:
    lo, la = np.radians(np.asarray(lon, dtype=float)), np.radians(np.asarray(lat, dtype=float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _band(frame: pd.DataFrame) -> dict:
    n = len(frame)
    return {"samples": n, "detection_share": float((frame["pfas_sum"] > 0).mean()) if n else 0.0,
            "median": float(frame["pfas_sum"].median()) if n else 0.0}


def _hotspot(snap: Snapshot, water: pd.DataFrame) -> dict | None:
    producers = snap.facility_table.loc[snap.facilities["class"].to_numpy() == 0]
    if producers.empty or water.empty:
        return None
    tree = cKDTree(_xyz(water["lon"], water["lat"]))
    radius = 2 * math.sin(HOTSPOT_KM / EARTH_KM / 2)  # chord length on the unit sphere
    best = None
    for fac, hits in zip(producers.itertuples(), tree.query_ball_point(_xyz(producers["lon"], producers["lat"]), radius)):
        if len(hits) < HOTSPOT_MIN_SAMPLES:
            continue
        median = float(np.median(water["pfas_sum"].to_numpy()[hits]))
        if best is None or median > best["median"]:
            best = {"facility_id": int(fac.facility_id), "name": str(fac.name), "city": str(fac.city),
                    "lon": float(fac.lon), "lat": float(fac.lat), "median": median, "samples": len(hits)}
    return best


def _model(snap: Snapshot, metrics: dict, test: pd.DataFrame) -> dict:
    unit = {m["name"]: m["unit_group"] for m in snap.matrices}
    true, pred = np.expm1(test["y_true"].to_numpy()).clip(min=0), np.expm1(test["y_pred"].to_numpy()).clip(min=0)
    mismatch = np.zeros(len(test), dtype=bool)
    for group, thresholds in snap.thresholds.items():
        rows = test["matrix"].map(unit).to_numpy() == group
        mismatch[rows] = levels(true[rows], thresholds) != levels(pred[rows], thresholds)
    rmse = float(metrics["rmse"])
    chemicals = getattr(snap.champion.model, "chemicals", ())  # empty: a champion of the sum
    return {"r2": float(metrics["r2"]), "rmse": rmse, "typical_factor": math.exp(rmse),
            "level_mismatch_share": float(mismatch.mean()) if len(test) else 0.0,
            "chemicals": len(chemicals) or None,
            "green_ok": metrics.get("green_ok"), "pfas_ok": metrics.get("pfas_ok")}


def _protocol(f: pd.DataFrame) -> dict | None:
    """How many programmes sent samples and how many chemicals a lab analysed per sample (where its list is known)."""
    if not {"dataset_name", "n_substances"} <= set(f.columns):
        return None  # a feature table from before 26H.DENG published the lab protocol
    n = f["n_substances"].dropna()
    return {"programmes": int(f["dataset_name"].nunique()), "known_share": float(len(n) / len(f)) if len(f) else 0.0,
            "substances_min": int(n.min()) if len(n) else 0, "substances_median": int(round(n.median())) if len(n) else 0,
            "substances_max": int(n.max()) if len(n) else 0}


def champion_evaluation(snap: Snapshot) -> tuple[dict, pd.DataFrame]:
    """(run metrics, test predictions) of the champion's MLflow run."""
    import mlflow
    from mlflow import MlflowClient

    run_id = snap.champion.run_id
    metrics = MlflowClient().get_run(run_id).data.metrics
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="evaluation/test_predictions.parquet")
    return metrics, pd.read_parquet(path)


def build_story(snap: Snapshot, evaluation: tuple[dict, pd.DataFrame] | None = None) -> dict:
    f = snap.features
    units = {m["name"]: m["unit"] for m in snap.matrices}
    water = f[f["matrix"].map(units) == WATER_UNIT]
    detected = water["pfas_sum"] > 0

    years = [{"year": int(y), "samples": len(g), "detection_share": float((g["pfas_sum"] > 0).mean())}
             for y, g in water.groupby("year")]
    counts = [y["samples"] for y in years]
    full = [y["year"] for y in years if y["samples"] >= 0.5 * np.median(counts)]

    dist = np.fmin(water["producer_distance_min"], water["user_distance_min"])
    distance, lo = {}, -math.inf  # NaN distance (no source) falls in no band
    for key, hi in BANDS:
        distance[key] = _band(water[(dist > lo) & (dist <= hi)])
        lo = hi

    wlevel = levels(water["pfas_sum"].to_numpy(), snap.thresholds["water"])
    dept = snap.locations["dept"].to_numpy()[water["location_id"].to_numpy()]
    departements = []
    for d in snap.departements:
        lv = wlevel[dept == d["index"]]
        shares = [float((lv == k).mean()) if len(lv) else 0.0 for k in (1, 2, 3, 4)]
        reach = [float((lv >= k).mean()) if len(lv) else 0.0 for k in (1, 2, 3, 4)]
        departements.append({"code": d["code"], "samples": len(lv), "shares": shares,
                             "level": max((k for k in (1, 2, 3, 4) if reach[k - 1] >= REACH), default=1) if len(lv) else None})

    share = {y["year"]: y["detection_share"] for y in years}
    last_full = max(full, default=years[-1]["year"] if years else 0)
    metrics, test = evaluation or champion_evaluation(snap)
    fac = snap.facilities
    labels = {g["code"]: g["label"] for g in snap.source_groups}
    return {
        "places": {"count": int(f["location_id"].nunique()), "first_year": int(f["year"].min()),
                   "last_year": int(f["year"].max()), "samples": len(f),
                   "last_full_year": last_full},
        "below_detection": float(1 - detected.mean()) if len(water) else 0.0,
        "matrices": [{"code": m["code"], "key": KEYS.get(m["name"], m["name"].lower().replace(" ", "_")),
                      "samples": int((f["matrix"] == m["name"]).sum())} for m in snap.matrices],
        "sources": {
            "classes": {k: int((fac["class"] == c).sum()) for k, c in (("producers", 0), ("users", 1), ("presumptive", 2))},
            "groups": [{"group": labels[int(g)], "count": int(n)}
                       for g, n in fac.loc[fac["group"] != NO_DEPT, "group"].value_counts().sort_index().items()]},
        "distance": distance,
        "years": years,
        "hotspot": _hotspot(snap, water),
        "protocol": _protocol(f),
        "model": _model(snap, metrics, test),
        "departements": departements,
        "guards": {"near_higher": distance["le5"]["detection_share"] - distance["gt50"]["detection_share"] >= 0.05,
                   "detection_rising": bool(years) and share[last_full] > share[years[0]["year"]]},
    }
