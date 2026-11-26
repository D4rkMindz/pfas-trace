"""Synthetic parquet tables, départements and a tiny champion for the API tests and the web fixture API.

    python -m tests.fixtures.make_snapshot <root>   # writes <root>/data, <root>/geo, <root>/mlflow.db
"""
import json
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from pfas_import.domain.features import FacilityIndex, facilities_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tests/ holds helpers.py

LAT, LON = (41.3, 51.1), (-5.2, 9.6)
MATRICES = (("Surface water", "ng/l", 0.35), ("Groundwater", "ng/l", 0.30), ("Drinking water", "ng/l", 0.20),
            ("Sediment", "ng/kg", 0.15))
SECTORS = ("airport", "plant")  # tier-2 groups: the helper champion is trained on these columns


def _geojson() -> dict:
    mid_lon, mid_lat = 2.2, 46.2
    boxes = [(LON[0], mid_lon, LAT[0], mid_lat), (mid_lon, LON[1], LAT[0], mid_lat),
             (LON[0], mid_lon, mid_lat, LAT[1]), (mid_lon, LON[1], mid_lat, LAT[1])]
    features = [{"type": "Feature", "properties": {"code": f"{i + 1:02d}", "nom": f"Departement {i + 1}"},
                 "geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}
                for i, (x0, x1, y0, y1) in enumerate(boxes)]
    return {"type": "FeatureCollection", "features": features}


def make_fixture(root: Path, n_locations: int = 2000, n_samples: int = 40000, n_facilities: int = 300,
                 seed: int = 0) -> Path:
    from helpers import train_champion
    from pfas_trace.predict import score_all
    from pfas_trace.model.serving import Champion

    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "geo").mkdir(exist_ok=True)
    (root / "geo" / "departements.geojson").write_text(json.dumps(_geojson()))

    def points(n):
        return rng.uniform(*LAT, n).round(5), rng.uniform(*LON, n).round(5)

    n_prod, n_user = n_facilities // 10, n_facilities // 5
    categories = ["PFAS production facility"] * n_prod + ["Known PFAS user"] * n_user + \
        ["Presumptive"] * (n_facilities - n_prod - n_user)
    lat, lon = points(n_facilities)
    raw = pd.DataFrame({
        "lat": lat, "lon": lon, "category": categories,
        "type": [f"type {i % 5}" for i in range(n_facilities)],
        "sector": [SECTORS[i % 2] if c == "Presumptive" else None for i, c in enumerate(categories)],
        "name": [f"Facility {i}" for i in range(n_facilities)],
        "city": [f"City {i % 40}" for i in range(n_facilities)]})
    facilities = facilities_table(raw)
    index = FacilityIndex.build(facilities)

    # Locations get dense ids in (lat, lon) order, as DENG numbers them.
    loc_lat, loc_lon = points(n_locations)
    locations = pd.DataFrame({"lat": loc_lat, "lon": loc_lon}).drop_duplicates().sort_values(["lat", "lon"]).reset_index(drop=True)
    locations["location_id"] = np.arange(len(locations), dtype=np.int64)
    locations["name"] = [f"Station {i}" for i in locations["location_id"]]
    locations["city"] = [f"City {i % 50}" for i in locations["location_id"]]
    loc_features = index.features(locations)
    tokens = index.tokens(locations, locations["location_id"].to_numpy())

    pick = rng.integers(0, len(locations), n_samples)
    names = [m[0] for m in MATRICES]
    matrix = rng.choice(names, n_samples, p=[m[2] for m in MATRICES])
    unit = pd.Series(matrix).map({m[0]: m[1] for m in MATRICES}).to_numpy()
    year = rng.integers(2010, 2026, n_samples)
    date = pd.to_datetime(year.astype(str)) + pd.to_timedelta(rng.integers(0, 365, n_samples), unit="D")
    near = np.exp(-loc_features["producer_distance_min"].to_numpy()[pick] / 15)
    detected = rng.random(n_samples) < 0.2 + 0.5 * near  # ~70% zeros overall
    value = np.where(detected, np.exp(rng.normal(3 + 3 * near, 1.2, n_samples)) * np.where(unit == "ng/kg", 10, 1), 0.0)
    measurements = pd.DataFrame({
        "date": date, "year": year, "lat": locations["lat"].to_numpy()[pick], "lon": locations["lon"].to_numpy()[pick],
        "name": locations["name"].to_numpy()[pick], "city": locations["city"].to_numpy()[pick],
        "pfas_sum": value, "matrix": matrix, "unit": unit, "type": "station", "sector": "monitoring",
        "location_id": locations["location_id"].to_numpy()[pick]})
    features = pd.concat([measurements, loc_features.iloc[pick].reset_index(drop=True)], axis=1)

    data = root / "data"
    features.to_parquet(data / "features.parquet", index=False)
    tokens.to_parquet(data / "facility_tokens.parquet", index=False)
    facilities.to_parquet(data / "facilities.parquet", index=False)

    uri = f"sqlite:///{root / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    if MlflowClient().get_experiment_by_name("serving-tests") is None:
        MlflowClient().create_experiment("serving-tests", artifact_location=(root / "mlartifacts").as_uri())
    name, run_id = train_champion("sklearn", name="pfas-trace")
    MlflowClient().log_metric(run_id, "r2", 0.5)
    MlflowClient().log_metric(run_id, "rmse", 1.0)
    champion = Champion.load(name, "champion")
    table = score_all(features, tokens, champion, "fixture")
    table.to_parquet(data / "predictions.parquet", index=False)
    return root


def repos_for(root: Path):
    """`Repos` (api.snapshot) on the fixture's parquet files."""
    from upath import UPath

    from pfas_trace.api.snapshot import Repos
    from pfas_trace.repository.predictions import PredictionRepository
    from pfas_trace.storage.parquet import ParquetStorage

    files = {t: UPath(Path(root) / "data" / f) for t, f in (
        ("pfas_features", "features.parquet"), ("pfas_facility_tokens", "facility_tokens.parquet"),
        ("pfas_facilities", "facilities.parquet"), ("pfas_predictions", "predictions.parquet"))}
    storage = ParquetStorage(files)
    return Repos(storage, PredictionRepository(storage))


if __name__ == "__main__":
    start = time.time()
    out = make_fixture(Path(sys.argv[1]))
    from pfas_trace.api.snapshot import Snapshot, build_snapshot  # noqa: F401
    from pfas_trace.model.serving import Champion

    snap = build_snapshot(repos_for(out), out / "geo", lambda: Champion.load("pfas-trace", "champion"))
    print({k: len(v) for k, v in snap.arrow.items()}, f"{time.time() - start:.1f}s")
