"""Data numbers, the matrix table and the data figure of the DSPRO2 report (docs/report/main.tex).

Describes the feature and substance tables the benchmark v6 runs trained on (publication of 12 December 2026,
730,636 rows) and writes `generated/results.json`, `generated/table_matrices.tex` and `figures/data_overview.pdf`.
The model results are not computed here: they are the logged metrics of the v6 runs in MLflow (experiment
`pfas-trace`, run `benchmark-v6`), and the result figures come from `docs/presentation/figures.py`.
With `--raw`, it also describes the raw PDH export the publication was built from (the provenance numbers):

    gcloud storage cp gs://pfas-trace-raw/last_download.parquet data/raw.parquet
    uv run python docs/report/analysis.py --features data/features.parquet --substances data/substances.parquet \
        --raw data/raw.parquet --models --geography
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import BallTree

from pfas_trace.model import preprocessing
from pfas_trace.model.chemicals import HGB_PARAMS, chemicals_of, known_panel

HERE = Path(__file__).parent
FIGURES, GENERATED = HERE / "figures", HERE / "generated"
# \bottomrule lives in the generated file: after \input in a tabular it would be a misplaced \noalign.
BOTTOM = "\\bottomrule"
MIN_DETECTIONS = 100  # PerChemicalHGB(min_rows=100): fewer detections (or non-detections) and a part is a constant
# source_sha256 of the publications of 10-12 December 2026 (BigQuery pfas_import.pfas_publications)
RAW_SHA256 = "14c2a485e1eb731d96b24f3404bcae2181cd13a32c2179255171cc4021122c32"
WATERS = ["Surface water", "Groundwater", "Drinking water", "Wastewater"]
HIT_RATE_RUNS = {"champion": "edc966f6e2804475a9db74223f0ff884", "reference": "def212475a5245b79eaf4c6f00381fef"}
MAINLAND = {"lat": (41.3, 51.1), "lon": (-5.2, 9.6)}  # as the 26H.DENG transform (MAINLAND_FRANCE_LAT/LON)

# Reference palette of the dataviz method, light mode: text inks, gray reference, one categorical slot.
INK, INK2, GRID, GRAY, BLUE = "#191919", "#666666", "#e6e6e6", "#9c9c9c", "#257de0"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 150,
})


def metrics(y, p):
    err = p - y
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum())}


def main(features_path: Path, substances_path: Path, raw_path: Path | None = None, models: bool = False,
         geography: bool = False, controls_: bool = False, label: bool = False,
         neighbours_: bool = False, eu20: bool = False, champion_geo: bool = False, hits: bool = False) -> None:
    FIGURES.mkdir(exist_ok=True)
    GENERATED.mkdir(exist_ok=True)
    df = pd.read_parquet(features_path)
    assert len(df) == 730_636, f"expected the 730,636-row table of the v6 runs, got {len(df)}"
    feature_cols = [c for c in df.columns if c.endswith(tuple(f"_{s}" for s in preprocessing.SOURCE_FEATURE_SUFFIXES))]
    assert len(feature_cols) == 140, len(feature_cols)
    substances = pd.read_parquet(substances_path)

    fit_df, val_df, test_df = preprocessing.train_val_test(df, test_size=0.2, val_size=0.1, random_state=42)
    train_df = pd.concat([fit_df, val_df], ignore_index=True)
    # Coordinate leakage: test rows whose coordinates also occur in training (same inputs, other station name).
    train_coords = set(zip(train_df["lat"].round(6), train_df["lon"].round(6)))
    shared = np.array([c in train_coords for c in zip(test_df["lat"].round(6), test_df["lon"].round(6))])
    results = {"rows": {"all": len(df), "fit": len(fit_df), "val": len(val_df), "test": len(test_df),
                        "train_stations": int(train_df["name"].nunique()),
                        "val_stations": int(val_df["name"].nunique()),
                        "test_stations": int(test_df["name"].nunique()),
                        "test_rows_at_training_coordinates": int(shared.sum()),
                        "test_share_at_training_coordinates": float(shared.mean())},
               "test_rows_per_matrix": test_df["matrix"].astype(str).value_counts().to_dict()}
    # Reference rows that are not models: always 0, and the station-mean ceiling (the best any model can do whose
    # inputs are constant per station; it uses the test labels).
    y_test = preprocessing.log_target(test_df).astype(float)
    station_mean = pd.Series(y_test).groupby(test_df["name"].to_numpy()).transform("mean").to_numpy()
    results["reference"] = {"Always 0": metrics(y_test, np.zeros_like(y_test)),
                            "Station-mean ceiling": metrics(y_test, station_mean)}

    # Panels: which chemicals a lab analysed, from pfas_substances (one row per sample and analysed chemical).
    chemicals = chemicals_of(fit_df, substances)
    fit_samples = fit_df.loc[known_panel(fit_df), "sample_id"]
    in_fit = substances[substances["sample_id"].isin(fit_samples) & substances["substance"].isin(chemicals)]
    detected = in_fit.groupby("substance")["detected"].agg(["sum", "size"])
    detected["not"] = detected["size"] - detected["sum"]
    detected_sum = substances[substances["detected"]].groupby("sample_id")["value"].sum()
    sums = df.set_index("sample_id")["pfas_sum"]
    matches = np.isclose(detected_sum.reindex(sums.index, fill_value=0.0), sums, rtol=0.01, atol=1e-9)
    results["panel"] = {
        "substance_rows": len(substances), "substances": int(substances["substance"].nunique()),
        "chemicals_in_fit": len(chemicals),
        "fit_rows_without_known_panel": float((~known_panel(fit_df)).mean()),
        "rows_without_known_panel_by_dataset": df.loc[~known_panel(df), "dataset_name"].value_counts().to_dict(),
        "chemicals_never_detected_in_fit": int((detected["sum"] == 0).sum()),
        "chemicals_with_detection_model": int(((detected["sum"] >= MIN_DETECTIONS)
                                               & (detected["not"] >= MIN_DETECTIONS)).sum()),
        "panel_size_median": float(df["n_substances"].median()),
        "substance_sum_matches_pfas_sum": float(matches.mean()),
        "substance_sum_mismatches_by_dataset": df.loc[~matches, "dataset_name"].value_counts().to_dict(),
    }

    target = np.log1p(df["pfas_sum"])
    year = pd.to_datetime(df["date"]).dt.year
    results["data"] = {
        "stations": int(df["name"].nunique()), "locations": int(df[["lat", "lon"]].drop_duplicates().shape[0]),
        "location_ids": int(df["location_id"].nunique()),
        "zero_share": float((df["pfas_sum"] == 0).mean()), "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()), "rows_per_station_median": float(df.groupby("name").size().median()),
        "rows_per_station_max": int(df.groupby("name").size().max()),
        "pfas_sum_max": float(df["pfas_sum"].max()), "pfas_sum_p99": float(df["pfas_sum"].quantile(0.99)),
    }
    by_matrix = df.assign(t=target).groupby(df["matrix"].astype(str)).agg(
        rows=("t", "size"), zero=("pfas_sum", lambda s: float((s == 0).mean())), mean_log=("t", "mean"),
        unit=("unit", lambda s: s.mode().iat[0])).sort_values("rows", ascending=False)
    results["data"]["by_matrix"] = by_matrix.to_dict(orient="index")
    spearman = df[feature_cols].corrwith(target, method="spearman").sort_values(key=abs, ascending=False)
    results["data"]["spearman_top"] = spearman.head(10).round(3).to_dict()
    per_year = pd.DataFrame({"year": year, "nonzero": df["pfas_sum"] > 0}).groupby("year").agg(
        rows=("nonzero", "size"), nonzero_share=("nonzero", "mean"))
    results["data"]["per_year"] = per_year.to_dict(orient="index")
    results["data"]["panel_size_median_per_year"] = df.groupby(year)["n_substances"].median().to_dict()
    # A fixed-substance trend: PFOS detection among the samples that analysed PFOS, against the growth of the panels.
    pfos = substances[substances["substance"] == "PFOS"].merge(df[["sample_id"]].assign(year=year), on="sample_id")
    results["data"]["pfos_detected_share_per_year"] = pfos.groupby("year").agg(
        analysed=("detected", "size"), detected_share=("detected", "mean")).to_dict(orient="index")

    # Station identity and repeated samples (rows equal but for the target and the per-sample columns).
    pairs = df[["name", "lat", "lon"]].drop_duplicates()
    same = [c for c in df.columns if c not in {"pfas_sum", "sample_id", "n_substances", "month", "dataset_name"}]
    repeated = df.groupby(same, dropna=False, observed=True)["pfas_sum"]
    in_group = repeated.transform("size") > 1
    results["data"] |= {
        "coordinates_with_several_names": int((pairs.groupby(["lat", "lon"])["name"].size() > 1).sum()),
        "names_with_several_coordinates": int((pairs.groupby("name").size() > 1).sum()),
        "repeated_rows": int(in_group.sum()),
        "repeated_rows_with_other_result": int((in_group & (repeated.transform("nunique") > 1)).sum()),
    }
    if raw_path:
        results["raw"] = raw_numbers(raw_path, len(df))
    if models:
        model_checks(df, feature_cols, fit_df, test_df)
    if geography:
        geography_checks(df, feature_cols, fit_df, test_df)
    if controls_:
        controls(df, feature_cols, fit_df, test_df)
    if label:
        reference_label(feature_cols, fit_df, val_df, test_df)
    if neighbours_:
        neighbours(train_df, test_df, shared)
    if eu20:
        eu20_checks(df, substances, feature_cols, fit_df, test_df)
    if champion_geo:
        champion_geography(substances, fit_df, test_df)
    if hits:
        hit_rates()

    results["data"]["detected_by_distance"] = plot_distance(df, feature_cols)
    (GENERATED / "results.json").write_text(json.dumps(results, indent=2, default=str))
    write_table(by_matrix)
    plot_data(by_matrix, per_year)
    plot_map(df)
    print(json.dumps({k: results[k] for k in ("rows", "reference", "panel", "raw") if k in results}, indent=2,
                     default=str))
    print(json.dumps({k: v for k, v in results["data"].items() if k not in ("by_matrix", "per_year")}, indent=2,
                     default=str))


def reference_inputs(frame: pd.DataFrame, cols: list[str], matrices: list[str], context: bool = True) -> pd.DataFrame:
    """The reference's inputs (01_Baseline.ipynb), restricted to cols, plus the matrix and the year."""
    X = frame[cols].astype(np.float64)
    if context:
        X = X.assign(matrix=pd.Categorical(frame["matrix"].astype(str), categories=matrices),
                     year=frame["year"].to_numpy(dtype=np.float64))
    return X


def fit_reference(frame: pd.DataFrame, cols: list[str], matrices: list[str], context: bool = True, **params):
    return HistGradientBoostingRegressor(**(HGB_PARAMS | params)).fit(
        reference_inputs(frame, cols, matrices, context), preprocessing.log_target(frame))


def km_coordinates(df: pd.DataFrame) -> np.ndarray:
    """Longitude and latitude in km on a plane through the middle of France (good to about 1% for these checks)."""
    return np.column_stack([df["lon"].to_numpy() * 111.32 * np.cos(np.radians(46.5)), df["lat"].to_numpy() * 110.57])


def spatial_folds(df: pd.DataFrame, n_folds: int = 5) -> dict[str, np.ndarray]:
    """Fold number per row with whole stations, locations, or 10 or 50 km squares (at random) as the unit."""
    xy = km_coordinates(df)
    keys = {"station": df["name"].to_numpy(), "location": df["location_id"].to_numpy(),
            **{f"{km} km block": (np.floor(xy[:, 0] / km).astype(int) * 100_000 + np.floor(xy[:, 1] / km).astype(int))
               for km in (10, 50)}}
    folds = {}
    for scheme, key in keys.items():
        groups = pd.factorize(key)[0]
        folds[scheme] = np.random.default_rng(42).permutation(groups.max() + 1)[groups] % n_folds
    return folds


def cross_validate(df: pd.DataFrame, fold: np.ndarray, cols: list[str], matrices: list[str],
                   train_mask=None) -> dict:
    """Pooled out-of-fold metrics of the reference on cols; train_mask(k) narrows the training rows of fold k."""
    y = preprocessing.log_target(df).astype(float)
    pred, fold_r2 = np.empty(len(df)), []
    for k in np.unique(fold):
        train, held = fold != k, fold == k
        if train_mask is not None:
            train &= train_mask(k)
        pred[held] = fit_reference(df[train], cols, matrices).predict(reference_inputs(df[held], cols, matrices))
        fold_r2.append(metrics(y[held], pred[held])["r2"])
    return metrics(y, pred) | {"r2_fold_sd": float(np.std(fold_r2, ddof=1)), "r2_folds": fold_r2}


EU20 = ["PFBA", "PFPeA", "PFHxA", "PFHpA", "PFOA", "PFNA", "PFDA", "PFUnDA", "PFDoDA", "PFTrDA",
        "PFBS", "PFPeS", "PFHxS", "PFHpS", "PFOS", "PFNS", "PFDS", "PFUnDS", "PFDoDS", "PFTrDS",
        "PFDoS", "PFTrS"]  # the Data Hub's short names for PFDoDS and PFTrDS


def eu20_checks(df: pd.DataFrame, substances: pd.DataFrame, feature_cols: list[str], fit_df: pd.DataFrame,
                test_df: pd.DataFrame) -> dict:
    """Target validity: pfas_sum also counts fluorinated pesticides and a drug. The reference refitted on the sum of
    the 20 PFAS of the EU drinking-water directive (by short name), with the input sets of the geography control.
    Writes `generated/eu20.json`."""
    # shortcut: matches the short names only; long CAS-style names of the same acids are missed
    detected = substances[substances["value"] > 0]
    by_name = detected.groupby("substance")["value"].agg(["size", "sum"])
    out = {"names_found": sorted(set(EU20) & set(by_name.index)),
           "share_of_detections": float(by_name.loc[by_name.index.isin(EU20), "size"].sum() / by_name["size"].sum()),
           "share_of_sum": float(by_name.loc[by_name.index.isin(EU20), "sum"].sum() / by_name["sum"].sum())}
    eu20 = detected[detected["substance"].isin(EU20)].groupby("sample_id")["value"].sum()

    def relabel(frame):
        return frame.assign(pfas_sum=frame["sample_id"].map(eu20).fillna(0.0).astype(float))

    fit, test = relabel(fit_df), relabel(test_df)
    out["nonzero_share_test"] = float((test["pfas_sum"] > 0).mean())
    matrices = sorted(df["matrix"].astype(str).unique())
    y = preprocessing.log_target(test).astype(float)
    sets = {"matrix + year": [], "sources + matrix + year": feature_cols, "coordinates + matrix + year": ["lat", "lon"],
            "coordinates + sources + matrix + year": feature_cols + ["lat", "lon"]}
    out["split"] = {label: metrics(y, fit_reference(fit, cols, matrices).predict(reference_inputs(test, cols, matrices)))
                    for label, cols in sets.items()}
    print("eu20", json.dumps(out), flush=True)
    (GENERATED / "eu20.json").write_text(json.dumps(out, indent=2))
    return out


def champion_geography(substances: pd.DataFrame, fit_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """The coordinate control for the served model: the per-chemical gradient boosting (as the champion, min_rows
    100) refitted without the sources, on the matrix and the year alone and with the coordinates added. Compare with
    the champion's logged test metrics (RMSE 1.460, R^2 0.324). Writes `generated/champion_geography.json`."""
    from pfas_trace.model.chemicals import PerChemicalHGB, chemical_targets, chemicals_of

    matrices = sorted(pd.concat([fit_df, test_df])["matrix"].astype(str).unique())
    chemicals = chemicals_of(fit_df, substances)
    Y = chemical_targets(fit_df, substances, chemicals)
    y_test = preprocessing.log_target(test_df).astype(float)
    out = {"chemicals": len(chemicals)}
    for label, cols in {"matrix + year": [], "coordinates + matrix + year": ["lat", "lon"]}.items():
        model = PerChemicalHGB(chemicals, min_rows=100).fit(reference_inputs(fit_df, cols, matrices), Y)
        out[label] = metrics(y_test, model.predict(reference_inputs(test_df, cols, matrices)))
        print("champion_geography", label, json.dumps(out[label]), flush=True)
    (GENERATED / "champion_geography.json").write_text(json.dumps(out, indent=2))
    return out


def neighbours(train_df: pd.DataFrame, test_df: pd.DataFrame, shared: np.ndarray, k: int = 25) -> dict:
    """A geography baseline without sources: every test row gets the mean log1p(pfas_sum) of the k nearest training
    rows of the same matrix (haversine), on all test rows and on those at coordinates never seen in training.
    Writes `generated/neighbours.json`."""
    y_train = np.asarray(preprocessing.log_target(train_df), dtype=float)
    y_test = np.asarray(preprocessing.log_target(test_df), dtype=float)
    pred = np.full(len(test_df), np.nan)
    for matrix in test_df["matrix"].astype(str).unique():
        tr = (train_df["matrix"].astype(str) == matrix).to_numpy()
        te = (test_df["matrix"].astype(str) == matrix).to_numpy()
        tree = BallTree(np.radians(train_df.loc[tr, ["lat", "lon"]].to_numpy(float)), metric="haversine")
        _, idx = tree.query(np.radians(test_df.loc[te, ["lat", "lon"]].to_numpy(float)), k=min(k, int(tr.sum())))
        pred[te] = y_train[tr][idx].mean(axis=1)
    out = {"all": metrics(y_test, pred), "unseen coordinates": metrics(y_test[~shared], pred[~shared]),
           "shared coordinates": metrics(y_test[shared], pred[shared]), "k": k}
    print("neighbours", json.dumps(out), flush=True)
    (GENERATED / "neighbours.json").write_text(json.dumps(out, indent=2))
    return out


def hit_rate(stations: pd.DataFrame, top: float = 0.1) -> tuple[float, float]:
    """Share of `high` stations among the `top` share with the highest `pred`, and among all stations."""
    ranked = stations["high"].to_numpy()[np.argsort(-stations["pred"].to_numpy(), kind="stable")]
    return float(ranked[:int(np.ceil(top * len(ranked)))].mean()), float(ranked.mean())


def hit_rates(draws: int = 1000, limit: float = 100.0) -> dict:
    """The success measure of the AI canvas on the logged v6 test predictions: test stations with water samples, ranked
    by their mean prediction; high = at least one test sample above `limit` ng/l. 95% intervals over resampled stations.
    Needs MLflow. Writes `generated/hit_rates.json`."""
    import mlflow
    from pfas_trace.config import settings

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    out = {}
    for model, run_id in HIT_RATE_RUNS.items():
        p = pd.read_parquet(mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="evaluation/test_predictions.parquet"))
        p["matrix"] = p["matrix"].astype(str)
        p = p[p["matrix"].isin(WATERS)]
        out[model] = {}
        for name, rows in [("All water", p), *p.groupby("matrix")]:
            stations = rows.groupby("name").agg(
                pred=("y_pred", "mean"), high=("y_true", lambda y: bool((np.expm1(y) > limit).any())))
            top, base = hit_rate(stations)
            rng = np.random.default_rng(42)
            boot = [hit_rate(stations.iloc[rng.integers(0, len(stations), len(stations))]) for _ in range(draws)]
            out[model][name] = {"stations": len(stations), "top_10_percent": top, "all_stations": base,
                                "top_95": np.percentile([b[0] for b in boot], [2.5, 97.5]).tolist(),
                                "gain_95": np.percentile([b[0] - b[1] for b in boot], [2.5, 97.5]).tolist()}
    assert out["champion"]["All water"]["stations"] == 10_454, "not the test split of the v6 runs"
    print("hit_rates", json.dumps(out), flush=True)
    (GENERATED / "hit_rates.json").write_text(json.dumps(out, indent=2))
    return out


def reference_label(feature_cols: list[str], fit_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """The reference with a label like the per-chemical models' (chemicals.GreenDecision): an HGB classifier of
    pfas_sum > 0 on its prediction, the matrix and the year, fit on the validation stations with the threshold from
    out-of-fold scores (station folds); next to its plain threshold on the prediction. Writes
    `generated/reference_label.json`."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from pfas_trace.model.chemicals import green_rates, pick_threshold

    matrices = sorted(pd.concat([fit_df, val_df, test_df])["matrix"].astype(str).unique())
    model = fit_reference(fit_df, feature_cols, matrices)

    def stacked(frame):
        pred = model.predict(reference_inputs(frame, feature_cols, matrices))
        onehot = frame["matrix"].astype(str).to_numpy()[:, None] == np.array(matrices)[None, :]
        return pred, np.column_stack([pred, onehot, frame["year"].to_numpy(dtype=float)])

    (val_pred, Z_val), (test_pred, Z_test) = stacked(val_df), stacked(test_df)
    val_det, test_det = (val_df["pfas_sum"] > 0).to_numpy(), (test_df["pfas_sum"] > 0).to_numpy()
    out = {}
    threshold, both = pick_threshold(val_pred, val_det)
    out["threshold on the prediction"] = dict(zip(["green", "pfas"], green_rates(test_pred, test_det, threshold))) | {
        "val_both_80": both}
    oof = np.zeros(len(Z_val))
    for fit_rows, score_rows in GroupKFold(n_splits=5).split(Z_val, groups=val_df["name"]):
        clf = HistGradientBoostingClassifier(**HGB_PARAMS).fit(Z_val[fit_rows], val_det[fit_rows])
        oof[score_rows] = clf.predict_proba(Z_val[score_rows])[:, 1]
    threshold, both = pick_threshold(oof, val_det)
    clf = HistGradientBoostingClassifier(**HGB_PARAMS).fit(Z_val, val_det)
    out["classifier like the per-chemical models"] = dict(
        zip(["green", "pfas"], green_rates(clf.predict_proba(Z_test)[:, 1], test_det, threshold))) | {"val_both_80": both}
    print("reference_label", json.dumps(out), flush=True)
    (GENERATED / "reference_label.json").write_text(json.dumps(out, indent=2))
    return out


def region_folds(df: pd.DataFrame):
    """Five contiguous regions (k-means on the coordinates) and, for each, the training rows more than 25 km from it."""
    places, place_of = np.unique(km_coordinates(df).round(3), axis=0, return_inverse=True)
    place_of = place_of.ravel()
    region_of_place = KMeans(n_clusters=5, n_init=10, random_state=42).fit_predict(places)

    def buffered(k):
        distance, _ = BallTree(places[region_of_place == k]).query(places, k=1)
        return (distance.ravel() > 25.0)[place_of]

    return region_of_place[place_of], buffered


def controls(df: pd.DataFrame, feature_cols: list[str], fit_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Three controls of the reference: the region folds of geography_checks with the R^2 of every fold (for paired
    differences), a temporal hold-out (training stations up to 2024, test stations from 2025), and the benchmark split
    without the ICPE self-monitoring at the plants. Writes `generated/controls.json` (about 15 minutes)."""
    matrices = sorted(df["matrix"].astype(str).unique())
    sets = {"matrix + year": [], "sources + matrix + year": feature_cols, "coordinates + matrix + year": ["lat", "lon"],
            "coordinates + sources + matrix + year": feature_cols + ["lat", "lon"]}

    def split(train, test):
        y = preprocessing.log_target(test).astype(float)
        return {label: metrics(y, fit_reference(train, cols, matrices).predict(reference_inputs(test, cols, matrices)))
                for label, cols in sets.items()} | {"rows": [len(train), len(test)]}

    region, buffered = region_folds(df)
    out = {"regions": {label: cross_validate(df, region, cols, matrices, train_mask=buffered)
                       for label, cols in sets.items()}}
    print("regions", json.dumps(out["regions"]), flush=True)
    out["temporal"] = split(fit_df[(fit_df["year"] <= 2024).fillna(False)], test_df[(test_df["year"] >= 2025).fillna(False)])
    print("temporal", json.dumps(out["temporal"]), flush=True)
    icpe = "France - ICPE"
    out["without_icpe"] = split(fit_df[fit_df["dataset_name"] != icpe], test_df[test_df["dataset_name"] != icpe])
    print("without_icpe", json.dumps(out["without_icpe"]), flush=True)
    (GENERATED / "controls.json").write_text(json.dumps(out, indent=2))
    return out


def geography_checks(df: pd.DataFrame, feature_cols: list[str], fit_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Is the signal of the sources more than geography? The reference with the coordinates in place of or next to
    the sources under the folds of model_checks, and under five contiguous regions (k-means on the coordinates)
    whose training rows keep 25 km from the held-out region; plus the reference with a cap of 1,000 iterations.
    Writes `generated/geography_checks.json` (about 30 minutes on an M4 Max)."""
    matrices = sorted(df["matrix"].astype(str).unique())
    coords = ["lat", "lon"]
    sets = {"coordinates + matrix + year": coords, "coordinates + sources + matrix + year": feature_cols + coords}
    out = {"cv": {}}
    for scheme, fold in spatial_folds(df).items():
        out["cv"][scheme] = {label: cross_validate(df, fold, cols, matrices) for label, cols in sets.items()}
        print(scheme, json.dumps(out["cv"][scheme]), flush=True)

    region, buffered = region_folds(df)
    sets = {"matrix + year": [], "sources + matrix + year": feature_cols} | sets
    out["regions"] = {label: cross_validate(df, region, cols, matrices, train_mask=buffered)
                      for label, cols in sets.items()}
    out["regions_rows"] = {int(k): int((region == k).sum()) for k in range(5)}
    print("regions", json.dumps(out["regions"]), flush=True)

    # The reference stopped at its cap of 200 iterations: the same model with a cap of 1,000.
    model = fit_reference(fit_df, feature_cols, matrices, max_iter=1000)
    y_test = preprocessing.log_target(test_df).astype(float)
    out["reference_1000"] = metrics(y_test, model.predict(reference_inputs(test_df, feature_cols, matrices))) | {
        "n_iter": int(model.n_iter_)}
    print("reference_1000", json.dumps(out["reference_1000"]), flush=True)
    (GENERATED / "geography_checks.json").write_text(json.dumps(out, indent=2))
    return out


def model_checks(df: pd.DataFrame, feature_cols: list[str], fit_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """The reference (gradient boosting of the sum, as 01_Baseline.ipynb) refitted with fewer inputs on the benchmark
    split, its grouped permutation importance, and the same model under station, location and spatially blocked
    5-fold cross-validation. Writes `generated/model_checks.json` (about 20 minutes on an M4 Max)."""
    matrices = sorted(df["matrix"].astype(str).unique())
    suffix_of = {c: next(s for s in preprocessing.SOURCE_FEATURE_SUFFIXES if c.endswith(f"_{s}")) for c in feature_cols}
    group_of = {c: c[: -len(s) - 1] for c, s in suffix_of.items()}

    def inputs(frame, cols, context=True):
        return reference_inputs(frame, cols, matrices, context)

    def fit(frame, cols, context=True):
        return fit_reference(frame, cols, matrices, context)

    y_test = preprocessing.log_target(test_df).astype(float)

    def score(cols, context=True):
        return metrics(y_test, fit(fit_df, cols, context).predict(inputs(test_df, cols, context)))

    out = {"split": {"matrix + year": score([]), "sources only": score(feature_cols, context=False)}}
    reference = fit(fit_df, feature_cols)
    X_test = inputs(test_df, feature_cols)
    base = metrics(y_test, reference.predict(X_test))
    out["split"]["sources + matrix + year"] = base
    assert abs(base["rmse"] - 1.374) < 0.01, f"the refit should reproduce the logged reference, got {base}"
    out["per_group"] = {g: score([c for c in feature_cols if group_of[c] == g]) for g in sorted(set(group_of.values()))}
    out["per_suffix"] = {s: score([c for c in feature_cols if suffix_of[c] == s])
                         for s in preprocessing.SOURCE_FEATURE_SUFFIXES}

    # Grouped permutation importance: shuffle a block of columns jointly across test rows, 3 repeats.
    rng = np.random.default_rng(42)
    blocks = {"all source features": feature_cols, "matrix": ["matrix"], "year": ["year"]}
    blocks |= {f"type {s}": [c for c in feature_cols if suffix_of[c] == s] for s in preprocessing.SOURCE_FEATURE_SUFFIXES}
    blocks |= {f"group {g}": [c for c in feature_cols if group_of[c] == g] for g in sorted(set(group_of.values()))}
    importance = {}
    for name, cols in blocks.items():
        increases = []
        for _ in range(3):
            X = X_test.copy()
            X[cols] = X_test[cols].iloc[rng.permutation(len(X_test))].to_numpy()
            increases.append(metrics(y_test, reference.predict(X))["rmse"] - base["rmse"])
        importance[name] = float(np.mean(increases))
    out["permutation"] = importance

    # Cross-validation over all rows with folds of whole stations, locations or square blocks (Roberts et al.).
    out["cv"] = {}
    for scheme, fold in spatial_folds(df).items():
        out["cv"][scheme] = {label: cross_validate(df, fold, cols, matrices)
                             for label, cols in (("matrix + year", []), ("sources + matrix + year", feature_cols))}
        print(scheme, json.dumps(out["cv"][scheme]), flush=True)
    (GENERATED / "model_checks.json").write_text(json.dumps(out, indent=2))
    return out


def raw_numbers(raw_path: Path, published_rows: int) -> dict:
    """Provenance numbers of the raw export: sources, source sites, the rows the transform drops, a recalculation."""
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert sha256 == RAW_SHA256, f"{raw_path} is not the raw export of the 12 December 2026 publication"
    raw = pd.read_parquet(raw_path)
    france = raw[raw["country"] == "France"]
    m = france[france["category"] == "Measurement"]
    has_coords = m[["lat", "lon"]].notna().all(axis=1)
    has_date = pd.to_datetime(m["date"], errors="coerce").notna()
    mainland = m["lat"].between(*MAINLAND["lat"]) & m["lon"].between(*MAINLAND["lon"])
    assert int((has_coords & has_date & mainland).sum()) == published_rows, "the funnel must end at the feature table"
    # pfas_sum against the sum of the listed values, on 50,000 random French measurements with values
    with_values = m[m["pfas_values"].notna()]
    sample = with_values.iloc[np.random.default_rng(42).choice(len(with_values), size=50_000, replace=False)]
    listed = sample["pfas_values"].map(lambda s: sum(e["value"] for e in json.loads(s) if e.get("value") is not None))
    recalculated = np.isclose(listed, sample["pfas_sum"].fillna(0), rtol=1e-6, atol=1e-9)
    dates = pd.to_datetime(m["date"], errors="coerce")
    return {
        "rows": len(raw), "france_rows": len(france), "latest_sample": str(dates.max().date()),
        "france_by_category": france["category"].value_counts().to_dict(),
        "measurements_by_dataset": m["dataset_name"].value_counts().head(6).to_dict(),
        "producer_operators": int(france.loc[france["category"] == "PFAS production facility", "name"].nunique()),
        "source_sites_with_coordinates": int(france.loc[france["category"] != "Measurement", ["lat", "lon"]]
                                             .notna().all(axis=1).sum()),
        "without_coordinates": int((~has_coords).sum()),
        "without_coordinates_by_dataset": m.loc[~has_coords, "dataset_name"].value_counts().head(3).to_dict(),
        "without_date": int((has_coords & ~has_date).sum()),
        "outside_mainland": int((has_coords & has_date & ~mainland).sum()),
        "negative_pfas_sum": int((raw["pfas_sum"] < 0).sum()),
        "measurements_after_2026_08_31_by_dataset": m.loc[dates > "2026-08-31", "dataset_name"].value_counts().to_dict(),
        "recalculation_matches": int(recalculated.sum()),
        "recalculation_mismatches_by_dataset": sample.loc[~recalculated, "dataset_name"].value_counts().to_dict(),
        "largest_10_datasets": m.nlargest(10, "pfas_sum")["dataset_name"].value_counts().to_dict(),
    }


def write_table(by_matrix):
    lines = [f"{matrix} & {int(r['rows']):,} & {r['unit']} & {100 * r['zero']:.1f}\\% & {r['mean_log']:.2f} \\\\"
             for matrix, r in by_matrix.iterrows()]
    (GENERATED / "table_matrices.tex").write_text("\n".join(lines + [BOTTOM]) + "\n")


def plot_map(df: pd.DataFrame) -> None:
    """Where the samples are and how high: mean log level per location, and the target's distribution per matrix."""
    y = np.log1p(df["pfas_sum"].astype(float))
    places = pd.DataFrame({"lat": df["lat"], "lon": df["lon"], "y": y}).groupby(["lat", "lon"], as_index=False)["y"].mean()
    places = places.sort_values("y")  # high levels drawn last, on top
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.1), gridspec_kw={"width_ratios": [1, 1.05]})
    points = axes[0].scatter(places["lon"], places["lat"], c=places["y"], s=0.6, cmap="viridis", vmin=0, vmax=6,
                             linewidths=0, rasterized=True)
    axes[0].set_aspect(1 / np.cos(np.radians(46.5)))
    axes[0].axis("off")
    axes[0].set_title(f"Mean log(1 + y) at {len(places):,} locations", fontsize=9, loc="left")
    bar = fig.colorbar(points, ax=axes[0], shrink=0.7, pad=0.02)
    bar.ax.tick_params(labelsize=7)
    bar.set_label("mean log(1 + y)", fontsize=7)
    for matrix in df["matrix"].astype(str).value_counts().index[:5]:
        values = np.sort(y[df["matrix"].astype(str) == matrix].to_numpy())
        axes[1].plot(values, np.arange(1, len(values) + 1) / len(values) * 100, linewidth=1.5, label=matrix)
    axes[1].set_xlabel("log(1 + pfas_sum)")
    axes[1].set_ylabel("Share of samples at or below (%)")
    axes[1].set_title("Distribution per matrix", fontsize=9, loc="left")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "data_map.png", dpi=200)
    plt.close(fig)


def plot_distance(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """Share of samples with detected PFAS by the distance to the nearest source site of any group, per water matrix."""
    nearest = df[[c for c in feature_cols if c.endswith("_distance_min")]].min(axis=1)
    bands = pd.cut(nearest, [0, 2, 5, 10, 25, np.inf], right=False, labels=["<2", "2-5", "5-10", "10-25", ">25"])
    detected = df["pfas_sum"] > 0
    out = {}
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for matrix in ["Surface water", "Groundwater", "Drinking water", "Wastewater"]:
        rows = df["matrix"].astype(str) == matrix
        share = detected[rows].groupby(bands[rows], observed=False).mean() * 100
        out[matrix] = {str(k): round(float(v), 1) for k, v in share.items()}
        ax.plot(share.index.astype(str), share.to_numpy(), marker="o", markersize=3, linewidth=1.8, label=matrix,
                color=f"C{['Surface water', 'Groundwater', 'Drinking water', 'Sediment', 'Wastewater'].index(matrix)}")  # as in plot_map
    out["rows_per_band"] = {str(k): int(v) for k, v in bands.value_counts(sort=False).items()}
    ax.set_xlabel("Distance to the nearest source site of any group (km)")
    ax.set_ylabel("Samples with PFAS > 0 (%)")
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "data_distance.png", dpi=200)
    plt.close(fig)
    return out


def plot_data(by_matrix, per_year):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [1.1, 1]})
    top = by_matrix.head(6)[::-1]
    axes[0].barh(top.index, top["zero"] * 100, color=GRAY, height=0.55, label="pfas_sum = 0")
    axes[0].barh(top.index, (1 - top["zero"]) * 100, left=top["zero"] * 100, color=BLUE, height=0.55,
                 label="pfas_sum > 0")
    axes[0].set_xlabel("Share of samples (%)")
    axes[0].set_title("Detections per matrix", fontsize=9, loc="left")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.45), ncol=2, fontsize=7.5)
    axes[0].grid(axis="y", visible=False)
    axes[1].plot(per_year.index, per_year["nonzero_share"] * 100, color=BLUE, linewidth=2, marker="o",
                 markersize=3)
    axes[1].set_ylabel("Samples with PFAS > 0 (%)")
    axes[1].set_title("Share of detections per year", fontsize=9, loc="left")
    axes[1].set_ylim(0, None)
    fig.savefig(FIGURES / "data_overview.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--substances", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="the raw PDH export of the publication (gs://pfas-trace-raw)")
    parser.add_argument("--models", action="store_true", help="also refit the reference for the model checks")
    parser.add_argument("--geography", action="store_true", help="also run the geography checks of the reference")
    parser.add_argument("--controls", action="store_true", help="also run the region, temporal and ICPE controls")
    parser.add_argument("--label", action="store_true", help="also fit the reference with a per-chemical-style label")
    parser.add_argument("--neighbours", action="store_true", help="also score the nearest-measurements baseline")
    parser.add_argument("--eu20", action="store_true", help="also refit the reference on the EU-20 PFAS sum")
    parser.add_argument("--champion-geography", action="store_true", help="also refit the champion without sources")
    parser.add_argument("--hit-rate", action="store_true", help="also compute the hit rates (reads MLflow)")
    args = parser.parse_args()
    main(args.features, args.substances, args.raw, args.models, args.geography, args.controls, args.label,
         args.neighbours, args.eu20, args.champion_geography, args.hit_rate)
