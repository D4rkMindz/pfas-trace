"""Numbers, tables and figures of the DSPRO2 report (docs/report/main.tex).

Reproduces the evaluation of the logged MLflow runs on one shared footing and writes
`generated/results.json`, `generated/*.tex` and `figures/*.pdf`. Nothing is logged to MLflow.

- Feature table: the BigQuery snapshot the CNN runs used (729,166 rows), passed as `--features`.
- CNNs: test predictions downloaded from the runs `simple-1d-cnn` and `optimized-cnn`
  (`evaluation/test_predictions.parquet`), passed as `--runs` (one folder per run name).
- Baselines: the logged runs `dummy-mean` and `hist-gradient-boosting` used an older table
  (741,616 rows), so they are refitted here with the logged settings on the CNNs' split.
- Uncertainty: 95% percentile bootstrap over test stations (stations are the sampling unit).

    uv run python docs/report/analysis.py \
        --features data/bigquery/pfas-trace.pfas_import.pfas_features.1795171302219.parquet \
        --runs /path/to/downloaded/runs
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from pfas_trace.model import preprocessing

HERE = Path(__file__).parent
FIGURES, GENERATED = HERE / "figures", HERE / "generated"
N_BOOT, SEED = 1000, 42
# \bottomrule lives in the generated file: after \input in a tabular it would be a misplaced \noalign.
BOTTOM = "\\bottomrule"

# Reference palette of the dataviz method, light mode: text inks, gray reference, 3 categorical slots.
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
COLORS = {"Dummy (mean)": GRAY, "Gradient boosting": "#257de0", "Simple1DCNN": "#f47230", "OptimizedCNN": "#00b894"}
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 150,
})


def metrics(y, p):
    err = p - y
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": float(1 - (err ** 2).sum() / ss_tot)}


def station_bootstrap(y, p, stations, n=N_BOOT, seed=SEED):
    """95% percentile CI of RMSE, MAE and R² from resampling whole test stations."""
    codes, uniques = pd.factorize(stations)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniques) + 1))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        picked = rng.integers(0, len(uniques), len(uniques))
        idx = np.concatenate([order[bounds[s]:bounds[s + 1]] for s in picked])
        draws.append(metrics(y[idx], p[idx]))
    frame = pd.DataFrame(draws)
    return {f"{k}_ci": [float(frame[k].quantile(0.025)), float(frame[k].quantile(0.975))] for k in frame}


def main(features_path: Path, runs: Path) -> None:
    FIGURES.mkdir(exist_ok=True)
    GENERATED.mkdir(exist_ok=True)
    df = pd.read_parquet(features_path)
    assert len(df) == 729_166, f"expected the 729,166-row snapshot of the CNN runs, got {len(df)}"
    feature_cols = [c for c in df.columns if c.endswith(tuple(f"_{s}" for s in preprocessing.SOURCE_FEATURE_SUFFIXES))]
    assert len(feature_cols) == 80, len(feature_cols)

    fit_df, val_df, test_df = preprocessing.train_val_test(df, test_size=0.2, val_size=0.1, random_state=42)
    # The logged predictions are sorted by date; sort both sides by the same key. Rows that tie on it
    # share coordinates, matrix and label, so they have identical inputs and predictions.
    key = ["name", "date", "matrix", "lat", "lon", "pfas_sum"]
    test_df = test_df.sort_values(key, kind="mergesort").reset_index(drop=True)
    train_df = pd.concat([fit_df, val_df], ignore_index=True)  # the baselines train on all non-test stations
    y_train, y_test = preprocessing.log_target(train_df).astype(float), preprocessing.log_target(test_df).astype(float)

    preds = {}
    for run, label in [("simple-1d-cnn", "Simple1DCNN"), ("optimized-cnn", "OptimizedCNN")]:
        p = (pd.read_parquet(runs / run / "evaluation" / "test_predictions.parquet")
             .sort_values(key, kind="mergesort").reset_index(drop=True))
        # The downloaded predictions must be exactly this split, row for row.
        assert (p["name"].to_numpy() == test_df["name"].to_numpy()).all(), f"{run}: test rows differ"
        assert np.allclose(p["y_true"].to_numpy(), y_test, atol=1e-5)
        preds[label] = p["y_pred"].to_numpy(dtype=float)
        if label == "OptimizedCNN":
            p_nonzero = p["p_nonzero"].to_numpy(dtype=float)

    dummy = DummyRegressor(strategy="mean").fit(train_df[feature_cols], y_train)
    hgb = HistGradientBoostingRegressor(random_state=42, max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                        early_stopping=True).fit(train_df[feature_cols], y_train)
    preds = {"Dummy (mean)": dummy.predict(test_df[feature_cols]),
             "Gradient boosting": hgb.predict(test_df[feature_cols]), **preds}

    stations = test_df["name"].to_numpy()
    results = {"rows": {"all": len(df), "fit": len(fit_df), "val": len(val_df), "test": len(test_df),
                        "train_stations": int(train_df["name"].nunique()),
                        "test_stations": int(test_df["name"].nunique())},
               "models": {}}
    for label, p in preds.items():
        results["models"][label] = {**metrics(y_test, p), **station_bootstrap(y_test, p, stations)}
    # Reference rows of the midterm: always 0, and the station-mean ceiling (the best any model can do
    # whose inputs are constant per station; it uses the test labels, so it is not a model).
    station_mean = pd.Series(y_test).groupby(stations).transform("mean").to_numpy()
    results["reference"] = {"Always 0": metrics(y_test, np.zeros_like(y_test)),
                            "Station-mean ceiling": metrics(y_test, station_mean)}
    results["optimized_cnn_detection"] = {
        "auc": float(roc_auc_score(y_test > 0, p_nonzero)),
        "test_zero_share": float((y_test == 0).mean()),
        "hgb_iterations": int(hgb.n_iter_),
    }

    # Coordinate leakage: test rows whose coordinates also occur in training (same features).
    train_coords = set(zip(train_df["lat"].round(6), train_df["lon"].round(6)))
    shared = np.array([c in train_coords for c in zip(test_df["lat"].round(6), test_df["lon"].round(6))])
    results["leakage"] = {"shared_rows": int(shared.sum()), "shared_share": float(shared.mean()),
                          "by_model": {label: {"shared": metrics(y_test[shared], p[shared]),
                                               "unseen": metrics(y_test[~shared], p[~shared])}
                                       for label, p in preds.items()}}

    # Per matrix (test RMSE), only matrices with at least 100 test rows.
    per_matrix = (pd.DataFrame({"matrix": test_df["matrix"].astype(str), "y": y_test, **preds})
                  .groupby("matrix")
                  .apply(lambda g: pd.Series({"rows": len(g), **{m: float(np.sqrt(((g[m] - g["y"]) ** 2).mean()))
                                                                  for m in preds}}), include_groups=False)
                  .sort_values("rows", ascending=False))
    per_matrix = per_matrix[per_matrix["rows"] >= 100]
    results["per_matrix"] = per_matrix.to_dict(orient="index")

    # Data description numbers.
    target = np.log1p(df["pfas_sum"])
    year = pd.to_datetime(df["date"]).dt.year
    results["data"] = {
        "stations": int(df["name"].nunique()), "locations": int(df[["lat", "lon"]].drop_duplicates().shape[0]),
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

    (GENERATED / "results.json").write_text(json.dumps(results, indent=2, default=str))
    write_tables(results, per_matrix, by_matrix)
    plot_models(results)
    plot_per_matrix(per_matrix)
    plot_data(by_matrix, per_year)
    plot_history(runs / "optimized-cnn" / "history" / "epochs.csv")
    plot_scatter(y_test, preds["OptimizedCNN"])
    print(json.dumps({k: results[k] for k in ("rows", "reference", "optimized_cnn_detection")}, indent=2))
    print(pd.DataFrame(results["models"]).T.round(3).to_string())
    print({k: v for k, v in results["leakage"].items() if k != "by_model"})


def fmt_ci(m, key):
    lo, hi = m[f"{key}_ci"]
    # +0.0 and the replace keep a rounded -0.000 from printing a sign
    return f"{m[key] + 0.0:.3f} \\scriptsize[{lo:.3f}, {hi:.3f}]".replace("-0.000", "0.000")


def write_tables(results, per_matrix, by_matrix):
    rows = [f"{label} & {fmt_ci(m, 'rmse')} & {fmt_ci(m, 'mae')} & {fmt_ci(m, 'r2')} \\\\"
            for label, m in results["models"].items()]
    ref = [f"\\textit{{{label}}} & {m['rmse']:.3f} & {m['mae']:.3f} & {m['r2']:.3f} \\\\"
           for label, m in results["reference"].items()]
    (GENERATED / "table_models.tex").write_text("\n".join(rows + ["\\midrule"] + ref + [BOTTOM]) + "\n")

    models = list(results["models"])
    lines = []
    for matrix, r in per_matrix.iterrows():
        best = min(models, key=lambda m: r[m])
        cells = [f"\\textbf{{{r[m]:.2f}}}" if m == best else f"{r[m]:.2f}" for m in models]
        lines.append(f"{matrix} & {int(r['rows']):,} & " + " & ".join(cells) + " \\\\")
    (GENERATED / "table_per_matrix.tex").write_text("\n".join(lines + [BOTTOM]).replace(",", "'") + "\n")

    lines = [f"{matrix} & {int(r['rows']):,} & {r['unit']} & {100 * r['zero']:.1f}\\% & {r['mean_log']:.2f} \\\\"
             for matrix, r in by_matrix.iterrows()]
    (GENERATED / "table_matrices.tex").write_text("\n".join(lines + [BOTTOM]).replace(",", "'") + "\n")

    lk = results["leakage"]["by_model"]
    lines = [f"{label} & {v['shared']['rmse']:.3f} & {v['unseen']['rmse']:.3f} & "
             f"{v['shared']['r2']:.3f} & {v['unseen']['r2']:.3f} \\\\" for label, v in lk.items()]
    (GENERATED / "table_leakage.tex").write_text("\n".join(lines + [BOTTOM]) + "\n")


def plot_models(results):
    labels = list(results["models"])
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2))
    for ax, key, title in [(axes[0], "rmse", "RMSE (lower is better)"), (axes[1], "r2", "R² (higher is better)")]:
        vals = [results["models"][m][key] for m in labels]
        lo = [v - results["models"][m][f"{key}_ci"][0] for m, v in zip(labels, vals)]
        hi = [results["models"][m][f"{key}_ci"][1] - v for m, v in zip(labels, vals)]
        ax.barh(labels, vals, color=[COLORS[m] for m in labels], height=0.55, edgecolor="white", linewidth=2)
        ax.errorbar(vals, labels, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for y, v in enumerate(vals):
            ax.text(v + max(hi) + 0.02 * max(vals), y, f"{v + 0.0:.3f}".replace("-0.000", "0.000"), va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=9, loc="left")
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.25)
    axes[1].set_yticklabels([])
    fig.savefig(FIGURES / "model_comparison.pdf")
    plt.close(fig)


def plot_per_matrix(per_matrix):
    models = [m for m in COLORS if m in per_matrix.columns]
    x = np.arange(len(per_matrix))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for i, m in enumerate(models):
        ax.bar(x + (i - (len(models) - 1) / 2) * width, per_matrix[m], width * 0.9, label=m, color=COLORS[m])
    ax.set_xticks(x, [f"{name.replace(' ', chr(10))}\n(n={int(r):,})".replace(",", "'") for name, r in per_matrix["rows"].items()],
                  fontsize=7.5)
    ax.set_ylabel("Test RMSE, log1p scale")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper left", fontsize=7.5, bbox_to_anchor=(0, 1.15))
    fig.savefig(FIGURES / "per_matrix.pdf")
    plt.close(fig)


def plot_data(by_matrix, per_year):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [1.1, 1]})
    top = by_matrix.head(6)[::-1]
    axes[0].barh(top.index, top["zero"] * 100, color=GRAY, height=0.55, label="pfas_sum = 0")
    axes[0].barh(top.index, (1 - top["zero"]) * 100, left=top["zero"] * 100, color="#257de0", height=0.55,
                 label="pfas_sum > 0")
    axes[0].set_xlabel("Share of samples (%)")
    axes[0].set_title("Detections per matrix", fontsize=9, loc="left")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.45), ncol=2, fontsize=7.5)
    axes[0].grid(axis="y", visible=False)
    axes[1].plot(per_year.index, per_year["nonzero_share"] * 100, color="#257de0", linewidth=2, marker="o",
                 markersize=3)
    axes[1].set_ylabel("Samples with PFAS > 0 (%)")
    axes[1].set_title("Share of detections per year", fontsize=9, loc="left")
    axes[1].set_ylim(0, None)
    fig.savefig(FIGURES / "data_overview.pdf")
    plt.close(fig)


def plot_history(path):
    h = pd.read_csv(path)
    best = int(h.loc[h["val_rmse"].idxmin(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2))
    axes[0].plot(h["epoch"], h["train_loss"], color="#257de0", linewidth=2, label="train")
    axes[0].plot(h["epoch"], h["val_loss"], color="#f47230", linewidth=2, label="validation")
    axes[0].set_title("Hurdle loss (BCE + level MSE)", fontsize=9, loc="left")
    axes[0].legend(fontsize=7.5)
    axes[1].plot(h["epoch"], h["val_rmse"], color="#f47230", linewidth=2)
    axes[1].axvline(best, color=INK2, linewidth=1, linestyle="--")
    axes[1].text(best + 0.5, h["val_rmse"].max(), f"best epoch {best}", fontsize=7.5, va="top", color=INK2)
    axes[1].set_title("Validation RMSE (early stopping)", fontsize=9, loc="left")
    for ax in axes:
        ax.set_xlabel("Epoch")
    fig.savefig(FIGURES / "optimized_cnn_history.pdf")
    plt.close(fig)


def plot_scatter(y, p):
    fig, ax = plt.subplots(figsize=(3.1, 2.8))
    hb = ax.hexbin(y, p, gridsize=45, bins="log", cmap="Blues", mincnt=1, linewidths=0)
    lim = max(y.max(), p.max())
    ax.plot([0, lim], [0, lim], color=INK2, linewidth=1, linestyle="--")
    ax.set_xlabel("Observed log1p(pfas_sum)")
    ax.set_ylabel("Predicted")
    ax.grid(False)
    fig.colorbar(hb, ax=ax, label="Test rows (log)")
    fig.savefig(FIGURES / "optimized_cnn_scatter.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    main(args.features, args.runs)
