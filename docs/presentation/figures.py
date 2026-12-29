"""Figures of the final presentation (benchmark v6), written to docs/presentation/figures/.

- spider_scorecard.png: champion, best transformer and dummy on six metrics, outward is better
- spider_water_types.png: skill against the dummy per water type
- label_rates.png: green and PFAS rate of the green label, every model, with the 80/80 rule
- bootstrap.png: test RMSE difference to the champion with a 95% interval over test stations
- level_confusion.png: measured against predicted map level of the champion, water samples
- leakage.png: test RMSE at coordinates seen in training against unseen ones
- metrics_errors.png, metrics_label_cost.png: the benchmark's test metrics, training time and parameters per model
- learning_curves.png: train and validation loss of the models that log them
- champion_learning_curves.png: train and validation loss of the champion's boosting parts, most-detected chemicals
- users.png: time to answer 100 requests one by one and in one batch
- accuracy_vs_latency.png: test RMSE against single-request latency, with the Pareto front

Reads the v6 runs, their `evaluation/test_predictions.parquet`, the champion model and the tables of the run
`benchmark-v6` from MLflow (nothing is logged or rerun) and the feature table for the training coordinates.
`make presentation` runs it and exports the draw.io diagrams next to the figures:

    uv run python docs/presentation/figures.py --features data/features.parquet

With `--report` it writes print-sized copies of the report's result figures to docs/report/figures/ instead,
without the slide footnotes (the report's captions carry them), and prints a station bootstrap of the label rates.
"""
import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D, ScaledTranslation
from sklearn.isotonic import IsotonicRegression

from pfas_trace.api.snapshot import WATER_THRESHOLDS, WATER_UNIT
from pfas_trace.api.story import levels
from pfas_trace.config import settings
from pfas_trace.model import preprocessing
from pfas_trace.model.analysis import paired_station_bootstrap
from pfas_trace.model.chemicals import MIN_RATE

OUT = Path(__file__).parent / "figures"
REPORT = Path(__file__).parents[1] / "report" / "figures"
# Report figure sizes in inches: printed at the text width (6.3 in), their 8-10 pt text stays at 7 pt or more.
REPORT_SIZES = {"label_rates": (6.2, 4.0), "bootstrap": (6.8, 3.0), "leakage": (5.6, 3.4),
                "learning_curves": (7.2, 4.4), "champion_learning_curves": (7.2, 5.6),
                "level_confusion": (4.8, 4.0), "accuracy_vs_latency": (6.6, 4.2)}
BENCHMARK = "v6"
CHAMPION, RIVAL = "hist-gradient-boosting-per-chemical", "optimized-source-transformer-per-chemical"
DUMMY, REFERENCE = "dummy-per-chemical", "hist-gradient-boosting+matrix+year"
SHORT = {
    DUMMY: "Dummy", REFERENCE: "HGB, sum (reference)", CHAMPION: "HGB per chemical (champion)",
    "simple-cnn-per-chemical": "Simple CNN", "optimized-cnn-per-chemical": "Optimized CNN",
    "source-transformer-per-chemical": "Source transformer", "facility-transformer-per-chemical": "Facility transformer",
    RIVAL: "Optimized source transformer",
}
# Short labels of the blank slide figures, large enough to read from the back row.
ABBR = {
    DUMMY: "D", REFERENCE: "HGBsum", CHAMPION: "HGBchem", "simple-cnn-per-chemical": "S-CNN",
    "optimized-cnn-per-chemical": "O-CNN", "source-transformer-per-chemical": "S-T",
    "facility-transformer-per-chemical": "F-T", RIVAL: "OS-T",
}
ABBR_SIZE = 13
ERRORS = [("rmse", "RMSE of the served sum (lower is better)", False, "RMSE_served_sum"),
          ("own_panel_rmse", "RMSE over each sample's own panel (lower is better)", False, "RMSE_own_panel"),
          ("mae", "MAE of the served sum (lower is better)", False, "MAE_served_sum"),
          ("r2", "R² of the served sum (higher is better)", True, "R2_served_sum")]
PARTS = ("analyzed-here", "detected", "level")  # file names of the champion's three boosting parts per chemical
MIN_ROWS = 300  # water types with fewer test rows stay off the spider plot
TOP_CHEMICALS = 3  # chemicals in the champion's learning curves, by test detections

# Reference palette of the dataviz method (as docs/report/analysis.py): a colour follows the model on every slide.
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
COLOR = {CHAMPION: "#257de0", RIVAL: "#f47230", REFERENCE: "#00b894"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def color(name: str) -> str:
    return COLOR.get(name, GRAY)


def save(fig: plt.Figure, path: Path, transparent: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, transparent=transparent)
    plt.close(fig)


def losses(ax: plt.Axes, name: str, train: np.ndarray | pd.Series, val: np.ndarray | pd.Series) -> None:
    """Train and validation loss in the model's colour (train lighter); grey models keep grey and black."""
    x_train = train.index if isinstance(train, pd.Series) else np.arange(len(train))
    x_val = val.index if isinstance(val, pd.Series) else np.arange(len(val))
    c = COLOR.get(name)
    ax.plot(x_train, np.asarray(train), color=c or GRAY, alpha=0.45 if c else 1, linewidth=2, linestyle=(0, (3, 1.5)),
            label="train")
    ax.plot(x_val, np.asarray(val), color=c or INK, linewidth=2, label="validation")


def loss_legend(name: str) -> plt.Figure:
    """The train and validation lines of `losses` in the model's colour, without a plot."""
    fig, ax = plt.subplots(figsize=(1.6, 0.6))
    losses(ax, name, np.array([]), np.array([]))
    ax.axis("off")
    ax.legend(loc="center", fontsize=ABBR_SIZE)
    return fig


def line_legend(lines: dict[str, dict]) -> plt.Figure:
    """Only a legend: one line per label, drawn in the style (Line2D keywords) it has in its blank figure."""
    fig, ax = plt.subplots(figsize=(1.6, 0.6))
    ax.axis("off")
    ax.legend([Line2D([], [], **style) for style in lines.values()], list(lines), loc="center", fontsize=ABBR_SIZE)
    return fig


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2)))


def load_runs() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The newest finished run per model of the benchmark (as 01_Benchmark.ipynb) and its test predictions."""
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    runs = mlflow.search_runs(
        experiment_names=[settings.MLFLOW_EXPERIMENT],
        filter_string=f"tags.benchmark = '{BENCHMARK}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    ).drop_duplicates("tags.mlflow.runName").set_index("tags.mlflow.runName")
    assert set(SHORT) <= set(runs.index), f"missing runs: {sorted(set(SHORT) - set(runs.index))}"
    runs = runs.loc[list(SHORT)]
    with tempfile.TemporaryDirectory() as tmp:
        preds = {name: pd.read_parquet(mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="evaluation/test_predictions.parquet", dst_path=f"{tmp}/{name}"))
            for name, run_id in runs["run_id"].items()}
    ref = preds[CHAMPION]
    for name, p in preds.items():  # every model scored the same test rows in the same order
        assert (p["name"].to_numpy() == ref["name"].to_numpy()).all(), f"{name}: test rows differ"
        assert np.array_equal(p["y_true"].to_numpy(), ref["y_true"].to_numpy()), f"{name}: targets differ"
    return runs, preds


def spider(ax: plt.Axes, labels: list[str], series: dict[str, list[float]], rlabel: float,
           dashed: tuple[str, ...] = ()) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles, labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0], ["0.2", "0.4", "0.6", "0.8", "1"], fontsize=7, color=INK2)
    ax.set_rlabel_position(rlabel)  # degrees, clockwise from the top
    ax.spines["polar"].set_color(GRID)
    ax.tick_params(axis="x", pad=16)
    for name, values in series.items():
        a, v = np.r_[angles, angles[:1]], np.r_[values, values[:1]]
        ax.plot(a, v, color=color(name), linewidth=2, linestyle="--" if name in dashed else "-", label=SHORT[name])
        if name not in dashed:
            ax.fill(a, v, color=color(name), alpha=0.10)
        ax.scatter(angles, values, s=28, color=color(name), edgecolor="white", linewidth=1.5, zorder=3)
    return angles


def spider_scorecard(runs: pd.DataFrame, blank: bool = False) -> plt.Figure:
    m = runs[["rmse", "own_panel_rmse", "mae", "r2", "green_ok", "pfas_ok"]]
    dummy = m.loc[DUMMY]
    labels = [""] * 6 if blank else ["RMSE\n(served sum)", "RMSE\n(own panel)", "MAE", "R²", "Green samples\nshown green",
                                     "PFAS samples\nnot shown green"]
    series = {name: [1 - m.at[name, "rmse"] / dummy["rmse"], 1 - m.at[name, "own_panel_rmse"] / dummy["own_panel_rmse"],
                     1 - m.at[name, "mae"] / dummy["mae"], max(m.at[name, "r2"], 0.0),
                     m.at[name, "green_ok"], m.at[name, "pfas_ok"]]
              for name in (DUMMY, RIVAL, CHAMPION)}
    fig, ax = plt.subplots(figsize=(7, 6.4), subplot_kw={"projection": "polar"})
    angles = spider(ax, labels, series, rlabel=150, dashed=(DUMMY,))
    for angle in angles[4:]:  # the 80/80 rule holds only on the two rates of the green label
        arc = np.linspace(angle - 0.15, angle + 0.15, 20)
        ax.plot(arc, np.full_like(arc, MIN_RATE), color=INK, linewidth=1.2, linestyle=(0, (2, 2)))
    if blank:
        return fig
    ax.annotate("80% rule", ((angles[4] + angles[5]) / 2, 0.93), fontsize=8, color=INK, ha="center", va="center")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.25, 1.15), fontsize=9)
    fig.text(0.5, 0.0, "Outward is better. Errors as skill against the dummy, 1 − error / dummy error; R² cut at 0. "
             "Test split, benchmark v6.", ha="center", fontsize=8, color=INK2)
    return fig


def spider_water_types(preds: dict[str, pd.DataFrame]) -> plt.Figure:
    y, matrix = preds[DUMMY]["y_true"].to_numpy(), preds[DUMMY]["matrix"].astype(str).to_numpy()
    counts = pd.Series(matrix).value_counts()
    kept = [m for m in counts.index if counts[m] >= MIN_ROWS and m != "Unknown"]
    dummy = {m: rmse(y[matrix == m], preds[DUMMY]["y_pred"].to_numpy()[matrix == m]) for m in kept}
    series = {name: [1 - rmse(y[matrix == m], preds[name]["y_pred"].to_numpy()[matrix == m]) / dummy[m] for m in kept]
              for name in (RIVAL, CHAMPION)}
    labels = [f"{m}\n{counts[m]:,} rows" for m in kept]
    fig, ax = plt.subplots(figsize=(7, 6.4), subplot_kw={"projection": "polar"})
    spider(ax, labels, series, rlabel=180)
    # Below 0 is worse than the dummy: the centre sits under the lowest value, the dummy is the ring at 0.
    low = min(-0.2, np.floor(min(min(v) for v in series.values()) * 10) / 10)
    ax.set_ylim(low, 0.6)
    ax.set_yticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"], fontsize=7, color=INK2)
    ring = np.linspace(0, 2 * np.pi, 200)
    ax.plot(ring, np.zeros_like(ring), color=INK2, linewidth=1.2, linestyle="--", label=SHORT[DUMMY])
    ax.legend(loc="upper left", bbox_to_anchor=(-0.25, 1.15), fontsize=9)
    fig.text(0.5, 0.0, "Skill against the dummy per water type, 1 − RMSE / dummy RMSE; outward is better, the dummy is 0. "
             f"Test split, types with {MIN_ROWS}+ rows.", ha="center", fontsize=8, color=INK2)
    return fig


BLANK_RATE_LABELS = {DUMMY: (0.672, 0.810, "left", False), REFERENCE: (0.759, 0.8444, "left", False),
                     CHAMPION: (0.8105, 0.816, "center", False), RIVAL: (0.7765, 0.8135, "center", False),
                     "simple-cnn-per-chemical": (0.754, 0.8072, "right", False),
                     "optimized-cnn-per-chemical": (0.7732, 0.7975, "center", False),
                     "source-transformer-per-chemical": (0.780, 0.7714, "left", False),
                     "facility-transformer-per-chemical": (0.744, 0.7898, "right", False)}


def label_rates(runs: pd.DataFrame, blank: bool = False, intervals: pd.DataFrame | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.add_patch(plt.Rectangle((MIN_RATE, MIN_RATE), 1, 1, color=COLOR[CHAMPION], alpha=0.06, linewidth=0))
    ax.axvline(MIN_RATE, color=INK2, linewidth=1, linestyle="--")
    ax.axhline(MIN_RATE, color=INK2, linewidth=1, linestyle="--")
    # (x, y, ha, leader line) in data coordinates; the CNNs and the best transformer sit close together.
    labels = {DUMMY: (0.672, 0.810, "left", False), REFERENCE: (0.759, 0.8444, "left", False),
              CHAMPION: (0.826, 0.832, "center", True), RIVAL: (0.785, 0.826, "center", True),
              "simple-cnn-per-chemical": (0.755, 0.8072, "right", False),
              "optimized-cnn-per-chemical": (0.783, 0.796, "left", True),
              "source-transformer-per-chemical": (0.780, 0.7714, "left", False),
              "facility-transformer-per-chemical": (0.745, 0.7898, "right", False)}
    for name, r in runs.iterrows():
        passes = r["label_ok"] == 1 and r["val_label_ok"] == 1
        if intervals is not None and name in intervals.index:  # 95% intervals over resampled test stations
            i = intervals.loc[name]
            ax.errorbar(r["green_ok"], r["pfas_ok"], xerr=[[r["green_ok"] - i["green_low"]], [i["green_high"] - r["green_ok"]]],
                        yerr=[[r["pfas_ok"] - i["pfas_low"]], [i["pfas_high"] - r["pfas_ok"]]],
                        fmt="none", ecolor=color(name), alpha=0.45, linewidth=1, zorder=2)
        ax.scatter(r["green_ok"], r["pfas_ok"], s=70, marker="D" if name == REFERENCE else "o", zorder=3,
                   facecolor=color(name) if passes else "white", edgecolor=color(name), linewidth=2)
        x, y, ha, leader = (BLANK_RATE_LABELS if blank else labels)[name]
        text = ABBR[name] if blank else (
            SHORT[name].replace(" (champion)", "\n(champion)").replace("source transformer", "source\ntransformer"))
        ax.annotate(text, (r["green_ok"], r["pfas_ok"]), xytext=(x, y), fontsize=ABBR_SIZE if blank else 8.5,
                    ha=ha, va="center",
                    fontweight="bold" if name == CHAMPION else "normal",
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8, shrinkA=2, shrinkB=6) if leader else None)
    ax.set_xlim(0.64, 0.85)
    ax.set_ylim(0.76, 0.855)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.text(0.847, 0.852, "both ≥ 80%", ha="right", va="top", fontsize=8.5, color=INK2)
    if blank:
        return fig
    ax.set_xlabel("Green samples shown green (test)")
    ax.set_ylabel("PFAS samples not shown green (test)")
    fig.text(0.5, -0.02, "Filled: both rates ≥ 80% on validation and test, the champion rule. "
             "The reference predicts the sum directly and is never a candidate.", ha="center", fontsize=8, color=INK2)
    return fig


def bootstrap(preds: dict[str, pd.DataFrame]) -> tuple[plt.Figure, pd.DataFrame]:
    ref = preds[CHAMPION]
    y, stations, champion = ref["y_true"].to_numpy(float), ref["name"].to_numpy(), ref["y_pred"].to_numpy(float)
    rows = []
    for name, p in preds.items():
        if name in (CHAMPION, DUMMY):
            continue
        draws = paired_station_bootstrap(y, p["y_pred"].to_numpy(float), champion, stations)["rmse"]
        rows.append({"name": name, "diff": rmse(y, p["y_pred"].to_numpy(float)) - rmse(y, champion),
                     "low": draws.quantile(0.025), "high": draws.quantile(0.975)})
    table = pd.DataFrame(rows).sort_values("diff", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvline(0, color=COLOR[CHAMPION], linewidth=1.5)
    for i, r in table.iterrows():
        ax.plot([r["low"], r["high"]], [i, i], color=color(r["name"]), linewidth=2, solid_capstyle="round")
        ax.scatter(r["diff"], i, s=60, color=color(r["name"]), edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(1.02, i, f"{r['diff']:+.3f}  [{r['low']:+.3f}, {r['high']:+.3f}]", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(table)), [SHORT[n] for n in table["name"]])
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    ax.set_xlabel("Test RMSE minus the champion's (log1p scale): right of the line is worse")
    fig.text(0.5, -0.04, "Paired bootstrap over 1,000 resamples of whole test stations, 95% interval. "
             "An interval that crosses the line is no clear difference. The dummy (+0.48) is left out.",
             ha="center", fontsize=8, color=INK2)
    return fig, table


def level_confusion(preds: dict[str, pd.DataFrame], units: pd.Series, runs: pd.DataFrame) -> plt.Figure:
    p = preds[CHAMPION]
    detected, green = p["y_true"].to_numpy() > 0, ~p["present"].to_numpy(bool)
    # The green label is `present`: its rates must be the logged ones.
    assert np.isclose(green[~detected].mean(), runs.at[CHAMPION, "green_ok"], atol=1e-6)
    assert np.isclose((~green[detected]).mean(), runs.at[CHAMPION, "pfas_ok"], atol=1e-6)
    water = (p["matrix"].astype(str).map(units) == WATER_UNIT).to_numpy()
    true = levels(p["pfas_sum"].to_numpy(float)[water], WATER_THRESHOLDS)
    value = np.expm1(p["y_pred"].to_numpy(float)[water]).clip(min=0)
    pred = np.where(green[water], 1, np.maximum(levels(value, WATER_THRESHOLDS), 2))  # not green: at least level 2
    counts = pd.crosstab(true, pred).reindex(index=[1, 2, 3, 4], columns=[1, 2, 3, 4], fill_value=0)
    share = counts.div(counts.sum(axis=1), axis=0)
    names = ["1 Below\ndetection", "2 Detected\n< 100 ng/l", "3 Elevated\n100–500 ng/l", "4 High\n> 500 ng/l"]
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.imshow(share.to_numpy(), cmap=LinearSegmentedColormap.from_list("blue", ["#ffffff", COLOR[CHAMPION]]),
              vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            s = share.iat[i, j]
            ax.text(j, i, f"{s:.0%}\n{counts.iat[i, j]:,}", ha="center", va="center", fontsize=9,
                    color="white" if s > 0.55 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(4), names, fontsize=8.5)
    ax.set_yticks(range(4), names, fontsize=8.5)
    ax.set_xlabel("Predicted level")
    ax.set_ylabel("Measured level")
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    fig.text(0.5, -0.03, f"Champion, {water.sum():,} water samples of the test split. Each row adds up to 100%. "
             "Level 1 is the green label.", ha="center", fontsize=8, color=INK2)
    return fig


def leakage(preds: dict[str, pd.DataFrame], features: pd.DataFrame, blank: bool = False) -> tuple[plt.Figure, float]:
    fit, val, test = preprocessing.train_val_test(features)
    assert set(test["name"]) == set(preds[CHAMPION]["name"]), "the feature table does not give the runs' split"
    seen_coords = set(zip(pd.concat([fit, val])["lat"].round(6), pd.concat([fit, val])["lon"].round(6)))
    ref = preds[CHAMPION]
    seen = np.array([c in seen_coords for c in zip(ref["lat"].round(6), ref["lon"].round(6))])
    y = ref["y_true"].to_numpy(float)
    table = pd.DataFrame({name: {"seen": rmse(y[seen], p["y_pred"].to_numpy(float)[seen]),
                                 "unseen": rmse(y[~seen], p["y_pred"].to_numpy(float)[~seen])}
                          for name, p in preds.items()}).T.sort_values("unseen", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (name, r) in enumerate(table.iterrows()):
        ax.plot([r["seen"], r["unseen"]], [i, i], color=GRID, linewidth=3, solid_capstyle="round", zorder=1)
        ax.scatter(r["seen"], i, s=60, color=color(name), edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter(r["unseen"], i, s=60, facecolor="white", edgecolor=color(name), linewidth=2, zorder=3)
    ax.set_yticks(range(len(table)), [(ABBR if blank else SHORT)[n] for n in table.index],
                  fontsize=ABBR_SIZE if blank else None)
    ax.grid(axis="y", visible=False)
    if blank:
        return fig, seen.mean()
    ax.scatter([], [], s=60, color=INK2, label=f"coordinates also in training ({seen.mean():.0%} of rows)")
    ax.scatter([], [], s=60, facecolor="white", edgecolor=INK2, linewidth=2, label="coordinates never seen in training")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_xlabel("Test RMSE (log1p scale, lower is better)")
    fig.text(0.5, -0.04, "Test stations share no name with training, but some share coordinates (and so all inputs) "
             "with a training station. The gap is what a model gains at a place it has seen; the dummy has none.", ha="center", fontsize=8, color=INK2)
    return fig, seen.mean()


def load_benchmark() -> dict[str, pd.DataFrame]:
    """The tables 01_Benchmark.ipynb logged in its newest run `benchmark-{BENCHMARK}`, indexed by model."""
    runs = mlflow.search_runs(experiment_names=[settings.MLFLOW_EXPERIMENT], order_by=["attributes.start_time DESC"],
                              filter_string=f"tags.benchmark_of = '{BENCHMARK}' and attributes.status = 'FINISHED'")
    assert len(runs), f"no finished run benchmark-{BENCHMARK}: run notebooks/benchmark/01_Benchmark.ipynb first"
    with tempfile.TemporaryDirectory() as tmp:
        folder = mlflow.artifacts.download_artifacts(run_id=runs.iloc[0]["run_id"], artifact_path="tables", dst_path=tmp)
        return {name: pd.read_csv(f"{folder}/{name}.csv").set_index("model")
                for name in ("accuracy_and_training", "latency", "users")}


def bars(ax: plt.Axes, values: pd.Series, title: str, fmt: str | None, higher_is_better: bool,
         reference: float | None = None) -> None:
    """One bar per model, the best at the top, each in its model's colour."""
    values = values.dropna().sort_values(ascending=higher_is_better)
    y = np.arange(len(values))
    ax.barh(y, values.to_numpy(), color=[color(n) for n in values.index], height=0.6)
    for i, v in enumerate(values if fmt else []):
        ax.annotate(fmt.format(v), (max(v, 0), i), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    if reference is not None:  # behind the value labels, whose white box hides it
        ax.axvline(reference, color=INK2, linestyle="--", linewidth=1, zorder=1)
    ax.set_yticks(y, [SHORT[n] for n in values.index], fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.22)


def metrics_errors(results: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5))
    dummy = results.loc[DUMMY]
    for ax, (column, title, higher, _) in zip(axes.flat, ERRORS):
        bars(ax, results[column], title, "{:.3f}", higher, None if higher else dummy[column])
    fig.text(0.5, -0.01, "Test split, log1p scale. Dashed: the dummy. The reference predicts the sum directly, so it "
             "has no own-panel RMSE.", ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def error_metric(results: pd.DataFrame, column: str, higher: bool) -> plt.Figure:
    """One error metric of metrics_errors for a slide: each model's name inside its bar, after it when it does not fit."""
    fig, ax = plt.subplots(figsize=(10, 5))
    bars(ax, results[column], "", None, higher, None if higher else results.at[DUMMY, column])
    ax.tick_params(axis="x", labelsize=13)
    ax.set_yticks([])
    fig.canvas.draw()  # fixes the axis limits, so a name can be measured against its bar
    renderer = fig.canvas.get_renderer()
    for i, (name, v) in enumerate(results[column].dropna().sort_values(ascending=higher).items()):
        text = ax.annotate(ABBR[name], (0, i), xytext=(8, 0), textcoords="offset points", va="center", fontsize=16,
                           color="white" if name in COLOR else INK, zorder=4)
        if text.get_window_extent(renderer).x1 + 8 > ax.transData.transform((max(v, 0), i))[0]:
            text.xy = (max(v, 0), i)
            text.set_color(INK)
    return fig


def metrics_label_cost(results: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5))
    bars(axes[0, 0], results["green_ok"], "Green samples shown green (test)", "{:.1%}", True, MIN_RATE)
    bars(axes[0, 1], results["pfas_ok"], "PFAS samples not shown green (test)", "{:.1%}", True, MIN_RATE)
    bars(axes[1, 0], results["train_time_s"], "Training time, seconds (lower is better)", "{:,.0f}", False)
    bars(axes[1, 1], results["parameters"], "Trainable parameters, neural models", "{:,.0f}", False)
    fig.text(0.5, -0.01, "Dashed: the 80% rule. Training time is wall-clock: the neural models on Apple MPS, the "
             "boosting on the CPU; the per-chemical boosting fits three models per chemical.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def learning_curves(results: pd.DataFrame, blank_dir: Path | None = None) -> plt.Figure:
    """All models in one figure; with blank_dir also one unlabelled file per model in it."""
    client = MlflowClient()

    def curve(run_id: str, key: str) -> pd.Series:
        return pd.Series({m.step: m.value for m in client.get_metric_history(run_id, key)}).sort_index()

    names = [n for n in SHORT if n not in (DUMMY, CHAMPION)]  # neither logs a loss per step
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4))
    for ax, name in zip(axes.flat, names):
        train, val = (curve(results.at[name, "run_id"], key) for key in ("train_loss", "val_loss"))
        assert len(train) and len(val), f"{name}: no loss history"
        losses(ax, name, train, val)
        if blank_dir:
            one, single = plt.subplots(figsize=(6, 4))
            losses(single, name, train, val)
            save(one, blank_dir / f"{name}.png", transparent=True)
        ax.set_title(SHORT[name], loc="left", fontsize=10, fontweight="bold" if name == RIVAL else "normal")
        ax.set_xlabel("iteration" if name == REFERENCE else "epoch", fontsize=8)
        ax.tick_params(labelsize=8)
    axes.flat[0].legend(fontsize=8)
    fig.text(0.5, -0.01, "Each panel has its own y-axis: the models minimise different losses. The neural models "
             "validate on 10% of the training stations and keep the epoch with the lowest validation RMSE; the "
             "boosting validates on a random 10% of its rows.", ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def champion_learning_curves(results: pd.DataFrame, blank_dir: Path | None = None) -> plt.Figure:
    """The top chemicals in one figure; with blank_dir also <chemical>/<part>.png without labels in it."""
    run_id = results.at[CHAMPION, "run_id"]
    model = mlflow.sklearn.load_model(f"models:/{MlflowClient().get_run(run_id).outputs.model_outputs[-1].model_id}")
    table = pd.read_csv(mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="evaluation/test_per_chemical.csv")).set_index("chemical")
    top = table["n_detected"].nlargest(TOP_CHEMICALS).index
    parts = [p for trio in model.parts_ for p in trio if not isinstance(p, float)]
    capped = sum(p.n_iter_ == p.max_iter for p in parts)
    titles = ("analysed here? (log loss)", "detected if analysed? (log loss)", "level if detected (half squared error)")
    fig, axes = plt.subplots(len(top), 3, figsize=(13, 2.6 * len(top)), squeeze=False)
    for row, chemical in zip(axes, top):
        for ax, part, title, file in zip(row, model.parts_[list(model.chemicals).index(chemical)], titles, PARTS):
            ax.set_title(f"{chemical}: {title}", loc="left", fontsize=9)
            ax.tick_params(labelsize=8)
            if isinstance(part, float):  # too few rows: the part predicts its training rate
                ax.text(0.5, 0.5, "too few rows: constant", ha="center", va="center", transform=ax.transAxes)
                continue
            # sklearn stores the negative loss per iteration (scoring="loss"), the first before any tree.
            losses(ax, CHAMPION, -np.asarray(part.train_score_), -np.asarray(part.validation_score_))
            if blank_dir:
                one, single = plt.subplots(figsize=(6, 4))
                losses(single, CHAMPION, -np.asarray(part.train_score_), -np.asarray(part.validation_score_))
                save(one, blank_dir / chemical / f"{file}.png", transparent=True)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("boosting iteration", fontsize=8)
    fig.text(0.5, -0.01, f"Champion, the {TOP_CHEMICALS} chemicals detected most often in the test split. Validation: "
             f"a random 10% of each model's rows, early stopping after 10 iterations without gain. {capped} of "
             f"{len(parts)} boosting models reach the cap of {parts[0].max_iter} iterations.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def bar_number(ax: plt.Axes, text: str, right: float, bottom: float, height_pt: float, fill: str) -> None:
    """The number as glyph outlines exactly height_pt tall, its ink ending at x=right and sitting on y=bottom."""
    path = TextPath((0, 0), text, size=1)
    ink = path.get_extents()
    to_bar = (Affine2D().translate(-ink.x1, -ink.y0).scale(height_pt / ink.height / 72) + ax.figure.dpi_scale_trans
              + ScaledTranslation(right, bottom, ax.transData))
    ax.add_patch(PathPatch(path, transform=to_bar, facecolor=fill, edgecolor="none", zorder=4))


def users(table: pd.DataFrame, blank: bool = False) -> plt.Figure:
    table = table.sort_values("100_one_by_one_ms")
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(10, 5))
    height = 0.38
    ax.set_ylim(-0.5, len(table) - 0.5)
    fig.subplots_adjust(bottom=0.2)  # fixed before the bar's height in points is read
    height_pt = ax.get_position().height * fig.get_figheight() * 72 * height / len(table)
    for offset, column, fill, ink, label in [(0.2, "100_one_by_one_ms", INK2, "white", "100 requests one by one"),
                                             (-0.2, "100_batched_ms", GRAY, INK, "100 requests in one batch")]:
        ax.barh(y + offset, table[column], height=height, color=fill, label=label)
        for i, v in enumerate(table[column] if blank else []):
            bar_number(ax, f"{v:.0f}" if v > 9 else f"{v:.1f}", v, i + offset - height / 2, height_pt, ink)
        for i, v in enumerate([] if blank else table[column]):
            ax.annotate(f"{v / 1000:.1f} s" if v >= 1000 else f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms",
                        (v, i + offset), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5,
                        color=INK2)
    names = ABBR if blank else SHORT
    ax.set_yticks(y, [names[n] for n in table.index], fontsize=ABBR_SIZE if blank else 8.5)
    for label in ax.get_yticklabels():
        label.set_fontweight("bold" if label.get_text() == names[CHAMPION] else "normal")
    ax.set_xscale("log")
    ax.grid(axis="y", visible=False)
    if blank:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=ABBR_SIZE - 2)
    else:
        ax.set_xlabel("time to answer 100 people, CPU (log scale)")
        ax.legend(loc="lower right", fontsize=8.5)
    ax.margins(x=0.15)
    return fig


def pareto_front(points: pd.DataFrame, x: str, y: str) -> pd.Index:
    """The points no other point beats on both axes (as 01_Benchmark.ipynb)."""
    keep = [i for i, p in points.iterrows()
            if not ((points[x] <= p[x]) & (points[y] <= p[y]) & ((points[x] < p[x]) | (points[y] < p[y]))).any()]
    return points.loc[keep].sort_values(x).index


_check = pd.DataFrame({"x": [1, 2, 3, 2], "y": [3, 1, 0.5, 2]}, index=list("abcd"))
assert list(pareto_front(_check, "x", "y")) == ["a", "b", "c"]  # d is slower and worse than b


def accuracy_vs_latency(results: pd.DataFrame, latency: pd.DataFrame, blank: bool = False) -> plt.Figure:
    fp32 = latency[latency["variant"] == "fp32"]["single_p50_ms"]
    points = results[["rmse", "label_ok", "val_label_ok"]].join(fp32).drop(index=DUMMY)
    front = pareto_front(points, "single_p50_ms", "rmse")
    # (x, y, ha, leader line) in data coordinates; the CNNs and the transformers sit close together near 0.5 ms.
    labels = {REFERENCE: (45, 1.355, "left", False), CHAMPION: (300, 1.485, "right", False),
              RIVAL: (0.6, 1.36, "left", True), "simple-cnn-per-chemical": (0.3, 1.60, "center", True),
              "optimized-cnn-per-chemical": (0.1, 1.49, "center", True),
              "source-transformer-per-chemical": (1.6, 1.51, "left", True),
              "facility-transformer-per-chemical": (1.2, 1.61, "left", True)}
    if blank:
        labels = {REFERENCE: (45, 1.355, "left", False), CHAMPION: (420, 1.49, "center", False),
                  RIVAL: (0.4, 1.41, "center", True), "simple-cnn-per-chemical": (0.35, 1.60, "center", True),
                  "optimized-cnn-per-chemical": (0.16, 1.531, "right", False),
                  "source-transformer-per-chemical": (1.0, 1.51, "left", True),
                  "facility-transformer-per-chemical": (1.0, 1.60, "left", True)}
    names, size = (ABBR, ABBR_SIZE) if blank else (SHORT, 8.5)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axhline(results.at[DUMMY, "rmse"], color=INK2, linestyle="--", linewidth=1)
    ax.annotate(names[DUMMY], (points["single_p50_ms"].min(), results.at[DUMMY, "rmse"]), xytext=(0, -4 if blank else -12),
                textcoords="offset points", fontsize=size if blank else 8, color=INK2, va="top" if blank else "baseline")
    ax.plot(points.loc[front, "single_p50_ms"], points.loc[front, "rmse"], color=INK2, linewidth=1.5, zorder=2,
            label="Pareto front: nothing is both faster and more accurate")
    for name, p in points.iterrows():
        passes = p["label_ok"] == 1 and p["val_label_ok"] == 1
        ax.scatter(p["single_p50_ms"], p["rmse"], s=70, marker="D" if name == REFERENCE else "o", zorder=3,
                   facecolor=color(name) if passes else "white", edgecolor=color(name), linewidth=2)
        x, y, ha, leader = labels[name]
        ax.annotate(names[name], (p["single_p50_ms"], p["rmse"]), xytext=(x, y), fontsize=size, ha=ha, va="center",
                    fontweight="bold" if name == CHAMPION else "normal",
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8, shrinkA=2, shrinkB=6) if leader else None)
    ax.set_xscale("log")
    ax.margins(x=0.25, y=0.12)
    if blank:
        return fig
    ax.legend(loc="center right", fontsize=8.5)
    ax.set_xlabel("single-request latency, median ms (CPU, log scale)")
    ax.set_ylabel("test RMSE, log1p scale (lower is better)")
    fig.text(0.5, -0.02, "Filled: the green label reaches 80/80, the champion rule. Dashed: the dummy. The reference "
             "predicts the sum directly and is never a candidate.", ha="center", fontsize=8, color=INK2)
    return fig


def label_bootstrap(preds: dict[str, pd.DataFrame], n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Both rates of every model's green label with 95% intervals over resampled test stations, and the paired
    difference of each rate to the champion's (as paired_station_bootstrap for the RMSE)."""
    ref = preds[CHAMPION]
    codes, uniques = pd.factorize(ref["name"])
    rng = np.random.default_rng(seed)
    draws = np.stack([np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
                      for _ in range(n_boot)])
    detected = ref["y_true"].to_numpy() > 0

    def rates(p: pd.DataFrame) -> dict[str, np.ndarray]:  # per resample: green shown green, PFAS not shown green
        right = p["present"].to_numpy(bool) == detected
        return {kind: (draws @ np.bincount(codes, weights=right & rows, minlength=len(uniques)))
                / (draws @ np.bincount(codes, weights=rows, minlength=len(uniques)))
                for kind, rows in (("green", ~detected), ("pfas", detected))}

    champion = rates(ref)
    table = []
    for name, p in preds.items():
        r, right = rates(p), p["present"].to_numpy(bool) == detected
        row = {"name": name}
        for kind, mask in (("green", ~detected), ("pfas", detected)):
            diff = r[kind] - champion[kind]
            row |= {kind: right[mask].mean(), f"{kind}_low": np.quantile(r[kind], 0.025),
                    f"{kind}_high": np.quantile(r[kind], 0.975),
                    f"{kind}_diff_low": np.quantile(diff, 0.025), f"{kind}_diff_high": np.quantile(diff, 0.975)}
        table.append(row)
    return pd.DataFrame(table).set_index("name")


def calibration(p: pd.DataFrame) -> pd.DataFrame:
    """Mean measured against mean predicted log1p value per decile of a model's test predictions."""
    deciles = pd.qcut(p["y_pred"], 10, duplicates="drop")
    return p.groupby(deciles, observed=True).agg(predicted=("y_pred", "mean"), measured=("y_true", "mean"),
                                                 rows=("y_true", "size")).reset_index(drop=True)


def recalibration(results: pd.DataFrame, preds: dict[str, pd.DataFrame], features_path: Path) -> dict:
    """The champion's served sum mapped through an isotonic regression fitted on its validation predictions (the
    model is not retrained): test metrics and calibration before and after."""
    model = mlflow.sklearn.load_model(
        f"models:/{MlflowClient().get_run(results.at[CHAMPION, 'run_id']).outputs.model_outputs[-1].model_id}")
    df = pd.read_parquet(features_path)
    matrices = sorted(df["matrix"].astype(str).unique())
    names = list(next(p for trio in model.parts_ for p in trio if not isinstance(p, float)).feature_names_in_)

    def inputs(frame: pd.DataFrame) -> pd.DataFrame:  # as 01_Baseline.ipynb
        X = frame[[n for n in names if n not in ("matrix", "year")]].astype(np.float64)
        X = X.assign(matrix=pd.Categorical(frame["matrix"].astype(str), categories=matrices),
                     year=frame["year"].to_numpy(dtype=np.float64))
        return X[names]

    _, val, test = preprocessing.train_val_test(df)
    p = preds[CHAMPION]
    # The loaded model must give the logged test predictions; the log keeps another row order, so match on keys.
    keys = ["name", "date", "matrix", "pfas_sum"]

    def keyed(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(date=pd.to_datetime(frame["date"], utc=True), matrix=frame["matrix"].astype(str)).drop_duplicates(
            keys, keep=False)

    matched = keyed(p.head(3000)[keys + ["y_pred"]]).merge(keyed(test), on=keys)
    assert len(matched) > 1000 and np.allclose(model.predict(inputs(matched)), matched["y_pred"], atol=1e-5), \
        "the registered model does not reproduce the logged test predictions"
    iso = IsotonicRegression(out_of_bounds="clip").fit(model.predict(inputs(val)), preprocessing.log_target(val))
    y, before = p["y_true"].to_numpy(float), p["y_pred"].to_numpy(float)
    after = iso.predict(before)
    score = lambda q: {"rmse": rmse(y, q), "mae": float(np.mean(np.abs(q - y))),
                       "r2": float(1 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2)), "mean": float(q.mean())}
    return {"measured_mean": float(y.mean()), "before": score(before), "after": score(after),
            "deciles_after": calibration(p.assign(y_pred=after)).round(3).to_dict(orient="list")}


def report(runs: pd.DataFrame, preds: dict[str, pd.DataFrame], features: pd.DataFrame, units: pd.Series,
           bench: dict[str, pd.DataFrame], features_path: Path) -> None:
    """The report's result figures at print size; the label rates with their intervals, the calibration and the
    recalibrated champion in docs/report/generated/."""
    results = bench["accuracy_and_training"]
    generated = REPORT.parent / "generated"
    intervals = label_bootstrap(preds)
    intervals.round(4).to_csv(generated / "label_bootstrap.csv")
    checks = {name: calibration(preds[name]).round(3).to_dict(orient="list") for name in (CHAMPION, REFERENCE)}
    checks["recalibrated champion"] = recalibration(results, preds, features_path)
    p = preds[CHAMPION]  # the served label by period: the map serves the latest years
    late = pd.to_datetime(p["date"], utc=True).dt.year.to_numpy() >= 2025
    detected, green = (p["pfas_sum"] > 0).to_numpy(), ~p["present"].astype(bool).to_numpy()
    checks["champion label by period"] = {
        name: {"rows": int(m.sum()), "green": float(green[m & ~detected].mean()), "pfas": float((~green)[m & detected].mean())}
        for name, m in (("up to 2024", ~late), ("2025-2026", late))}
    checks["r2 within matrix"] = {  # without the differences between matrices, which the pooled R2 includes
        name: {m: round(1 - ((g["y_true"] - g["y_pred"]) ** 2).sum() / ((g["y_true"] - g["y_true"].mean()) ** 2).sum(), 3)
               for m, g in preds[name].groupby("matrix") if len(g) >= 1000} for name in (CHAMPION, REFERENCE)}
    deciles = pd.qcut(p["p_present"], 10, labels=False, duplicates="drop")  # the map's detection probability
    checks["champion detection probability"] = {
        "predicted": p.groupby(deciles)["p_present"].mean().round(3).tolist(),
        "observed": pd.Series(detected).groupby(deciles.to_numpy()).mean().round(3).tolist()}
    (generated / "calibration.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks["recalibrated champion"], indent=2))
    for fig, file in [(label_rates(runs, intervals=intervals), "label_rates"), (bootstrap(preds)[0], "bootstrap"),
                      (leakage(preds, features)[0], "leakage"), (learning_curves(results), "learning_curves"),
                      (champion_learning_curves(results), "champion_learning_curves"),
                      (level_confusion(preds, units, runs), "level_confusion"),
                      (accuracy_vs_latency(results, bench["latency"]), "accuracy_vs_latency")]:
        for text in list(fig.texts):  # the slide footnotes: the report's captions say it
            text.remove()
        if file == "leakage":  # room above the top row for the legend
            fig.axes[0].set_ylim(-0.6, len(fig.axes[0].get_yticks()) + 0.9)
        if file == "champion_learning_curves":  # shorter titles; the caption names the losses
            for ax in fig.axes:
                ax.set_title(ax.get_title(loc="left").split(" (")[0], loc="left", fontsize=8.5)
        fig.set_size_inches(REPORT_SIZES[file])
        fig.tight_layout()
        save(fig, REPORT / f"{file}.png")
    print(f"wrote {REPORT}")


def main(features_path: Path, for_report: bool = False) -> None:
    OUT.mkdir(exist_ok=True)
    runs, preds = load_runs()
    runs = runs.rename(columns=lambda c: c.removeprefix("metrics."))
    features = pd.read_parquet(features_path, columns=["name", "lat", "lon", "matrix", "unit"])
    units = features.drop_duplicates("matrix").set_index("matrix")["unit"]

    bench = load_benchmark()
    results = bench["accuracy_and_training"]
    assert set(results.index) == set(SHORT), "the benchmark tables name other models than the runs"
    if for_report:
        return report(runs, preds, features, units, bench, features_path)
    fig_boot, table = bootstrap(preds)
    print(table.round(4).to_string())
    fig_leak, shared = leakage(preds, features)
    save(leakage(preds, features, blank=True)[0], OUT / "leakage_blank.png", transparent=True)
    for fig, file in [(spider_scorecard(runs, blank=True), "spider_scorecard_blank"),
                      (label_rates(runs, blank=True), "label_rates_blank"),
                      (users(bench["users"], blank=True), "users_blank"),
                      (accuracy_vs_latency(results, bench["latency"], blank=True), "accuracy_vs_latency_blank")]:
        save(fig, OUT / f"{file}.png", transparent=True)
    dummy, rule = dict(color=GRAY, linewidth=2, linestyle="--"), dict(color=INK, linewidth=1.2, linestyle=(0, (2, 2)))
    for lines, file in [({ABBR[CHAMPION]: dict(color=COLOR[CHAMPION], linewidth=2),
                          ABBR[RIVAL]: dict(color=COLOR[RIVAL], linewidth=2), ABBR[DUMMY]: dummy, "80% rule": rule},
                         "spider_scorecard_blank"),
                        ({"80% rule": dict(color=INK2, linewidth=1, linestyle="--")}, "label_rates_blank"),
                        ({"Pareto front": dict(color=INK2, linewidth=1.5),
                          ABBR[DUMMY]: dict(color=INK2, linewidth=1, linestyle="--")}, "accuracy_vs_latency_blank")]:
        save(line_legend(lines), OUT / f"{file}_legend.png", transparent=True)
    for name, file in [(CHAMPION, "champion"), (RIVAL, RIVAL), (REFERENCE, REFERENCE), (DUMMY, "other-models")]:
        save(loss_legend(name), OUT / "learning-curves" / "legend" / f"{file}.png", transparent=True)
    for column, _, higher, file in ERRORS:
        save(error_metric(results, column, higher), OUT / "error-metrics" / f"{file}.png", transparent=True)
    print(f"test rows at coordinates seen in training: {shared:.1%}")
    for fig, file in [(spider_scorecard(runs), "spider_scorecard"), (spider_water_types(preds), "spider_water_types"),
                      (label_rates(runs), "label_rates"), (fig_boot, "bootstrap"),
                      (level_confusion(preds, units, runs), "level_confusion"), (fig_leak, "leakage"),
                      (metrics_errors(results), "metrics_errors"), (metrics_label_cost(results), "metrics_label_cost"),
                      (learning_curves(results, OUT / "learning-curves"), "learning_curves"),
                      (champion_learning_curves(results, OUT / "learning-curves" / "champion"),
                       "champion_learning_curves"),
                      (users(bench["users"]), "users"),
                      (accuracy_vs_latency(results, bench["latency"]), "accuracy_vs_latency")]:
        save(fig, OUT / f"{file}.png")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=Path("data/features.parquet"))
    parser.add_argument("--report", action="store_true", help="write the report's figures to docs/report/figures")
    args = parser.parse_args()
    main(args.features, args.report)
