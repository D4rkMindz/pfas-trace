"""Per-chemical targets and the green rule.

Every model predicts each chemical separately. A sample's lab analyses only some chemicals (its panel): a chemical
outside the panel has no target (NaN) and stays out of the loss. The panel is known only where `n_substances` is:
elsewhere the list may hold only the detected substances, so those rows train no chemical.

A map point has no lab, so a model also predicts per chemical the chance that a lab analyses it there (the expected
panel, learned from the panels; never an input). The served sum is the sum over the expected panel: what a typical
lab there would measure.

Green means no PFAS detected (`pfas_sum` 0). `GreenDecision` labels a place from a model's outputs; its threshold is
chosen on validation by `pick_threshold`.
"""
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

SAMPLE_ID_COLUMN = "sample_id"
PANEL_COLUMN = "n_substances"
# Both the share of green samples predicted green and of PFAS samples predicted not green must reach this.
MIN_RATE = 0.8
# The boosting settings of notebook 01, for the per-chemical parts and the decision layer.
HGB_PARAMS = dict(random_state=42, max_iter=200, learning_rate=0.1, max_leaf_nodes=31, early_stopping=True)
# Below this many rows one thread is faster: each of the ~400 small boosting models pays the thread pool's start-up
# (one map click took 2.3 s on all threads, 0.37 s on one; the two meet near 4,000 rows on an M4 Max).
ONE_THREAD_ROWS = 2_000


def known_panel(frame: pd.DataFrame) -> np.ndarray:
    """Whether the lab's list of each row holds its non-detects too, so it names every analysed chemical."""
    return frame[PANEL_COLUMN].notna().to_numpy()


def chemicals_of(frame: pd.DataFrame, substances: pd.DataFrame) -> list[str]:
    """The chemicals analysed in the rows of `frame` with a known panel, sorted: the model's outputs, read from the
    data at every run, so a chemical new to the data gets an output."""
    samples = frame.loc[known_panel(frame), SAMPLE_ID_COLUMN]
    return sorted(str(name) for name in substances.loc[substances[SAMPLE_ID_COLUMN].isin(samples), "substance"].unique())


def chemical_targets(frame: pd.DataFrame, substances: pd.DataFrame, chemicals: list[str]) -> np.ndarray:
    """log1p(value) per row of `frame` and chemical, 0 where analysed but not detected; NaN where not analysed or
    the row's panel is unknown. `frame` needs a unique `sample_id`."""
    Y = np.full((len(frame), len(chemicals)), np.nan, dtype=np.float32)
    row = pd.Index(frame[SAMPLE_ID_COLUMN]).get_indexer(substances[SAMPLE_ID_COLUMN])
    col = pd.Index(chemicals).get_indexer(substances["substance"])
    keep = (row >= 0) & (col >= 0)
    keep[keep] = known_panel(frame)[row[keep]]
    Y[row[keep], col[keep]] = np.log1p(substances["value"].to_numpy(dtype=np.float64)[keep])
    return Y


def panel_sum(p: np.ndarray, level: np.ndarray, panel: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(log1p sum, P(any detected)) over the chemicals of each row's `panel`, all when None: like the hurdle models,
    P(any detected) times log1p of the expected sum given any is. `p` is per chemical the probability of a
    detection, `level` its log1p value when detected; the chemicals count as independent."""
    p = p if panel is None else np.where(panel, p, 0.0)
    p_any = 1 - np.prod(1 - p, axis=1)
    expected = (p * np.expm1(np.clip(level, 0, None))).sum(axis=1)
    return p_any * np.log1p(expected / np.clip(p_any, 1e-12, None)), p_any


def green_rates(score: np.ndarray, detected: np.ndarray, threshold: float) -> tuple[float, float]:
    """(green ok, PFAS ok): the share of green samples scored below `threshold`, and of PFAS samples not."""
    green = score < threshold
    return float(green[~detected].mean()), float((~green[detected]).mean())


def pick_threshold(score: np.ndarray, detected: np.ndarray) -> tuple[float, bool]:
    """The green threshold on validation: of the thresholds with both rates at `MIN_RATE` or more, the one with the
    highest mean of both; without one, the highest mean overall and False (such a model cannot become champion)."""
    order = np.argsort(score, kind="stable")
    values = np.unique(score)  # threshold values[i]: green are the rows scored below it
    below = np.searchsorted(score[order], values, side="left")
    green_below = np.concatenate([[0], np.cumsum(~detected[order])])[below]
    pfas_below = np.concatenate([[0], np.cumsum(detected[order])])[below]
    green_ok, pfas_ok = green_below / (~detected).sum(), 1 - pfas_below / detected.sum()
    mean, both = green_ok + pfas_ok, (green_ok >= MIN_RATE) & (pfas_ok >= MIN_RATE)
    pick = np.flatnonzero(both)[np.argmax(mean[both])] if both.any() else int(np.argmax(mean))
    return float(values[pick]), bool(both.any())


def chemical_rates(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per chemical the training statistics the per-chemical heads start from: the detection rate where analysed,
    the mean log1p value where detected (0 if never) and the share of the known panels that hold it."""
    analysed = ~np.isnan(y)
    detected = analysed & (np.nan_to_num(y) > 0)
    nonzero_rate = detected.sum(axis=0) / np.maximum(analysed.sum(axis=0), 1)
    nonzero_level = np.where(detected, y, 0.0).sum(axis=0) / np.maximum(detected.sum(axis=0), 1)
    return nonzero_rate, nonzero_level, analysed[analysed.any(axis=1)].mean(axis=0)


def label_metrics(score: np.ndarray, detected: np.ndarray, threshold: float, val_both_80: bool) -> dict[str, float]:
    """Test metrics of a green label (green below `threshold`): both rates, `label_ok` (both reach `MIN_RATE`, the
    champion condition), `val_label_ok` (they did on validation), the AUC of the score and the threshold."""
    green_ok, pfas_ok = green_rates(score, detected, threshold)
    return {
        "green_ok": green_ok,
        "pfas_ok": pfas_ok,
        "label_ok": float(min(green_ok, pfas_ok) >= MIN_RATE),
        "val_label_ok": float(val_both_80),
        "green_auc": _auc(detected, score),
        "green_threshold": float(threshold),
    }


def served_sum(outputs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(log1p sum, P(any detected)) over the expected panel: the value a model serves for a place."""
    return panel_sum(outputs["panel_chemical"] * outputs["p_chemical"], outputs["level_chemical"])


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class GreenDecision:
    """The green label of a per-chemical model, without a lab: an HGB classifier of `pfas_sum` > 0 on the model's
    outputs over the expected panel, the matrix and the year, fit on validation predictions.

    The threshold follows `pick_threshold` on out-of-fold scores (station folds), so the classifier does not grade
    the rows it learned from; `both_80` tells whether it kept both rates at `MIN_RATE` on validation.
    """

    def __init__(self, matrices: Sequence[str], n_folds: int = 5):
        self.matrices = [str(m) for m in matrices]
        self.n_folds = n_folds

    def features(self, outputs: dict[str, np.ndarray], matrix: Sequence[str], year: Sequence[float]) -> np.ndarray:
        expected = outputs["panel_chemical"] * outputs["p_chemical"]
        total, p_any = served_sum(outputs)
        onehot = np.asarray(matrix, dtype=str)[:, None] == np.array(self.matrices)[None, :]
        return np.column_stack([
            _logit(expected), outputs["level_chemical"], total, _logit(p_any), onehot, np.asarray(year, dtype=float),
        ])

    def fit(self, outputs, matrix, year, detected: np.ndarray, groups: Sequence) -> "GreenDecision":
        Z = self.features(outputs, matrix, year)
        out_of_fold = np.zeros(len(Z))
        n_folds = min(self.n_folds, len(set(groups)))
        for fit_rows, score_rows in GroupKFold(n_splits=n_folds).split(Z, groups=groups):
            model = HistGradientBoostingClassifier(**HGB_PARAMS).fit(Z[fit_rows], detected[fit_rows])
            out_of_fold[score_rows] = model.predict_proba(Z[score_rows])[:, 1]
        self.threshold, self.both_80 = pick_threshold(out_of_fold, detected)
        self.model = HistGradientBoostingClassifier(**HGB_PARAMS).fit(Z, detected)
        return self

    def score(self, outputs, matrix, year) -> np.ndarray:
        """P(PFAS present); a place is green below `threshold`."""
        return self.model.predict_proba(self.features(outputs, matrix, year))[:, 1]


def _fit_part(X, y: np.ndarray, min_rows: float, classify: bool):
    """A fitted boosting model, or the training rate (mean) when a class has fewer than `min_rows` rows."""
    enough = min(y.sum(), (~y).sum()) >= min_rows if classify else len(y) >= min_rows
    if not enough:
        return float(y.mean()) if len(y) else 0.0
    model = HistGradientBoostingClassifier(**HGB_PARAMS) if classify else HistGradientBoostingRegressor(**HGB_PARAMS)
    return model.fit(X, y)


def _predict_part(part, X) -> np.ndarray:
    if isinstance(part, float):
        return np.full(len(X), part)
    return part.predict_proba(X)[:, 1] if hasattr(part, "predict_proba") else part.predict(X)


class PerChemicalHGB(BaseEstimator, RegressorMixin):
    """The boosting member of the per-chemical models. Per chemical three parts: is it analysed here (the panel, on
    rows with a known panel), is it detected (on the rows that analysed it), and its log1p value (on the rows that
    detected it). A part with fewer than `min_rows` rows of a class (detections, for the value) predicts its training
    rate or mean; `min_rows=inf` makes the panel-only baseline. `predict` serves the sum over the expected panel.

    `fit` takes the per-chemical targets of `chemical_targets` (NaN: not analysed) as `y`.
    """

    def __init__(self, chemicals: Sequence[str] = (), min_rows: float = 100):
        self.chemicals = chemicals
        self.min_rows = min_rows

    def fit(self, X, y: np.ndarray) -> "PerChemicalHGB":
        analysed = ~np.isnan(y)
        known = analysed.any(axis=1)
        self.parts_ = []
        for j in range(y.shape[1]):
            detected = analysed[:, j] & (np.nan_to_num(y[:, j]) > 0)
            self.parts_.append((
                _fit_part(X[known], analysed[known, j], self.min_rows, classify=True),
                _fit_part(X[analysed[:, j]], detected[analysed[:, j]], self.min_rows, classify=True),
                _fit_part(X[detected], y[detected, j], self.min_rows, classify=False),
            ))
        return self

    def outputs(self, X) -> dict[str, np.ndarray]:
        """The per-chemical parts (`panel_chemical`, `p_chemical`, `level_chemical`), the served `prediction` and
        `p_nonzero`, like the outputs of the torch models."""
        keys = ("panel_chemical", "p_chemical", "level_chemical")
        with threadpool_limits(1 if len(X) < ONE_THREAD_ROWS else None, user_api="openmp"):
            out = {key: np.column_stack([_predict_part(parts[i], X) for parts in self.parts_])
                   for i, key in enumerate(keys)}
        out["prediction"], out["p_nonzero"] = served_sum(out)
        return out

    def predict(self, X) -> np.ndarray:
        return self.outputs(X)["prediction"]


def _auc(truth: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(truth, score)) if 0 < truth.mean() < 1 else float("nan")


def chemical_metrics(outputs: dict[str, np.ndarray], y: np.ndarray, chemicals: Sequence[str]) -> pd.DataFrame:
    """Per chemical: how often it was analysed and detected, how well the model ranks where it is analysed
    (`panel_auc`, rows with a known panel) and where it is detected (`detect_auc`, rows that analysed it), and the
    RMSE of its log1p value where detected (`level_rmse`)."""
    analysed = ~np.isnan(y)
    known = analysed.any(axis=1)
    rows = []
    for j, name in enumerate(chemicals):
        a = analysed[:, j]
        detected = a & (np.nan_to_num(y[:, j]) > 0)
        rows.append({
            "chemical": name,
            "n_analysed": int(a.sum()),
            "n_detected": int(detected.sum()),
            "panel_auc": _auc(a[known], outputs["panel_chemical"][known, j]),
            "detect_auc": _auc(detected[a], outputs["p_chemical"][a, j]) if a.any() else float("nan"),
            "level_rmse": float(root_mean_squared_error(y[detected, j], outputs["level_chemical"][detected, j]))
            if detected.any() else float("nan"),
        })
    return pd.DataFrame(rows)
