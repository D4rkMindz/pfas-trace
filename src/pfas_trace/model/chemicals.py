"""Per-chemical targets and the green rule.

Every model predicts each chemical separately. A sample's lab analyses only some chemicals (its panel): a chemical
outside the panel has no target (NaN) and stays out of the loss. The panel is known only where `n_substances` is:
elsewhere the list may hold only the detected substances, so those rows train no chemical.

Green means no PFAS detected (`pfas_sum` 0). A model's score is green below its threshold, which is chosen on
validation by `pick_threshold`.
"""
import numpy as np
import pandas as pd

SAMPLE_ID_COLUMN = "sample_id"
PANEL_COLUMN = "n_substances"
# Both the share of green samples predicted green and of PFAS samples predicted not green must reach this.
MIN_RATE = 0.8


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
