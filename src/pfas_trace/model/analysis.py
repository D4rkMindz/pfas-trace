"""Post-training analysis of the trained models: batched outputs, permutation importance, attention summaries.

Used by the transformer notebooks (04, 05) to compare what the models attend to (`cls_attention`) with
what they actually depend on (permutation importance). Attention is not an attribution: a token can draw
attention without changing the prediction, so both are shown side by side.
"""
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import root_mean_squared_error

from pfas_trace.model.cnn import RegressionCNN
from pfas_trace.model.training import pick_device


@torch.no_grad()
def model_outputs(
    model: RegressionCNN,
    X: np.ndarray,
    batch_size: int = 8192,
    keys: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """All outputs of `model.outputs` (or only `keys`) for `X`, in eval mode, batch by batch."""
    device = next(model.parameters()).device if any(True for _ in model.parameters()) else pick_device()
    model.eval()
    parts: dict[str, list[np.ndarray]] = {}
    for begin in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[begin:begin + batch_size], dtype=np.float32)).to(device)
        for key, value in model.outputs(xb).items():
            if keys is None or key in keys:
                parts.setdefault(key, []).append(value.float().cpu().numpy())
    return {key: np.concatenate(values) for key, values in parts.items()}


def permutation_importance(
    model: RegressionCNN,
    X: np.ndarray,
    y: np.ndarray,
    groups: Mapping[str, Sequence[int]],
    n_repeats: int = 3,
    seed: int = 42,
    batch_size: int = 8192,
) -> pd.DataFrame:
    """RMSE increase when the columns of each group are shuffled together across rows.

    Shuffling a group's columns jointly keeps the values of one row together (e.g. all four values of
    a source group, or one token field in every slot) and breaks only their link to the target.

    Returns one row per group, sorted by `rmse_increase` (mean over `n_repeats`), with its `std`.
    """
    rng = np.random.default_rng(seed)
    baseline = root_mean_squared_error(y, model_outputs(model, X, batch_size, keys=["prediction"])["prediction"])

    rows = []
    for name, columns in groups.items():
        columns = list(columns)
        increases = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[:, columns] = X[rng.permutation(len(X))][:, columns]
            prediction = model_outputs(model, shuffled, batch_size, keys=["prediction"])["prediction"]
            increases.append(root_mean_squared_error(y, prediction) - baseline)
        rows.append({"group": name, "rmse_increase": float(np.mean(increases)), "std": float(np.std(increases))})

    return pd.DataFrame(rows).sort_values("rmse_increase", ascending=False).reset_index(drop=True)


def paired_station_bootstrap(
    y: np.ndarray,
    prediction: np.ndarray,
    reference: np.ndarray,
    stations: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """RMSE and MAE of `prediction` minus those of `reference`, on `n_boot` resamples of whole stations.

    Both models are scored on the same resampled rows (paired), so the spread is the uncertainty of their
    difference. Stations are the sampling unit, as in `docs/report/analysis.py`. Returns one row per
    resample with the columns `rmse` and `mae`; negative values mean `prediction` is better.
    """
    codes, uniques = pd.factorize(pd.Series(stations))
    n_stations = len(uniques)

    def per_station(values: np.ndarray) -> np.ndarray:
        return np.bincount(codes, weights=values, minlength=n_stations)

    rows = per_station(np.ones(len(y)))
    squared, squared_ref = per_station((prediction - y) ** 2), per_station((reference - y) ** 2)
    absolute, absolute_ref = per_station(np.abs(prediction - y)), per_station(np.abs(reference - y))

    rng = np.random.default_rng(seed)
    # How often each station is drawn in each resample; a resample's sums are then one matrix product.
    draws = np.stack([np.bincount(rng.integers(0, n_stations, n_stations), minlength=n_stations)
                      for _ in range(n_boot)])
    n = draws @ rows
    return pd.DataFrame({
        "rmse": np.sqrt(draws @ squared / n) - np.sqrt(draws @ squared_ref / n),
        "mae": (draws @ absolute - draws @ absolute_ref) / n,
    })


def attention_share(attention: np.ndarray, labels: np.ndarray, mask: np.ndarray | None = None) -> pd.DataFrame:
    """Attention per token label, from the CLS attention of many rows.

    Args:
        attention: (rows, tokens) CLS attention to the content tokens.
        labels: (rows, tokens) or (tokens,) label of every token, e.g. its source group.
        mask: (rows, tokens) True for real tokens; empty slots (False) are left out.

    Returns one row per label:
        share: mean over rows of the attention summed over the tokens with that label
            (how much of the CLS attention goes to the label in total)
        per_token: mean attention of a single token with that label
        tokens: number of tokens with that label
    """
    labels = np.broadcast_to(labels, attention.shape)
    mask = np.ones(attention.shape, dtype=bool) if mask is None else mask
    n_rows = attention.shape[0]

    frame = pd.DataFrame({
        "row": np.broadcast_to(np.arange(n_rows)[:, None], attention.shape)[mask],
        "label": labels[mask],
        "attention": attention[mask],
    })
    per_row = frame.groupby(["label", "row"])["attention"].sum()
    return pd.DataFrame({
        "share": per_row.groupby("label").sum() / n_rows,
        "per_token": frame.groupby("label")["attention"].mean(),
        "tokens": frame.groupby("label").size(),
    }).sort_values("share", ascending=False)
