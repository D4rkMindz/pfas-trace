"""Splits, sample weights and input preprocessing for the CNN models.

The choices for `OptimizedCNN` follow the review of the feature table (`data/features.parquet`):

- The 80 features are 20 source groups x 4 values (`distance_min`, three count bands), which
  `source_grid_columns` orders source-major so the model can reshape them to a grid.
- `distance_min` reaches ~9000 km for overseas measurements without a nearby source, and the
  counts are mostly zero with a long tail. `make_source_grid_preprocessor` clips distances
  (sources beyond 100 km carry no extra information) and log-scales both before standardising.
- Stations are measured 1 to 1000+ times (median 4). `station_weights` dampens how much the
  frequently measured stations dominate the loss.
- The sample matrix shifts PFAS levels by orders of magnitude, so `MatrixEncoder` turns it into
  an index for an embedding.
"""
# Python 3.13 evaluates annotations eagerly; this defers them like 3.14 does (`-> MatrixEncoder`).
from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from pfas_trace.repository.features import LOCATION_COLUMN, TARGET_COLUMN
from pfas_trace.split import split_by_group

SOURCE_FEATURE_SUFFIXES = ("distance_min", "count_0_5km", "count_5_25km", "count_25_50km")
_SOURCE_COLUMN = re.compile(rf"^(?P<source>.+)_(?P<suffix>{'|'.join(SOURCE_FEATURE_SUFFIXES)})$")


def train_val_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (fit, validation, test), all split by station.

    The test split equals the one in 01_Baseline.ipynb. The validation split is taken from
    the training stations and drives the per-epoch metrics and early stopping.
    """
    outer = split_by_group(df, LOCATION_COLUMN, test_size=test_size, random_state=random_state)
    inner = split_by_group(outer.train, LOCATION_COLUMN, test_size=val_size, random_state=random_state)
    return inner.train, inner.test, outer.test


def log_target(df: pd.DataFrame) -> np.ndarray:
    """`log1p(pfas_sum)` as float32, the training target of every model."""
    return np.log1p(df[TARGET_COLUMN].to_numpy(dtype=np.float64)).astype(np.float32)


def station_weights(stations: pd.Series, power: float = 0.5) -> np.ndarray:
    """Weight every row by 1 / (rows of its station) ** power, normalised to mean 1.

    power=0.5 halves the influence of a station measured 4x as often; power=1 would give every
    station the same total weight, power=0 every measurement.
    """
    rows_per_station = stations.map(stations.value_counts()).to_numpy(dtype=np.float64)
    weights = rows_per_station ** -power
    return (weights / weights.mean()).astype(np.float32)


def source_grid_columns(columns: Sequence[str]) -> tuple[list[str], list[str]]:
    """Return (sources, columns ordered source-major as in SOURCE_FEATURE_SUFFIXES).

    Raises:
        ValueError: A column does not belong to the grid, or a source lacks one of its values.
    """
    by_source: dict[str, set[str]] = {}
    for column in columns:
        match = _SOURCE_COLUMN.match(column)
        if match is None:
            raise ValueError(f"Column {column!r} is not a source feature ({SOURCE_FEATURE_SUFFIXES}).")
        by_source.setdefault(match["source"], set()).add(match["suffix"])

    incomplete = {s: set(SOURCE_FEATURE_SUFFIXES) - found for s, found in by_source.items()
                  if found != set(SOURCE_FEATURE_SUFFIXES)}
    if incomplete:
        raise ValueError(f"Sources with missing features: {incomplete}")

    sources = sorted(by_source)
    return sources, [f"{source}_{suffix}" for source in sources for suffix in SOURCE_FEATURE_SUFFIXES]


def clip_log1p(x: np.ndarray, distance_mask: Sequence[bool], clip_km: float) -> np.ndarray:
    """Clip distance columns at `clip_km`, then log1p every column (all values are >= 0)."""
    x = np.asarray(x, dtype=np.float64).copy()
    mask = np.asarray(distance_mask, dtype=bool)
    x[:, mask] = np.clip(x[:, mask], 0.0, clip_km)
    return np.log1p(np.clip(x, 0.0, None))


def make_simple_preprocessor() -> Pipeline:
    """Preprocessing of Simple1DCNN (iteration 1): impute + standardise, as in 02_CNN.ipynb."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])


def make_source_grid_preprocessor(grid_columns: Sequence[str], clip_km: float = 100.0) -> Pipeline:
    """Preprocessing of OptimizedCNN: clip + log1p distances, log1p counts, then standardise."""
    distance_mask = [column.endswith("_distance_min") for column in grid_columns]
    return Pipeline([
        ("clip_log1p", FunctionTransformer(
            clip_log1p,
            kw_args={"distance_mask": distance_mask, "clip_km": clip_km},
        )),
        ("scale", StandardScaler()),
    ])


class MatrixEncoder:
    """Maps sample matrices to embedding indices; unseen matrices share the last index."""

    def fit(self, matrices: pd.Series) -> MatrixEncoder:
        self.categories_: list[str] = sorted(matrices.astype(str).unique())
        return self

    @property
    def n_indices(self) -> int:
        return len(self.categories_) + 1

    def transform(self, matrices: pd.Series) -> np.ndarray:
        lookup = {matrix: index for index, matrix in enumerate(self.categories_)}
        unknown = len(self.categories_)
        return matrices.astype(str).map(lambda m: lookup.get(m, unknown)).to_numpy(dtype=np.float32)
