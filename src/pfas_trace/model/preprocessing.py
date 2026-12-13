"""Splits, sample weights and input preprocessing for the CNN and transformer models.

The choices for `OptimizedCNN` follow the review of the feature table (`data/features.parquet`):

- The 140 features are 20 source groups x 7 values (`distance_min`, five count bands, `density_2km`), which
  `source_grid_columns` orders source-major so the model can reshape them to a grid. The models take
  `n_source_features=len(SOURCE_FEATURE_SUFFIXES)`; runs before the 26H.DENG bands of 2026-12 used 4.
- `distance_min` reaches ~9000 km for overseas measurements without a nearby source, and the
  counts and densities are mostly zero with a long tail. `make_source_grid_preprocessor` clips distances
  (sources beyond 100 km carry no extra information) and log-scales all of them before standardising.
- Stations are measured 1 to 1000+ times (median 4). `station_weights` dampens how much the
  frequently measured stations dominate the loss.
- The sample matrix shifts PFAS levels by orders of magnitude, so `MatrixEncoder` turns it into
  an index for an embedding.
- `year` is a context input: the share of non-zero measurements rises from 1% (2010) to 41% (2026),
  because more compounds are analysed at lower detection limits. `make_context_preprocessor`
  standardises it, so the models can extrapolate to years after the training data.
- `FacilityTokenEncoder` turns the long `pfas_facility_tokens` table into a fixed-width row per
  measurement (K slots x TOKEN_WIDTH values), the input of `FacilityTransformer`.
"""
# Python 3.13 evaluates annotations eagerly; this defers them like 3.14 does (`-> MatrixEncoder`).
from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from pfas_trace.repository.features import LOCATION_COLUMN, LOCATION_ID_COLUMN, TARGET_COLUMN
from pfas_trace.split import split_by_group

SOURCE_FEATURE_SUFFIXES = (
    "distance_min", "count_0_1km", "count_1_2km", "count_2_5km", "count_5_25km", "count_25_50km", "density_2km",
)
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


def to_float64(x: pd.DataFrame) -> np.ndarray:
    """Nullable integer columns (pd.NA) as float64 (NaN), which scikit-learn accepts."""
    return x.astype("float64").to_numpy()


def make_context_preprocessor(columns: Sequence[str] = ("year",), min_frequency: int = 1000) -> ColumnTransformer:
    """Preprocessing of the context columns among `columns`, fitted on a slice of the raw table.

    `year` and `month` are standardised. `n_substances` (NA where the lab count is unreliable) becomes the median
    plus a missing flag, then standardised. `dataset_name` and `matrix` (for a model without a matrix input of its
    own, `Simple1DCNN`) are one-hot encoded; categories with fewer than `min_frequency` training rows, and unseen
    ones, share one column. `year`, when given, is always the first output column (`OptimizedSourceTransformer`
    encodes it piecewise).
    """
    numeric = FunctionTransformer(to_float64, feature_names_out="one-to-one")
    steps = {
        "year": [numeric, StandardScaler()],
        "month": [numeric, StandardScaler()],
        "n_substances": [numeric, SimpleImputer(strategy="median", add_indicator=True), StandardScaler()],
        "dataset_name": [OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                       sparse_output=False)],
        "matrix": [OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency, sparse_output=False)],
    }
    parts = [(name, make_pipeline(*steps[name]), [name]) for name in steps if name in columns]
    return ColumnTransformer(parts, verbose_feature_names_out=False)


class CategoryEncoder:
    """Maps categories to embedding indices.

    Known categories get 0..n-1 in sorted order, unseen ones share index n (`unknown_index`). With
    `padding=True`, index n+1 (`pad_index`) marks empty token slots, so `n_indices` is n+2.
    """

    padding: bool = False

    def __init__(self, padding: bool = False):
        self.padding = padding

    def fit(self, values: pd.Series) -> CategoryEncoder:
        self.categories_: list[str] = sorted(values.astype(str).unique())
        return self

    @property
    def unknown_index(self) -> int:
        return len(self.categories_)

    @property
    def pad_index(self) -> int:
        if not self.padding:
            raise AttributeError("This encoder has no padding index (padding=False).")
        return len(self.categories_) + 1

    @property
    def n_indices(self) -> int:
        return len(self.categories_) + (2 if self.padding else 1)

    def transform(self, values: pd.Series) -> np.ndarray:
        lookup = {category: index for index, category in enumerate(self.categories_)}
        unknown = self.unknown_index
        return values.astype(str).map(lambda v: lookup.get(v, unknown)).to_numpy(dtype=np.float32)


class MatrixEncoder(CategoryEncoder):
    """Maps sample matrices to embedding indices; unseen matrices share the last index."""


# Per token slot: three category indices, then log1p(distance) standardised, bearing sin and cos.
TOKEN_CATEGORY_FIELDS = ("source_group", "category", "type")
TOKEN_VALUE_FIELDS = ("distance_km", "bearing_sin", "bearing_cos")
TOKEN_WIDTH = len(TOKEN_CATEGORY_FIELDS) + len(TOKEN_VALUE_FIELDS)


class FacilityTokenEncoder:
    """Turns the facility tokens of every measurement into one fixed-width float row.

    The row holds `k` slots of TOKEN_WIDTH values, slot i = rank i+1. Slots without a facility
    (fewer than `k` within range) hold the pad index of each category encoder and zeros.
    Fit on the tokens of the training locations only.
    """

    def __init__(self, k: int = 32):
        self.k = k

    def fit(self, tokens: pd.DataFrame, location_ids: pd.Series) -> FacilityTokenEncoder:
        fit_tokens = tokens.loc[tokens[LOCATION_ID_COLUMN].isin(set(location_ids.unique()))]
        self.encoders_: dict[str, CategoryEncoder] = {
            field: CategoryEncoder(padding=True).fit(fit_tokens[field]) for field in TOKEN_CATEGORY_FIELDS
        }
        log_distance = np.log1p(fit_tokens["distance_km"].to_numpy(dtype=np.float64))
        self.distance_mean_ = float(log_distance.mean())
        self.distance_scale_ = float(log_distance.std()) or 1.0
        return self

    @property
    def n_indices(self) -> dict[str, int]:
        """Embedding size per category field."""
        return {field: encoder.n_indices for field, encoder in self.encoders_.items()}

    @property
    def pad_indices(self) -> dict[str, int]:
        return {field: encoder.pad_index for field, encoder in self.encoders_.items()}

    @property
    def width(self) -> int:
        return self.k * TOKEN_WIDTH

    def location_table(self, tokens: pd.DataFrame) -> np.ndarray:
        """(max location_id + 1, k, TOKEN_WIDTH): the encoded slots of every location id."""
        tokens = tokens.loc[tokens["rank"] <= self.k]
        n_locations = int(tokens[LOCATION_ID_COLUMN].max()) + 1 if len(tokens) else 0
        table = np.zeros((n_locations, self.k, TOKEN_WIDTH), dtype=np.float32)
        for position, field in enumerate(TOKEN_CATEGORY_FIELDS):
            table[:, :, position] = self.encoders_[field].pad_index

        location = tokens[LOCATION_ID_COLUMN].to_numpy(dtype=np.int64)
        slot = tokens["rank"].to_numpy(dtype=np.int64) - 1
        for position, field in enumerate(TOKEN_CATEGORY_FIELDS):
            table[location, slot, position] = self.encoders_[field].transform(tokens[field])

        offset = len(TOKEN_CATEGORY_FIELDS)
        log_distance = np.log1p(tokens["distance_km"].to_numpy(dtype=np.float64))
        table[location, slot, offset] = (log_distance - self.distance_mean_) / self.distance_scale_
        table[location, slot, offset + 1] = tokens["bearing_sin"].to_numpy(dtype=np.float32)
        table[location, slot, offset + 2] = tokens["bearing_cos"].to_numpy(dtype=np.float32)
        return table

    def transform(self, location_ids: pd.Series, tokens: pd.DataFrame) -> np.ndarray:
        """(len(location_ids), k * TOKEN_WIDTH) float32; locations without tokens get padding only."""
        table = self.location_table(tokens)
        empty = np.zeros((self.k, TOKEN_WIDTH), dtype=np.float32)
        for position, field in enumerate(TOKEN_CATEGORY_FIELDS):
            empty[:, position] = self.encoders_[field].pad_index

        ids = location_ids.to_numpy(dtype=np.int64)
        known = (ids >= 0) & (ids < len(table))
        rows = np.broadcast_to(empty, (len(ids), self.k, TOKEN_WIDTH)).copy()
        rows[known] = table[ids[known]]
        return rows.reshape(len(ids), self.width)
