"""Tests for FeatureRepository column selection and FacilityTokenRepository on in-memory and parquet storage."""
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import pytest
from upath import UPath

from pfas_trace.model.preprocessing import SOURCE_FEATURE_SUFFIXES, source_grid_columns
from pfas_trace.repository.features import (
    CONTEXT_COLUMNS,
    FACILITY_TOKENS_TABLE,
    FEATURE_TABLE,
    METADATA_COLUMNS,
    SUBSTANCE_COLUMNS,
    SUBSTANCES_TABLE,
    TOKEN_COLUMNS,
    FacilityTokenRepository,
    FeatureRepository,
    SubstanceRepository,
)
from pfas_trace.storage.base import TableNotFound, TableStorage
from pfas_trace.storage.parquet import ParquetStorage


class MemoryStorage(TableStorage):
    """Serves DataFrames from a dict, in the shape a real backend returns them."""

    def __init__(self, tables: Mapping[str, pd.DataFrame]):
        self._tables = dict(tables)

    def version(self, table: str) -> str:
        return "1"

    def write_table(self, table: str, df: pd.DataFrame) -> None:
        self._tables[table] = df

    def columns(self, table: str) -> list[str]:
        if table not in self._tables:
            raise TableNotFound(table)
        return list(self._tables[table].columns)

    def read_table(self, table: str, columns: Sequence[str] | None = None, max_rows: int | None = None):
        self._check_columns(table, columns)
        df = self._tables[table]
        df = df if columns is None else df[list(columns)]
        return (df if max_rows is None else df.head(max_rows)).copy()


SOURCES = ("airport", "landfill")
GRID = [f"{source}_{suffix}" for source in SOURCES
        for suffix in SOURCE_FEATURE_SUFFIXES]


def _features(with_year: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 4
    df = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"]),
        "lat": rng.normal(size=n),
        "lon": rng.normal(size=n),
        "name": ["s1", "s2", "s3", "s4"],
        "city": ["c"] * n,
        "matrix": ["Groundwater"] * n,
        "unit": ["ng/l"] * n,
        "type": ["t"] * n,
        "sector": ["x"] * n,
        "dataset_name": ["france_ades"] * n,
        "n_substances": [20, 20, None, 31],
        "month": [1, 4, 7, 10],
        "location_id": [0, 1, 2, 3],
        "sample_id": [10, 11, 12, 13],
        "pfas_sum": [0.0, 1.0, 2.0, 0.0],
    })
    # Grid columns in a shuffled order: source_grid_columns must reorder them source-major.
    for column in reversed(GRID):
        df[column] = rng.random(n)
    if with_year:
        df["year"] = [2020, 2021, 2022, 2023]
    return df


def _tokens() -> pd.DataFrame:
    return pd.DataFrame(
        [
            (2, 2, "airport", "transport", "civil", 3.0, 0.0, 1.0),
            (0, 1, "landfill", "waste", "site", 1.0, 1.0, 0.0),
            (2, 1, "landfill", "waste", "site", 0.5, 0.1, 0.9),
            (0, 3, "airport", "transport", "military", 9.0, -1.0, 0.0),
            (0, 2, "airport", "transport", "civil", 4.0, 0.5, 0.5),
        ],
        columns=list(TOKEN_COLUMNS),
    )


def test_column_constants():
    assert CONTEXT_COLUMNS == ("year",)
    assert {"month", "n_substances", "dataset_name", "sample_id"} <= set(METADATA_COLUMNS)
    assert {"location_id", "publication_date"} <= set(METADATA_COLUMNS)


def test_published_protocol_columns_are_not_source_features(tmp_path):
    frame = pd.DataFrame({"pfas_sum": [1.0], "name": ["a"], "year": [2020], "airport_min_dist_km": [3.0],
                          "month": [5], "n_substances": [20], "dataset_name": ["ades"], "sample_id": [7]})
    frame.to_parquet(tmp_path / "features.parquet")

    repository = FeatureRepository(ParquetStorage({FEATURE_TABLE: UPath(tmp_path / "features.parquet")}))

    assert repository.feature_columns() == ["airport_min_dist_km"]


# --- FeatureRepository ------------------------------------------------------------------------------

@pytest.mark.parametrize("with_year", [True, False], ids=["with_year", "without_year"])
def test_feature_columns_exclude_target_metadata_and_context(with_year):
    repository = FeatureRepository(MemoryStorage({FEATURE_TABLE: _features(with_year)}))
    assert sorted(repository.feature_columns()) == sorted(GRID)


@pytest.mark.parametrize(
    ("with_year", "expected"),
    [(True, ["year"]), (False, [])],
    ids=["with_year", "without_year"],
)
def test_context_columns_lists_only_present_context_columns(with_year, expected):
    repository = FeatureRepository(MemoryStorage({FEATURE_TABLE: _features(with_year)}))
    assert repository.context_columns() == expected


def test_context_columns_of_a_table_published_before_the_new_columns_is_only_year():
    old = _features().drop(columns=["month", "n_substances", "dataset_name"])
    repository = FeatureRepository(MemoryStorage({FEATURE_TABLE: old}))
    assert repository.context_columns() == ["year"]


def test_source_grid_columns_works_on_feature_columns_of_a_table_with_year_and_location_id():
    repository = FeatureRepository(MemoryStorage({FEATURE_TABLE: _features()}))
    sources, columns = source_grid_columns(repository.feature_columns())
    assert sources == list(SOURCES)
    assert columns == GRID


# --- FacilityTokenRepository ------------------------------------------------------------------------

def _assert_sorted_tokens(tokens: pd.DataFrame) -> None:
    assert list(tokens.columns) == list(TOKEN_COLUMNS)
    assert list(zip(tokens["location_id"], tokens["rank"])) == [(0, 1), (0, 2), (0, 3), (2, 1), (2, 2)]
    assert list(tokens.index) == list(range(len(tokens)))
    assert tokens.loc[0, "source_group"] == "landfill"
    assert tokens.loc[4, "distance_km"] == 3.0


def test_facility_tokens_are_sorted_by_location_and_rank():
    repository = FacilityTokenRepository(MemoryStorage({FACILITY_TOKENS_TABLE: _tokens()}))
    _assert_sorted_tokens(repository.tokens())


def test_facility_tokens_read_only_token_columns():
    extra = _tokens().assign(extra_column=1)
    repository = FacilityTokenRepository(MemoryStorage({FACILITY_TOKENS_TABLE: extra}))
    assert list(repository.tokens().columns) == list(TOKEN_COLUMNS)


# --- ParquetStorage ---------------------------------------------------------------------------------

@pytest.fixture
def parquet_storage(tmp_path) -> ParquetStorage:
    features_path = tmp_path / "features.parquet"
    tokens_path = tmp_path / "facility_tokens.parquet"
    _features().to_parquet(features_path, index=False)
    _tokens().to_parquet(tokens_path, index=False)
    return ParquetStorage({FEATURE_TABLE: UPath(features_path), FACILITY_TOKENS_TABLE: UPath(tokens_path)})


def test_parquet_feature_repository_columns(parquet_storage):
    repository = FeatureRepository(parquet_storage)
    assert sorted(repository.feature_columns()) == sorted(GRID)
    assert repository.context_columns() == ["year"]
    assert source_grid_columns(repository.feature_columns())[1] == GRID


def test_parquet_facility_tokens_are_sorted(parquet_storage):
    _assert_sorted_tokens(FacilityTokenRepository(parquet_storage).tokens())


def test_features_break_ties_by_sample_id():
    # Two samples share date, station, coordinates, matrix and value: sample_id orders them on every backend.
    twins = _features().iloc[[1, 1]].assign(sample_id=[21, 20])
    repository = FeatureRepository(MemoryStorage({FEATURE_TABLE: twins}))
    assert list(repository.features()["sample_id"]) == [20, 21]


# --- SubstanceRepository ----------------------------------------------------------------------------

def _substances() -> pd.DataFrame:
    return pd.DataFrame({
        "publication_date": ["2026-12-11"] * 3,
        "sample_id": [11, 10, 10],
        "substance": ["PFOS", "PFOS", "PFOA"],
        "value": np.array([0.0, 12.0, 0.0], dtype="float32"),
        "detected": [False, True, False],
    })


def test_substances_are_sorted_by_sample_and_substance_and_read_only_their_columns():
    substances = SubstanceRepository(MemoryStorage({SUBSTANCES_TABLE: _substances()})).substances()
    assert list(substances.columns) == list(SUBSTANCE_COLUMNS)
    assert list(zip(substances["sample_id"], substances["substance"])) == [(10, "PFOA"), (10, "PFOS"), (11, "PFOS")]
    assert list(substances.index) == [0, 1, 2]


def test_substances_of_a_missing_table_raise():
    with pytest.raises(TableNotFound):
        SubstanceRepository(MemoryStorage({})).substances()
