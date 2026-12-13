"""Tests for the category encoders, the context preprocessor and FacilityTokenEncoder."""
import numpy as np
import pandas as pd
import pytest

from pfas_trace.model.preprocessing import (
    TOKEN_CATEGORY_FIELDS,
    TOKEN_VALUE_FIELDS,
    TOKEN_WIDTH,
    CategoryEncoder,
    FacilityTokenEncoder,
    MatrixEncoder,
    make_context_preprocessor,
)
from pfas_trace.repository.features import TOKEN_COLUMNS


def make_tokens(rows: list[tuple]) -> pd.DataFrame:
    """Build a token table from (location_id, rank, source_group, category, type, distance_km, sin, cos)."""
    return pd.DataFrame(rows, columns=list(TOKEN_COLUMNS))


# --- CategoryEncoder / MatrixEncoder ----------------------------------------------------------------

def test_category_encoder_learns_sorted_unique_categories():
    encoder = CategoryEncoder().fit(pd.Series(["b", "a", "c", "a", "b"]))
    assert encoder.categories_ == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [("a", 0), ("b", 1), ("c", 2), ("unseen", 3)],
)
@pytest.mark.parametrize("padding", [False, True])
def test_category_encoder_maps_known_in_sorted_order_and_unseen_to_unknown_index(value, expected, padding):
    encoder = CategoryEncoder(padding=padding).fit(pd.Series(["c", "a", "b"]))
    assert encoder.unknown_index == 3
    assert encoder.transform(pd.Series([value]))[0] == expected


@pytest.mark.parametrize(
    ("encoder_class", "padding", "n_indices"),
    [(CategoryEncoder, False, 4), (CategoryEncoder, True, 5), (MatrixEncoder, False, 4)],
)
def test_category_encoder_n_indices(encoder_class, padding, n_indices):
    kwargs = {"padding": padding} if padding else {}
    encoder = encoder_class(**kwargs).fit(pd.Series(["x", "y", "z"]))
    assert encoder.n_indices == n_indices


def test_category_encoder_with_padding_has_pad_index_after_unknown():
    encoder = CategoryEncoder(padding=True).fit(pd.Series(["x", "y", "z"]))
    assert encoder.pad_index == 4


@pytest.mark.parametrize("encoder", [CategoryEncoder(), MatrixEncoder()], ids=["category", "matrix"])
def test_encoder_without_padding_raises_on_pad_index(encoder):
    encoder.fit(pd.Series(["x", "y"]))
    with pytest.raises(AttributeError):
        _ = encoder.pad_index


def test_category_encoder_transform_returns_float32_array():
    encoder = CategoryEncoder().fit(pd.Series(["a", "b"]))
    result = encoder.transform(pd.Series(["b", "a", "q"]))
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, [1.0, 0.0, 2.0])


def test_matrix_encoder_maps_unseen_matrix_to_last_index():
    encoder = MatrixEncoder().fit(pd.Series(["Groundwater", "Surface water", "Groundwater"]))
    result = encoder.transform(pd.Series(["Surface water", "Groundwater", "Sediment"]))
    np.testing.assert_array_equal(result, [1.0, 0.0, 2.0])
    assert encoder.n_indices == 3


# --- make_context_preprocessor ----------------------------------------------------------------------

def test_make_context_preprocessor_defaults_to_the_standardised_year():
    out = make_context_preprocessor().fit_transform(pd.DataFrame({"year": [2020, 2022]}))
    np.testing.assert_allclose(out.ravel(), [-1.0, 1.0])


def test_make_context_preprocessor_encodes_all_context_columns():
    columns = ["year", "month", "n_substances", "dataset_name"]
    frame = pd.DataFrame({
        "year": [2020, 2021, 2022, 2023],
        "month": pd.array([1, 2, 3, 4], "Int8"),
        "n_substances": pd.array([10, pd.NA, 30, 20], "Int16"),
        "dataset_name": pd.array(["a", "a", "a", "rare"], "string"),
    })
    preprocessor = make_context_preprocessor(columns, min_frequency=2).fit(frame[columns])
    names = list(preprocessor.get_feature_names_out())
    assert names == ["year", "month", "n_substances", "missingindicator_n_substances",
                     "dataset_name_a", "dataset_name_infrequent_sklearn"]
    out = preprocessor.transform(frame[columns])
    assert out.shape == (4, 6)
    assert np.isfinite(out).all()
    assert out[:, 3].argmax() == 1  # the missing flag marks the row with NA
    assert out[1, 2] == pytest.approx(0.0)  # NA becomes the median, so its standardised value is the mean
    assert out[:, 4:].tolist() == [[1, 0], [1, 0], [1, 0], [0, 1]]  # the rare programme shares the infrequent column
    unseen = preprocessor.transform(frame[columns].assign(dataset_name="new"))
    assert unseen[:, 4:].tolist() == [[0, 1]] * 4


def test_make_context_preprocessor_one_hot_encodes_the_matrix_after_the_year():
    frame = pd.DataFrame({"year": [2020, 2022, 2021], "matrix": ["Groundwater", "Surface water", "Groundwater"]})
    preprocessor = make_context_preprocessor(["year", "matrix"], min_frequency=1).fit(frame)

    assert list(preprocessor.get_feature_names_out()) == ["year", "matrix_Groundwater", "matrix_Surface water"]
    assert preprocessor.transform(frame.assign(matrix="Soil"))[:, 1:].tolist() == [[0, 0]] * 3


# --- token constants --------------------------------------------------------------------------------

def test_token_constants():
    assert TOKEN_CATEGORY_FIELDS == ("source_group", "category", "type")
    assert TOKEN_VALUE_FIELDS == ("distance_km", "bearing_sin", "bearing_cos")
    assert TOKEN_WIDTH == 6


# --- FacilityTokenEncoder ---------------------------------------------------------------------------

K = 3

# Location 0: ranks 1 and 2. Location 2: ranks 1 and 4 (rank 4 > K). Location 5 is not a fit location.
TOKENS = make_tokens([
    (0, 1, "landfill", "waste", "site", 1.0, 0.0, 1.0),
    (0, 2, "airport", "transport", "civil", 3.0, 1.0, 0.0),
    (2, 1, "airport", "transport", "military", 7.0, -1.0, 0.0),
    (2, 4, "landfill", "waste", "site", 15.0, 0.5, 0.5),
    (5, 1, "chemical", "industry", "plant", 0.5, 0.2, 0.8),
])
FIT_LOCATIONS = pd.Series([0, 2, 2])


@pytest.fixture
def encoder() -> FacilityTokenEncoder:
    return FacilityTokenEncoder(k=K).fit(TOKENS, FIT_LOCATIONS)


def _slots(encoder: FacilityTokenEncoder, location_ids: list[int], tokens: pd.DataFrame = TOKENS) -> np.ndarray:
    return encoder.transform(pd.Series(location_ids), tokens).reshape(len(location_ids), K, TOKEN_WIDTH)


def _pad_slot(encoder: FacilityTokenEncoder) -> list[float]:
    return [encoder.pad_indices[field] for field in TOKEN_CATEGORY_FIELDS] + [0.0, 0.0, 0.0]


def test_facility_encoder_fits_only_on_tokens_of_the_given_locations(encoder):
    assert encoder.encoders_["source_group"].categories_ == ["airport", "landfill"]
    assert encoder.encoders_["category"].categories_ == ["transport", "waste"]
    assert encoder.encoders_["type"].categories_ == ["civil", "military", "site"]
    assert all(encoder.encoders_[field].padding for field in TOKEN_CATEGORY_FIELDS)

    # Location 0 and 2 tokens, ranks > k included: fit uses every token of the fit locations.
    log_distance = np.log1p([1.0, 3.0, 7.0, 15.0])
    assert encoder.distance_mean_ == pytest.approx(log_distance.mean())
    assert encoder.distance_scale_ == pytest.approx(log_distance.std())


def test_facility_encoder_indices_and_width(encoder):
    assert encoder.n_indices == {"source_group": 4, "category": 4, "type": 5}
    assert encoder.pad_indices == {"source_group": 3, "category": 3, "type": 4}
    assert encoder.width == K * TOKEN_WIDTH


def test_facility_encoder_transform_shape_and_dtype(encoder):
    result = encoder.transform(pd.Series([0, 2, 5, 0]), TOKENS)
    assert result.shape == (4, K * TOKEN_WIDTH)
    assert result.dtype == np.float32


def test_facility_encoder_transform_fills_slots_by_rank(encoder):
    slots = _slots(encoder, [0])[0]
    mean, scale = encoder.distance_mean_, encoder.distance_scale_
    expected = np.array([
        [1, 1, 2, (np.log1p(1.0) - mean) / scale, 0.0, 1.0],  # rank 1: landfill, waste, site
        [0, 0, 0, (np.log1p(3.0) - mean) / scale, 1.0, 0.0],  # rank 2: airport, transport, civil
        _pad_slot(encoder),                                   # rank 3: no token
    ], dtype=np.float32)
    np.testing.assert_allclose(slots, expected, rtol=1e-6, atol=1e-6)


def test_facility_encoder_ignores_ranks_above_k(encoder):
    slots = _slots(encoder, [2])[0]
    mean, scale = encoder.distance_mean_, encoder.distance_scale_
    np.testing.assert_allclose(slots[0], [0, 0, 1, (np.log1p(7.0) - mean) / scale, -1.0, 0.0], atol=1e-6)
    # Rank 4 lies beyond k=3, so slots 2 and 3 stay empty.
    np.testing.assert_array_equal(slots[1], _pad_slot(encoder))
    np.testing.assert_array_equal(slots[2], _pad_slot(encoder))


def test_facility_encoder_maps_categories_unseen_in_fit_to_unknown_index(encoder):
    slots = _slots(encoder, [5])[0]
    unknown = [encoder.encoders_[field].unknown_index for field in TOKEN_CATEGORY_FIELDS]
    np.testing.assert_array_equal(slots[0, :3], unknown)
    np.testing.assert_allclose(slots[0, 3:], [(np.log1p(0.5) - encoder.distance_mean_) / encoder.distance_scale_,
                                              0.2, 0.8], atol=1e-6)


@pytest.mark.parametrize(
    "location_id",
    [1, 99, -1],
    ids=["no_tokens_between_ids", "larger_than_any_token_id", "negative"],
)
def test_facility_encoder_location_without_tokens_gets_only_padding(encoder, location_id):
    slots = _slots(encoder, [location_id])[0]
    expected = np.tile(np.array(_pad_slot(encoder), dtype=np.float32), (K, 1))
    np.testing.assert_array_equal(slots, expected)


def test_facility_encoder_rows_follow_the_order_of_location_ids(encoder):
    slots = _slots(encoder, [2, 0, 2])
    np.testing.assert_array_equal(slots[0], slots[2])
    np.testing.assert_array_equal(slots[1], _slots(encoder, [0])[0])


def test_facility_encoder_transform_with_empty_token_table_pads_everything(encoder):
    slots = _slots(encoder, [0, 3], tokens=TOKENS.iloc[0:0])
    expected = np.tile(np.array(_pad_slot(encoder), dtype=np.float32), (2, K, 1))
    np.testing.assert_array_equal(slots, expected)
