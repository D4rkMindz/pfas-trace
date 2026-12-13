"""Tests for SourceTransformer and FacilityTransformer: shapes, attention, masking, gradients."""
import pytest
import torch
import torch.nn as nn

from pfas_trace.model.preprocessing import TOKEN_WIDTH
from pfas_trace.model.transformer import FacilityTransformer, OptimizedSourceTransformer, SourceTransformer

N_SOURCES = 5
N_MATRICES = 3
K = 4
SMALL = dict(d_model=16, n_heads=2, n_layers=2, ffn_dim=32, hidden_units=(16,))

N_INDICES = {"source_group": 6, "category": 5, "type": 7}
PAD_INDICES = {"source_group": 5, "category": 4, "type": 6}  # last index of each field, as in the encoder
OUTPUT_KEYS = ("prediction", "logit", "level", "p_nonzero")


def _source_inputs(batch: int, n_context: int = 1) -> torch.Tensor:
    grid = torch.randn(batch, N_SOURCES * 4)
    matrix = torch.randint(0, N_MATRICES, (batch, 1)).float()
    return torch.cat([grid, matrix, torch.randn(batch, n_context)], dim=1)


def _real_slot(generator: torch.Generator) -> list[float]:
    """A slot with valid, non-pad category indices and random values."""
    group = torch.randint(0, PAD_INDICES["source_group"], (1,), generator=generator).item()
    category = torch.randint(0, PAD_INDICES["category"], (1,), generator=generator).item()
    kind = torch.randint(0, PAD_INDICES["type"], (1,), generator=generator).item()
    values = torch.randn(3, generator=generator).tolist()
    return [group, category, kind, *values]


def _pad_slot() -> list[float]:
    return [PAD_INDICES["source_group"], PAD_INDICES["category"], PAD_INDICES["type"], 0.0, 0.0, 0.0]


def _facility_inputs(n_real: list[int], n_context: int = 1, seed: int = 0) -> torch.Tensor:
    """One row per entry of `n_real`: that many real slots first, padding after."""
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for count in n_real:
        slots = [_real_slot(generator) if s < count else _pad_slot() for s in range(K)]
        matrix = [float(torch.randint(0, N_MATRICES, (1,), generator=generator).item())]
        context = torch.randn(n_context, generator=generator).tolist()
        rows.append([v for slot in slots for v in slot] + matrix + context)
    return torch.tensor(rows, dtype=torch.float32)


def _source_model(**kwargs) -> SourceTransformer:
    return SourceTransformer(N_SOURCES, N_MATRICES, **{**SMALL, **kwargs})


def _facility_model(**kwargs) -> FacilityTransformer:
    return FacilityTransformer(N_MATRICES, N_INDICES, PAD_INDICES, k=K, **{**SMALL, **kwargs})


TINY = dict(d_model=8, n_heads=2, n_layers=1, ffn_dim=16, hidden_units=(8,))


def _optimized_model(**kwargs) -> OptimizedSourceTransformer:
    return OptimizedSourceTransformer(
        N_SOURCES, N_MATRICES, year_edges=[0.0, 1.0, 2.0, 3.0], **{**TINY, **kwargs}
    )


# --- SourceTransformer ------------------------------------------------------------------------------

@pytest.mark.parametrize("n_context", [1, 0])
def test_source_transformer_output_shapes(n_context):
    model = _source_model(n_context=n_context).eval()
    x = _source_inputs(6, n_context)
    assert x.shape[1] == N_SOURCES * 4 + 1 + n_context
    with torch.no_grad():
        out = model.outputs(x)
    for key in OUTPUT_KEYS:
        assert out[key].shape == (6,), key
    assert out["cls_attention"].shape == (6, N_SOURCES)


def test_source_transformer_cls_attention_is_a_partial_distribution():
    model = _source_model().eval()
    with torch.no_grad():
        attention = model.outputs(_source_inputs(6))["cls_attention"]
    assert (attention >= 0).all()
    assert (attention.sum(dim=1) <= 1 + 1e-6).all()


def test_source_transformer_forward_returns_the_prediction():
    model = _source_model().eval()
    x = _source_inputs(6)
    with torch.no_grad():
        torch.testing.assert_close(model(x), model.outputs(x)["prediction"])


def test_source_transformer_context_column_changes_the_prediction():
    model = _source_model().eval()
    x = _source_inputs(6)
    shifted = x.clone()
    shifted[:, -1] += 3.0
    with torch.no_grad():
        assert not torch.allclose(model(x), model(shifted))


# --- OptimizedSourceTransformer ---------------------------------------------------------------------

def test_optimized_source_transformer_output_shapes():
    model = _optimized_model().eval()
    with torch.no_grad():
        out = model.outputs(_source_inputs(6))
    assert out["prediction"].shape == (6,)
    assert out["cls_attention"].shape == (6, N_SOURCES)


def test_optimized_source_transformer_with_more_context_columns():
    model = _optimized_model(n_context=4).eval()
    with torch.no_grad():
        out = model.outputs(_source_inputs(6, 4))
    assert out["prediction"].shape == (6,)
    assert model.context_projection.in_features == 3 + 3  # 3 year bins + 3 pass-through columns


def test_optimized_source_transformer_rejects_no_context():
    with pytest.raises(ValueError):
        _optimized_model(n_context=0)


def test_optimized_source_transformer_year_encoding():
    model = _optimized_model()
    model.context_projection = nn.Identity()
    years = torch.tensor([[1.5], [-1.0], [4.0]])
    expected = torch.tensor([[1.0, 0.5, 0.0], [-1.0, 0.0, 0.0], [1.0, 1.0, 2.0]])
    torch.testing.assert_close(model.context_token(years), expected)


def test_optimized_source_transformer_token_dropout_only_in_training():
    x = _source_inputs(8)
    model = _optimized_model(token_dropout=0.5, dropout=0.0).eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(x))
        model.train()
        assert not torch.allclose(model(x), model(x))


def test_optimized_source_transformer_loss_adds_the_prediction_mse():
    model = _optimized_model(prediction_loss_weight=0.7).eval()
    target = torch.rand(6) * 3
    target[:2] = 0.0
    terms = model.loss_terms(model.outputs(_source_inputs(6)), target)
    expected = terms["bce"] + terms["level_mse"] + 0.7 * terms["mse"]
    torch.testing.assert_close(terms["loss"], expected)


# --- FacilityTransformer ----------------------------------------------------------------------------

def test_facility_transformer_output_shapes():
    model = _facility_model().eval()
    x = _facility_inputs([4, 2, 0])
    assert x.shape[1] == K * TOKEN_WIDTH + 1 + 1
    with torch.no_grad():
        out = model.outputs(x)
    for key in OUTPUT_KEYS:
        assert out[key].shape == (3,), key
    assert out["cls_attention"].shape == (3, K)
    assert (out["cls_attention"] >= 0).all()
    assert (out["cls_attention"].sum(dim=1) <= 1 + 1e-6).all()


def test_facility_transformer_cls_attention_is_exactly_zero_for_padded_slots():
    model = _facility_model().eval()
    with torch.no_grad():
        attention = model.outputs(_facility_inputs([2, 1, 3]))["cls_attention"]
    assert attention[0, 2:].eq(0).all()
    assert attention[1, 1:].eq(0).all()
    assert attention[2, 3:].eq(0).all()
    assert (attention[0, :2] > 0).all()


# (field position in the slot, replacement value). Category replacements stay valid indices but not the
# source_group pad index, which would turn the slot into a padded one anyway.
PADDED_SLOT_CHANGES = [
    (1, 0.0),   # category -> a real category
    (2, 3.0),   # type -> a real type
    (3, 7.5),   # standardised distance
    (4, -0.9),  # bearing sine
    (5, 0.4),   # bearing cosine
]


@pytest.mark.parametrize(("position", "value"), PADDED_SLOT_CHANGES,
                         ids=["category", "type", "distance", "bearing_sin", "bearing_cos"])
def test_facility_transformer_ignores_any_value_of_a_padded_slot(position, value):
    model = _facility_model().eval()
    x = _facility_inputs([2, 3])
    changed = x.clone()
    for row, first_pad_slot in ((0, 2), (1, 3)):
        changed[row, first_pad_slot * TOKEN_WIDTH + position] = value

    with torch.no_grad():
        before, after = model.outputs(x), model.outputs(changed)
    torch.testing.assert_close(before["prediction"], after["prediction"])
    torch.testing.assert_close(before["cls_attention"], after["cls_attention"])


def test_facility_transformer_ignores_all_values_of_a_padded_slot_changed_together():
    model = _facility_model().eval()
    x = _facility_inputs([1])
    changed = x.clone()
    for slot in range(1, K):
        base = slot * TOKEN_WIDTH
        changed[0, base + 1:base + TOKEN_WIDTH] = torch.tensor([1.0, 2.0, -3.0, 0.7, -0.7])

    with torch.no_grad():
        before, after = model.outputs(x), model.outputs(changed)
    torch.testing.assert_close(before["prediction"], after["prediction"])
    torch.testing.assert_close(before["cls_attention"], after["cls_attention"])


def test_facility_transformer_all_padded_row_gives_a_finite_prediction():
    model = _facility_model().eval()
    with torch.no_grad():
        out = model.outputs(_facility_inputs([0, 0]))
    for key in OUTPUT_KEYS:
        assert torch.isfinite(out[key]).all(), key
    assert out["cls_attention"].eq(0).all()


@pytest.mark.parametrize("position", [0, 1, 2, 3, 4, 5],
                         ids=["source_group", "category", "type", "distance", "bearing_sin", "bearing_cos"])
def test_facility_transformer_real_tokens_influence_the_prediction(position):
    model = _facility_model().eval()
    x = _facility_inputs([3])
    changed = x.clone()
    current = changed[0, position].item()
    # Category fields move to another real index; values shift by a large amount.
    changed[0, position] = (current + 1) % 3 if position < 3 else current + 5.0

    with torch.no_grad():
        assert not torch.allclose(model(x), model(changed))


def test_facility_transformer_adding_a_real_token_changes_the_prediction():
    model = _facility_model().eval()
    x = _facility_inputs([1])
    with_token = x.clone()
    with_token[0, TOKEN_WIDTH:2 * TOKEN_WIDTH] = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.0, 1.0])
    with torch.no_grad():
        assert not torch.allclose(model(x), model(with_token))


def test_facility_transformer_forward_returns_the_prediction():
    model = _facility_model().eval()
    x = _facility_inputs([4, 1])
    with torch.no_grad():
        torch.testing.assert_close(model(x), model.outputs(x)["prediction"])


# --- both transformers ------------------------------------------------------------------------------

MODELS = [
    pytest.param(lambda: _source_model(), lambda: _source_inputs(6), id="source"),
    pytest.param(lambda: _source_model(n_context=0), lambda: _source_inputs(6, n_context=0), id="source_no_context"),
    pytest.param(lambda: _facility_model(), lambda: _facility_inputs([4, 2, 0, 1, 3, 4]), id="facility"),
    pytest.param(lambda: _facility_model(n_context=0), lambda: _facility_inputs([4, 2, 0, 1, 3, 4], n_context=0),
                 id="facility_no_context"),
]


@pytest.mark.parametrize(("make_model", "make_inputs"), MODELS)
def test_transformer_backward_produces_gradients(make_model, make_inputs):
    model = make_model().train()
    x = make_inputs()
    target = torch.tensor([0.0, 1.5, 0.0, 2.0, 3.0, 0.0])

    loss = model.loss_terms(model.outputs(x), target)["loss"]
    loss.backward()

    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    assert model.level_head.weight.grad is not None and model.level_head.weight.grad.abs().sum() > 0
    assert model.nonzero_head.weight.grad is not None and model.nonzero_head.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(("make_model", "make_inputs"), MODELS)
def test_transformer_eval_is_deterministic(make_model, make_inputs):
    model = make_model().eval()
    x = make_inputs()
    with torch.no_grad():
        first, second = model.outputs(x), model.outputs(x)
    for key in (*OUTPUT_KEYS, "cls_attention"):
        torch.testing.assert_close(first[key], second[key], msg=key)


@pytest.mark.parametrize(("make_model", "make_inputs"), [
    pytest.param(lambda: _optimized_model(chemicals=("A", "B", "C")), lambda: _source_inputs(6), id="optimized_source"),
    pytest.param(lambda: _facility_model(chemicals=("A", "B", "C")), lambda: _facility_inputs([4, 2, 0, 1, 3, 4]), id="facility"),
])
def test_transformer_with_per_chemical_heads_trains_on_the_analysed_chemicals(make_model, make_inputs):
    model = make_model().train()
    values = torch.tensor([[0.0, 1.5, float("nan")]] * 6)
    target = torch.cat([torch.log1p(torch.expm1(torch.nan_to_num(values)).sum(dim=1))[:, None], values], dim=1)

    out = model.outputs(make_inputs())
    model.loss_terms(out, target)["loss"].backward()

    assert out["p_chemical"].shape == (6, 3) and out["prediction"].shape == (6,)
    assert out["cls_attention"].shape[0] == 6
    assert model.level_head.weight.grad[1].abs().sum() > 0
    assert model.level_head.weight.grad[2].abs().sum() == 0
