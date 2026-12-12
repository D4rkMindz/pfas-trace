"""Tests for the hurdle heads and loss of HurdleRegressor and the context input of OptimizedCNN."""
import math

import pytest
import torch
import torch.nn.functional as F

from pfas_trace.model import chemicals
from pfas_trace.model.cnn import OptimizedCNN, Simple1DCNN

N_SOURCES = 5
N_MATRICES = 3
SMALL = dict(encoder_channels=(8,), source_embedding_dim=2, matrix_embedding_dim=2, hidden_units=(16,))


def _inputs(batch: int, n_context: int) -> torch.Tensor:
    grid = torch.randn(batch, N_SOURCES * 4)
    matrix = torch.randint(0, N_MATRICES, (batch, 1)).float()
    context = torch.randn(batch, n_context)
    return torch.cat([grid, matrix, context], dim=1)


# --- HurdleRegressor --------------------------------------------------------------------------------

def test_hurdle_outputs_combine_probability_and_clamped_level():
    model = OptimizedCNN(N_SOURCES, N_MATRICES, **SMALL).eval()
    with torch.no_grad():
        model.level_head.bias.fill_(-50.0)  # forces negative levels for some rows
        model.level_head.weight.normal_()
        out = model.outputs(_inputs(16, 0))

    assert set(out) >= {"prediction", "logit", "level", "p_nonzero"}
    torch.testing.assert_close(out["p_nonzero"], torch.sigmoid(out["logit"]))
    torch.testing.assert_close(out["prediction"], torch.sigmoid(out["logit"]) * out["level"].clamp(min=0))
    assert (out["prediction"] >= 0).all()


@pytest.mark.parametrize(
    ("nonzero_rate", "nonzero_level"),
    [(0.28, 2.9), (0.5, 0.0), (0.9, 5.5)],
)
def test_hurdle_head_biases_start_at_training_statistics(nonzero_rate, nonzero_level):
    model = OptimizedCNN(N_SOURCES, N_MATRICES, nonzero_rate=nonzero_rate, nonzero_level=nonzero_level, **SMALL)
    expected_logit = math.log(nonzero_rate / (1 - nonzero_rate))
    assert model.nonzero_head.bias.item() == pytest.approx(expected_logit, abs=1e-6)
    assert model.level_head.bias.item() == pytest.approx(nonzero_level, abs=1e-6)


def _manual_terms(outputs, target, weight, level_loss_weight):
    is_nonzero = (target > 0).float()
    w = torch.ones_like(target) if weight is None else weight
    bce_rows = F.binary_cross_entropy_with_logits(outputs["logit"], is_nonzero, reduction="none")
    bce = (bce_rows * w).sum() / w.sum()
    level_w = is_nonzero * w
    level_mse = (((outputs["level"] - target) ** 2) * level_w).sum() / level_w.sum()
    mse = (((outputs["prediction"] - target) ** 2) * w).sum() / w.sum()
    return {"loss": bce + level_loss_weight * level_mse, "bce": bce, "level_mse": level_mse, "mse": mse}


@pytest.mark.parametrize("level_loss_weight", [1.0, 0.25])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_hurdle_loss_terms(level_loss_weight, weighted):
    model = OptimizedCNN(N_SOURCES, N_MATRICES, level_loss_weight=level_loss_weight, **SMALL)
    logit = torch.tensor([0.5, -1.0, 2.0, 0.0])
    level = torch.tensor([1.0, 3.0, 2.0, -0.5])
    outputs = {
        "logit": logit,
        "level": level,
        "prediction": torch.sigmoid(logit) * level.clamp(min=0),
    }
    target = torch.tensor([0.0, 2.0, 0.0, 1.5])
    weight = torch.tensor([1.0, 2.0, 0.5, 1.0]) if weighted else None

    terms = model.loss_terms(outputs, target, weight)
    expected = _manual_terms(outputs, target, weight, level_loss_weight)

    assert set(terms) >= {"loss", "bce", "level_mse", "mse"}
    for key, value in expected.items():
        torch.testing.assert_close(terms[key], value, msg=key)


def test_hurdle_level_mse_ignores_rows_with_zero_target():
    model = OptimizedCNN(N_SOURCES, N_MATRICES, **SMALL)
    target = torch.tensor([0.0, 2.0])
    base = {"logit": torch.zeros(2), "level": torch.tensor([0.0, 2.5]), "prediction": torch.zeros(2)}
    changed = {**base, "level": torch.tensor([100.0, 2.5])}  # only the zero-target row changes

    a = model.loss_terms(base, target)["level_mse"]
    b = model.loss_terms(changed, target)["level_mse"]
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, torch.tensor(0.25))


# --- OptimizedCNN context input ---------------------------------------------------------------------

def _shapes(model: torch.nn.Module) -> dict[str, tuple[int, ...]]:
    return {name: tuple(p.shape) for name, p in model.named_parameters()}


def test_optimized_cnn_without_context_matches_the_original_model():
    torch.manual_seed(0)
    original = OptimizedCNN(N_SOURCES, N_MATRICES, **SMALL)
    torch.manual_seed(0)
    explicit = OptimizedCNN(N_SOURCES, N_MATRICES, n_context=0, **SMALL)

    assert _shapes(original) == _shapes(explicit)
    assert sum(p.numel() for p in original.parameters()) == sum(p.numel() for p in explicit.parameters())

    x = _inputs(4, 0)
    assert x.shape[1] == N_SOURCES * 4 + 1
    original.eval(), explicit.eval()
    with torch.no_grad():
        torch.testing.assert_close(original(x), explicit(x))


def test_optimized_cnn_with_context_has_one_more_trunk_input():
    without = OptimizedCNN(N_SOURCES, N_MATRICES, **SMALL)
    with_context = OptimizedCNN(N_SOURCES, N_MATRICES, n_context=1, **SMALL)
    assert with_context.trunk[0].in_features == without.trunk[0].in_features + 1


def test_optimized_cnn_context_column_changes_the_prediction():
    model = OptimizedCNN(N_SOURCES, N_MATRICES, n_context=1, **SMALL).eval()
    x = _inputs(8, 1)
    assert x.shape[1] == N_SOURCES * 4 + 1 + 1
    shifted = x.clone()
    shifted[:, -1] += 3.0

    with torch.no_grad():
        prediction = model(x)
        prediction_shifted = model(shifted)
    assert prediction.shape == (8,)
    assert not torch.allclose(prediction, prediction_shifted)


def test_optimized_cnn_eval_is_deterministic():
    model = OptimizedCNN(N_SOURCES, N_MATRICES, n_context=1, **SMALL).eval()
    x = _inputs(8, 1)
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(x))


def test_simple_cnn_uses_the_context_columns_after_the_features():
    model = Simple1DCNN(n_features=20, conv_channels=(4,), kernel_size=3, n_context=3).eval()
    x = torch.randn(6, 23)
    with torch.no_grad():
        out = model.outputs(x)["prediction"]
        changed = x.clone()
        changed[:, 20:] += 5.0
        assert out.shape == (6,)
        assert not torch.allclose(model.outputs(changed)["prediction"], out)


# --- per-chemical heads -----------------------------------------------------------------------------

CHEMICALS = ("A", "B", "C", "D")
N_CHEMICALS = len(CHEMICALS)


def _chemical_target(batch: int) -> torch.Tensor:
    """log1p sum, then 4 chemicals: the last one never analysed, row 0's panel unknown (nothing analysed)."""
    values = torch.tensor([[0.0, 1.5, 0.0, math.nan]] * batch)
    values[0] = math.nan
    total = torch.log1p(torch.expm1(torch.nan_to_num(values)).sum(dim=1))
    return torch.cat([total[:, None], values], dim=1)


@pytest.mark.parametrize("make_model", [
    lambda: OptimizedCNN(N_SOURCES, N_MATRICES, chemicals=CHEMICALS, nonzero_rate=[0.1, 0.2, 0.3, 0.4],
                         nonzero_level=[1.0, 2.0, 3.0, 4.0], panel_rate=[0.9, 0.9, 0.5, 0.1], **SMALL),
    lambda: Simple1DCNN(n_features=N_SOURCES * 4 + 1, conv_channels=(4,), kernel_size=3, chemicals=CHEMICALS,
                        nonzero_rate=[0.1, 0.2, 0.3, 0.4], nonzero_level=[1.0, 2.0, 3.0, 4.0],
                        panel_rate=[0.9, 0.9, 0.5, 0.1]),
])
def test_per_chemical_heads_predict_the_expected_panel_sum_and_train_on_analysed_ones(make_model):
    model = make_model()
    x, target = _inputs(8, 0), _chemical_target(8)

    out = model.outputs(x)
    terms = model.loss_terms(out, target)
    terms["loss"].backward()

    assert out["p_chemical"].shape == out["level_chemical"].shape == out["panel_chemical"].shape == (8, N_CHEMICALS)
    assert torch.allclose(torch.sigmoid(model.nonzero_head.bias), torch.tensor([0.1, 0.2, 0.3, 0.4]))
    assert torch.allclose(model.level_head.bias, torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.allclose(torch.sigmoid(model.panel_head.bias), torch.tensor([0.9, 0.9, 0.5, 0.1]))
    p, level, panel = (out[key].detach().numpy().astype("float64") for key in ("p_chemical", "level_chemical", "panel_chemical"))
    expected = chemicals.panel_sum(panel * p, level)[0]
    torch.testing.assert_close(out["prediction"].detach(), torch.from_numpy(expected).float(), rtol=1e-4, atol=1e-5)
    assert all(torch.isfinite(value) for value in terms.values())
    # The never-analysed chemical gets no gradient from the hurdle terms or the panel sum, only from the panel term.
    assert model.nonzero_head.weight.grad[3].abs().max() == 0
    assert model.level_head.weight.grad[3].abs().max() == 0
    assert model.panel_head.weight.grad[3].abs().max() > 0


def test_per_chemical_level_loss_counts_only_detected_chemicals():
    model = OptimizedCNN(N_SOURCES, N_MATRICES, chemicals=CHEMICALS, **SMALL)
    out = model.outputs(_inputs(8, 0))
    target = _chemical_target(8)

    terms = model.loss_terms(out, target)

    expected = ((out["level_chemical"][1:, 1] - 1.5) ** 2).mean()
    torch.testing.assert_close(terms["level_mse"], expected)


def test_panel_term_learns_which_chemicals_a_known_panel_holds_and_skips_unknown_panels():
    model = OptimizedCNN(N_SOURCES, N_MATRICES, chemicals=CHEMICALS, **SMALL)
    out = model.outputs(_inputs(8, 0))
    target = _chemical_target(8)

    terms = model.loss_terms(out, target)

    analysed = torch.tensor([1.0, 1.0, 1.0, 0.0]).expand(7, -1)  # rows 1-7; row 0's panel is unknown
    expected = F.binary_cross_entropy_with_logits(out["panel_logit_chemical"][1:], analysed)
    torch.testing.assert_close(terms["panel_bce"], expected)
