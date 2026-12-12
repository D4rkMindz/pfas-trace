"""CNN regressors for `log1p(pfas_sum)`.

Every model implements the small interface the shared training loop in
`pfas_trace.model.training` relies on:

- `outputs(x)` returns a dict of tensors, at least `"prediction"` (log1p scale)
- `loss_terms(outputs, target, weight)` returns a dict of scalar tensors, at least `"loss"`
  (the term that is optimised); the other entries are logged per epoch
- `forward(x)` returns only the prediction, so MLflow's pyfunc flavour serves it as is

A hurdle model with `chemicals` predicts each of them: `p_chemical` (detected, if analysed), `level_chemical`
(log1p value, if detected) and `panel_chemical` (the chance that a lab analyses it at that place: the expected panel).
Its prediction is the sum over the expected panel (`panel_sum` of panel_chemical * p_chemical), what a typical lab
there would measure. It trains on targets of `1 + len(chemicals)` columns: log1p(pfas_sum), then the log1p value of
each chemical, NaN where the sample's lab did not analyse it; a row without any chemical has an unknown panel.
"""
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _weighted_mean(values: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    if weight is None:
        return values.mean()
    return (values * weight).sum() / weight.sum().clamp_min(1e-12)


def _log_odds(rate: float | Sequence[float], width: int) -> torch.Tensor:
    rate = torch.as_tensor(rate, dtype=torch.float32).clamp(1e-4, 1 - 1e-4).expand(width)
    return torch.log(rate / (1 - rate))


def panel_sum(
    p: torch.Tensor, level: torch.Tensor, panel: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The torch twin of `pfas_trace.model.chemicals.panel_sum`: (log1p sum, P(any detected)) per row."""
    p = p if panel is None else p * panel
    p_any = 1 - torch.prod(1 - p, dim=1)
    expected = (p * torch.expm1(level.clamp_min(0.0))).sum(dim=1)
    return p_any * torch.log1p(expected / p_any.clamp_min(1e-12)), p_any


class RegressionCNN(nn.Module):
    """Base class: prediction via `outputs`, weighted MSE as the default loss."""

    def outputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def loss_terms(
        self,
        outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        mse = _weighted_mean((outputs["prediction"] - target) ** 2, weight)
        return {"loss": mse, "mse": mse}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.outputs(x)["prediction"]


class HurdleRegressor(RegressionCNN):
    """Base of the hurdle models (`OptimizedCNN`, the transformers in `pfas_trace.model.transformer`).

    Two heads on a shared hidden vector, because 72% of the targets are exactly 0: `logit` for
    P(pfas_sum > 0) and `level` for log1p(pfas_sum) given it is > 0. The prediction is the
    expectation P * level. The head biases start at the training statistics (`nonzero_rate`,
    `nonzero_level`) so the first epoch does not spend its updates on learning the target mean.
    The loss adds `prediction_loss_weight` times the MSE of the prediction itself (0 by default).
    """

    level_loss_weight: float = 1.0
    prediction_loss_weight: float = 0.0
    # Class defaults, so models pickled before them predict the sum.
    chemicals: tuple[str, ...] = ()
    n_chemicals: int = 0

    def _build_hurdle_heads(
        self,
        in_units: int,
        nonzero_rate: float | Sequence[float],
        nonzero_level: float | Sequence[float],
        chemicals: Sequence[str] = (),
        panel_rate: float | Sequence[float] = 0.5,
    ) -> None:
        """One pair of heads, or per chemical a pair plus the panel head; the rates and the level are scalars or one
        per chemical."""
        self.chemicals = tuple(chemicals)
        self.n_chemicals = n_chemicals = len(self.chemicals)
        width = max(n_chemicals, 1)
        self.nonzero_head = nn.Linear(in_units, width)
        self.level_head = nn.Linear(in_units, width)

        # Data-driven start: logit = log-odds of a non-zero measurement, level = mean non-zero level.
        with torch.no_grad():
            self.nonzero_head.bias.copy_(_log_odds(nonzero_rate, width))
            self.level_head.bias.copy_(torch.as_tensor(nonzero_level, dtype=torch.float32).expand(width))
        if n_chemicals:
            self.panel_head = nn.Linear(in_units, width)
            with torch.no_grad():
                self.panel_head.bias.copy_(_log_odds(panel_rate, width))

    def _hurdle_outputs(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        logit = self.nonzero_head(hidden)
        level = self.level_head(hidden)
        p_nonzero = torch.sigmoid(logit)
        if self.n_chemicals:
            panel_logit = self.panel_head(hidden)
            panel = torch.sigmoid(panel_logit)
            prediction, p_any = panel_sum(panel * p_nonzero, level)
            return {
                "prediction": prediction,
                "p_nonzero": p_any,
                "logit_chemical": logit,
                "level_chemical": level,
                "p_chemical": p_nonzero,
                "panel_logit_chemical": panel_logit,
                "panel_chemical": panel,
            }
        logit, level, p_nonzero = logit.squeeze(-1), level.squeeze(-1), p_nonzero.squeeze(-1)
        return {
            "prediction": p_nonzero * level.clamp_min(0.0),
            "logit": logit,
            "level": level,
            "p_nonzero": p_nonzero,
        }

    def loss_terms(
        self,
        outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.n_chemicals:
            return self._chemical_loss_terms(outputs, target, weight)
        is_nonzero = (target > 0).float()
        bce = _weighted_mean(
            F.binary_cross_entropy_with_logits(outputs["logit"], is_nonzero, reduction="none"),
            weight,
        )
        # The level head only learns from the measurements above zero.
        level_weight = is_nonzero if weight is None else is_nonzero * weight
        level_mse = _weighted_mean((outputs["level"] - target) ** 2, level_weight)
        mse = _weighted_mean((outputs["prediction"] - target) ** 2, weight)

        return {
            "loss": bce + self.level_loss_weight * level_mse + self.prediction_loss_weight * mse,
            "bce": bce,
            "level_mse": level_mse,
            "mse": mse,
        }

    def _chemical_loss_terms(
        self,
        outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
        weight: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """The hurdle terms per analysed chemical, the panel term (which chemicals the lab analysed) and the MSE of the
        sum over each sample's own panel; a sample whose panel is unknown (no chemical analysed) adds nothing."""
        y, values = target[:, 0], target[:, 1:]
        analysed = ~torch.isnan(values)
        values = torch.nan_to_num(values)
        detected = analysed & (values > 0)
        row_weight = torch.ones_like(y) if weight is None else weight
        known = analysed.any(dim=1) * row_weight
        bce = _weighted_mean(
            F.binary_cross_entropy_with_logits(outputs["logit_chemical"], detected.float(), reduction="none"),
            analysed * row_weight[:, None],
        )
        level_mse = _weighted_mean((outputs["level_chemical"] - values) ** 2, detected * row_weight[:, None])
        panel_bce = _weighted_mean(
            F.binary_cross_entropy_with_logits(outputs["panel_logit_chemical"], analysed.float(), reduction="none"),
            known[:, None].expand_as(analysed),
        )
        own, _ = panel_sum(outputs["p_chemical"], outputs["level_chemical"], analysed)
        mse = _weighted_mean((own - y) ** 2, known)
        return {
            "loss": bce + self.level_loss_weight * level_mse + panel_bce + self.prediction_loss_weight * mse,
            "bce": bce,
            "level_mse": level_mse,
            "panel_bce": panel_bce,
            "mse": mse,
        }


class Simple1DCNN(HurdleRegressor):
    """Iteration 1: 1D CNN regressor over the tabular distance/count feature vector.

    Treats the feature vector as a 1D signal (1 channel, length n_features)
    so that stacked Conv1d layers can learn local interactions between
    nearby distance/count columns (e.g. the three count bands of the same
    source) before pooling down to a single `pfas_sum` prediction.

    Input `x` has `n_features + n_context` columns: the conv stack sees the first `n_features`, the last
    `n_context` (standardised context columns) join the head after pooling.

    With `chemicals` the head ends in the per-chemical heads of `HurdleRegressor`, started at `nonzero_rate`,
    `nonzero_level` and `panel_rate` (one value per chemical). Otherwise it predicts the sum with MSE.
    """

    def __init__(
        self,
        n_features: int,
        conv_channels: tuple[int, ...] = (32, 64, 64),
        kernel_size: int = 5,
        dropout: float = 0.2,
        n_context: int = 0,
        chemicals: Sequence[str] = (),
        nonzero_rate: float | Sequence[float] = 0.28,
        nonzero_level: float | Sequence[float] = 2.9,
        panel_rate: float | Sequence[float] = 0.5,
    ):
        super().__init__()
        self.n_features = n_features

        conv_layers: list[nn.Module] = []
        in_channels = 1

        for out_channels in conv_channels:
            conv_layers += [
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size,
                    padding=kernel_size // 2,
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            in_channels = out_channels

        self.conv = nn.Sequential(*conv_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        head: list[nn.Module] = [nn.Flatten(), nn.Linear(in_channels + n_context, 64), nn.ReLU(), nn.Dropout(dropout)]
        if chemicals:
            self._build_hurdle_heads(64, nonzero_rate, nonzero_level, chemicals, panel_rate)
        else:
            head.append(nn.Linear(64, 1))
        self.head = nn.Sequential(*head)

    def outputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features, context = x[:, :self.n_features], x[:, self.n_features:]
        pooled = self.pool(self.conv(features.unsqueeze(1))).squeeze(-1)  # (batch, channels)
        hidden = self.head(torch.cat([pooled, context], dim=1))
        if self.n_chemicals:
            return self._hurdle_outputs(hidden)
        return {"prediction": hidden.squeeze(-1)}

    def loss_terms(
        self,
        outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.n_chemicals:
            return super().loss_terms(outputs, target, weight)
        return RegressionCNN.loss_terms(self, outputs, target, weight)


class OptimizedCNN(HurdleRegressor):
    """Iteration 2: CNN shaped by the review of the tabular features.

    Input `x` has `n_sources * n_source_features + 1 + n_context` columns:

    - the source grid, source-major: for every source group its values in
      `pfas_trace.model.preprocessing.SOURCE_FEATURE_SUFFIXES` (see `source_grid_columns`), already scaled
    - the sample matrix as integer index (stored as float, see `MatrixEncoder`), because
      PFAS levels differ by orders of magnitude between matrices
    - `n_context` standardised context columns (`year`), joined to the trunk input;
      0 (default) is the original iteration 2 model

    Architecture:

    1. The grid is reshaped to (batch, channels=4, positions=20 sources). A learned
       source embedding is appended to every position's channels.
    2. A source encoder of kernel-1 convolutions shares its weights across all sources:
       it learns once how distance and counts translate into risk. A larger kernel would
       mix neighbouring sources, which are neighbours only alphabetically.
    3. The encoded sources are flattened (keeps which source contributes what) and
       max-pooled (strongest single source), then joined with the matrix embedding and
       the context columns.
    4. A dense trunk feeds the two hurdle heads of `HurdleRegressor`.
    """

    def __init__(
        self,
        n_sources: int,
        n_matrices: int,
        n_source_features: int = 4,
        encoder_channels: tuple[int, ...] = (32, 32),
        source_embedding_dim: int = 8,
        matrix_embedding_dim: int = 4,
        hidden_units: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        nonzero_rate: float | Sequence[float] = 0.28,
        nonzero_level: float | Sequence[float] = 2.9,
        level_loss_weight: float = 1.0,
        n_context: int = 0,
        chemicals: Sequence[str] = (),
        panel_rate: float | Sequence[float] = 0.5,
    ):
        super().__init__()
        self.n_sources = n_sources
        self.n_source_features = n_source_features
        self.n_context = n_context
        self.level_loss_weight = level_loss_weight

        self.source_embedding = nn.Embedding(n_sources, source_embedding_dim)
        self.matrix_embedding = nn.Embedding(n_matrices, matrix_embedding_dim)
        self.register_buffer("source_ids", torch.arange(n_sources), persistent=False)

        encoder: list[nn.Module] = []
        in_channels = n_source_features + source_embedding_dim
        for out_channels in encoder_channels:
            encoder += [
                nn.Conv1d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
            ]
            in_channels = out_channels
        self.source_encoder = nn.Sequential(*encoder)

        trunk: list[nn.Module] = []
        in_units = in_channels * n_sources + in_channels + matrix_embedding_dim + n_context
        for units in hidden_units:
            trunk += [
                nn.Linear(in_units, units),
                nn.BatchNorm1d(units),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_units = units
        self.trunk = nn.Sequential(*trunk)
        self._build_hurdle_heads(in_units, nonzero_rate, nonzero_level, chemicals, panel_rate)

    def outputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        n_grid = self.n_sources * self.n_source_features
        grid = x[:, :n_grid].reshape(-1, self.n_sources, self.n_source_features)
        matrix = x[:, n_grid].long()
        context = x[:, n_grid + 1:n_grid + 1 + self.n_context]

        source = self.source_embedding(self.source_ids).unsqueeze(0).expand(grid.shape[0], -1, -1)
        # (batch, channels, sources): features + source identity per source position
        encoded = self.source_encoder(torch.cat([grid, source], dim=-1).transpose(1, 2))

        hidden = self.trunk(torch.cat([
            encoded.flatten(1),
            encoded.amax(dim=-1),
            self.matrix_embedding(matrix),
            context,
        ], dim=1))
        return self._hurdle_outputs(hidden)
