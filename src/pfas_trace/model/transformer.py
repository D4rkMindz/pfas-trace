"""Transformer hurdle regressors for `log1p(pfas_sum)` (iterations 3 to 5).

All models share `HurdleTransformer`: a sequence of tokens goes through pre-norm self-attention
blocks, and the pooled output (CLS + masked mean of content tokens, fused with matrix and context
skip connections) feeds the two hurdle heads of `HurdleRegressor` (P(pfas_sum > 0) and the level
given > 0), the same heads and loss as `OptimizedCNN`.

Every sequence starts with three special tokens, followed by the content tokens:

    [CLS] [matrix] [context] content_1 ... content_T

- CLS: a learned vector; after the last block it summarises the sequence
- matrix: an embedding of the sample matrix (PFAS levels differ by orders of magnitude between matrices)
- context: a linear projection of the standardised context columns (`year`); left out with n_context=0

The content tokens differ:

- `SourceTransformer`: the 20 source groups of the feature table. Self-attention lets every source
  group weigh the others, which `OptimizedCNN` only does after flattening.
- `OptimizedSourceTransformer`: the same source tokens as `SourceTransformer` (iteration 5), with a piecewise
  linear year encoding, token dropout and a prediction MSE term in the loss.
- `FacilityTransformer`: the 32 nearest individual facilities (`pfas_facility_tokens`), an unordered
  set of variable size. Empty slots are masked, so they never receive or give attention.

`outputs()` also returns `cls_attention`: the attention of the CLS token to every content token in the
last block, averaged over the heads. Its rows sum to 1 minus the attention to the special tokens. It shows
which tokens the model reads for a measurement; it is not a causal attribution, so the notebooks compare
it with permutation importance.

`nn.TransformerEncoderLayer` does not return attention weights, so `AttentionBlock` builds the
same pre-norm layer from `nn.MultiheadAttention`.
"""
from collections.abc import Sequence

import torch
import torch.nn as nn

from pfas_trace.model.cnn import HurdleRegressor
from pfas_trace.model.preprocessing import TOKEN_CATEGORY_FIELDS, TOKEN_WIDTH


class AttentionBlock(nn.Module):
    """Pre-norm transformer encoder layer that also returns the head-averaged attention weights."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (batch, tokens, d_model); key_padding_mask: (batch, tokens), True = ignore that token."""
        h = self.attention_norm(x)
        attended, weights = self.attention(
            h, h, h, key_padding_mask=key_padding_mask, need_weights=True, average_attn_weights=True
        )
        x = x + self.dropout(attended)
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x, weights


class HurdleTransformer(HurdleRegressor):
    """Shared encoder and heads; subclasses turn their part of `x` into content tokens.

    Input `x` has `n_content_inputs + 1 + n_context` columns: the content part (defined by the
    subclass), the sample matrix as integer index (stored as float, see `MatrixEncoder`), then
    the `n_context` standardised context columns.
    """

    n_content_inputs: int

    def __init__(
        self,
        n_matrices: int,
        n_context: int = 1,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        ffn_dim: int = 256,
        dropout: float = 0.15,
        hidden_units: tuple[int, ...] = (128,),
        nonzero_rate: float | Sequence[float] = 0.28,
        nonzero_level: float | Sequence[float] = 2.9,
        level_loss_weight: float = 1.0,
        chemicals: Sequence[str] = (),
        panel_rate: float | Sequence[float] = 0.5,
    ):
        super().__init__()
        self.n_context = n_context
        self.d_model = d_model
        self.level_loss_weight = level_loss_weight

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.matrix_embedding = nn.Embedding(n_matrices, d_model)
        self.context_projection = nn.Linear(n_context, d_model) if n_context else None
        self.n_special = 2 + (1 if n_context else 0)

        self.blocks = nn.ModuleList(
            AttentionBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Late fusion: [CLS_out, masked_mean_out, matrix_emb, raw_context]
        in_units = d_model * 3 + n_context
        trunk: list[nn.Module] = []
        for units in hidden_units:
            trunk += [nn.Linear(in_units, units), nn.GELU(), nn.Dropout(dropout)]
            in_units = units
        self.trunk = nn.Sequential(*trunk)
        self._build_hurdle_heads(in_units, nonzero_rate, nonzero_level, chemicals, panel_rate)

    def content_tokens(self, content: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(tokens (batch, T, d_model), padding mask (batch, T) with True = empty slot, or None)."""
        raise NotImplementedError

    def context_token(self, context: torch.Tensor) -> torch.Tensor:
        """(batch, d_model) token of the standardised context columns; subclasses may encode them differently."""
        return self.context_projection(context)

    def outputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        content = x[:, :self.n_content_inputs]
        matrix = x[:, self.n_content_inputs].long()
        context = x[:, self.n_content_inputs + 1:self.n_content_inputs + 1 + self.n_context]
        batch = x.shape[0]

        tokens, padding = self.content_tokens(content)
        matrix_emb = self.matrix_embedding(matrix)
        special = [self.cls_token.expand(batch, -1, -1), matrix_emb.unsqueeze(1)]
        if self.context_projection is not None:
            special.append(self.context_token(context).unsqueeze(1))
        sequence = torch.cat([*special, tokens], dim=1)

        mask = None
        if padding is not None:
            never_masked = torch.zeros(batch, self.n_special, dtype=torch.bool, device=x.device)
            mask = torch.cat([never_masked, padding], dim=1)

        weights = None
        for block in self.blocks:
            sequence, weights = block(sequence, mask)

        normed = self.final_norm(sequence)
        cls_out = normed[:, 0]
        content_out = normed[:, self.n_special:]

        if padding is not None:
            valid = (~padding).unsqueeze(-1).to(content_out.dtype)
            mean_out = (content_out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            mean_out = content_out.mean(dim=1)

        fused_parts = [cls_out, mean_out, matrix_emb]
        if self.n_context > 0:
            fused_parts.append(context)
        fused = torch.cat(fused_parts, dim=-1)

        hidden = self.trunk(fused)
        outputs = self._hurdle_outputs(hidden)
        if weights is not None:
            outputs["cls_attention"] = weights[:, 0, self.n_special:]
        return outputs


class SourceTransformer(HurdleTransformer):
    """Iteration 3: self-attention over the 20 source-group tokens of the feature table.

    Content part of `x`: the source grid, source-major, `n_sources * n_source_features` columns
    (as in `OptimizedCNN`). Token i = MLP(the 4 values of source i) + embedding of source i.
    """

    def __init__(self, n_sources: int, n_matrices: int, n_source_features: int = 4, **kwargs):
        self.n_sources = n_sources
        self.n_source_features = n_source_features
        self.n_content_inputs = n_sources * n_source_features
        super().__init__(n_matrices, **kwargs)

        self.value_projection = nn.Sequential(
            nn.Linear(n_source_features, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.source_embedding = nn.Embedding(n_sources, self.d_model)
        self.token_norm = nn.LayerNorm(self.d_model)
        self.register_buffer("source_ids", torch.arange(n_sources), persistent=False)

    def content_tokens(self, content: torch.Tensor) -> tuple[torch.Tensor, None]:
        grid = content.reshape(-1, self.n_sources, self.n_source_features)
        tokens = self.value_projection(grid) + self.source_embedding(self.source_ids)
        return self.token_norm(tokens), None


class OptimizedSourceTransformer(SourceTransformer):
    """Iteration 5 (benchmark v4): the source transformer with the three changes the v4 search kept.

    1. Year as a piecewise linear encoding at the training years instead of a linear projection, so every
       year step can shift the prediction on its own.
    2. Token dropout: in training each source token is hidden from attention and from the mean with
       probability `token_dropout`, so the model cannot lean on single source groups.
    3. Loss = the hurdle terms + `prediction_loss_weight` x MSE of the prediction itself.

    Args:
        year_edges: the distinct standardised years of the fit split (what the `context` preprocessor
            outputs), one bin per year step. The first context column is the year; the other
            `n_context - 1` columns (month, n_substances, dataset_name, ...) pass through unchanged.
    """

    def __init__(
        self,
        n_sources: int,
        n_matrices: int,
        year_edges: Sequence[float],
        token_dropout: float = 0.1,
        prediction_loss_weight: float = 1.0,
        **kwargs,
    ):
        edges = torch.tensor(sorted(set(float(e) for e in year_edges)), dtype=torch.float32)
        n_context = kwargs.get("n_context", 1)
        if n_context < 1 or len(edges) < 3:
            raise ValueError("needs n_context >= 1 and at least 3 distinct year_edges")
        super().__init__(n_sources, n_matrices, **kwargs)

        self.register_buffer("year_low", edges[:-1])
        self.register_buffer("year_width", edges[1:] - edges[:-1])
        # replaces the base Linear(n_context, d_model): the year bins plus the other context columns
        self.context_projection = nn.Linear(len(edges) - 1 + n_context - 1, self.d_model)
        self.token_dropout = token_dropout
        self.prediction_loss_weight = prediction_loss_weight

    def context_token(self, context: torch.Tensor) -> torch.Tensor:
        t = (context[:, :1] - self.year_low) / self.year_width
        # Bins below the year are 1, the year's bin holds its fraction, bins above are 0; the first and last
        # bins stay open so years before or after the training years extrapolate (piecewise linear
        # encoding, Gorishniy et al. 2022).
        t = torch.cat([t[:, :1].clamp(max=1.0), t[:, 1:-1].clamp(0.0, 1.0), t[:, -1:].clamp(min=0.0)], dim=1)
        return self.context_projection(torch.cat([t, context[:, 1:]], dim=1))

    def content_tokens(self, content: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        tokens, _ = super().content_tokens(content)
        if not self.training or self.token_dropout == 0:
            return tokens, None
        hidden = torch.rand(tokens.shape[:2], device=tokens.device) < self.token_dropout
        hidden &= ~hidden.all(dim=1, keepdim=True)  # a row needs at least one token to attend to
        return tokens, hidden


class FacilityTransformer(HurdleTransformer):
    """Iteration 4: self-attention over the nearest individual facilities.

    Content part of `x`: `k` slots of TOKEN_WIDTH values (`FacilityTokenEncoder`), slot i = rank i+1:
    the indices of source_group, category and type, then the standardised log1p(distance), the bearing
    sine and cosine. Token i = the sum of the embeddings of the three categories and of the rank, plus
    MLP(distance, sine, cosine). A slot whose source_group is the pad index is masked.

    Args:
        n_indices: embedding size per category field (`FacilityTokenEncoder.n_indices`).
        pad_indices: pad index per category field (`FacilityTokenEncoder.pad_indices`).
    """

    def __init__(
        self,
        n_matrices: int,
        n_indices: dict[str, int],
        pad_indices: dict[str, int],
        k: int = 32,
        **kwargs,
    ):
        self.k = k
        self.n_content_inputs = k * TOKEN_WIDTH
        super().__init__(n_matrices, **kwargs)

        # A list in TOKEN_CATEGORY_FIELDS order: a ModuleDict cannot hold the key "type" (Module.type).
        self.category_embeddings = nn.ModuleList(
            nn.Embedding(n_indices[field], self.d_model, padding_idx=pad_indices[field])
            for field in TOKEN_CATEGORY_FIELDS
        )
        self.group_pad_index = pad_indices["source_group"]
        self.rank_embedding = nn.Embedding(k, self.d_model)
        self.value_projection = nn.Sequential(
            nn.Linear(TOKEN_WIDTH - len(TOKEN_CATEGORY_FIELDS), self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.token_norm = nn.LayerNorm(self.d_model)
        self.register_buffer("ranks", torch.arange(k), persistent=False)

    def content_tokens(self, content: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        slots = content.reshape(-1, self.k, TOKEN_WIDTH)
        n_categories = len(TOKEN_CATEGORY_FIELDS)
        indices = slots[..., :n_categories].long()

        tokens = self.value_projection(slots[..., n_categories:]) + self.rank_embedding(self.ranks)
        for position, embedding in enumerate(self.category_embeddings):
            tokens = tokens + embedding(indices[..., position])

        padding = indices[..., 0] == self.group_pad_index
        tokens = self.token_norm(tokens)
        tokens = tokens.masked_fill(padding.unsqueeze(-1), 0.0)
        return tokens, padding