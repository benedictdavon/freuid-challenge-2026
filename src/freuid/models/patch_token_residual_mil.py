from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PatchTokenResidualMILConfig:
    token_dim: int = 1280
    projection_dim: int = 128
    attention_hidden_dim: int = 128
    grid_size: int = 8
    category_count: int = 7
    other_category_index: int = 6
    use_category_embeddings: bool = True
    dropout: float = 0.1
    beta: float = 0.5

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> "PatchTokenResidualMILConfig":
        source = dict(values or {})
        known = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: source[key] for key in known if key in source})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PatchTokenResidualMILOutput:
    base_logit: torch.Tensor
    raw_residual: torch.Tensor
    bounded_residual: torch.Tensor
    final_logit: torch.Tensor
    final_probability: torch.Tensor
    attention_weights: torch.Tensor
    attention_entropy: torch.Tensor
    attention_max: torch.Tensor


def freeze_module(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def normalize_categories(categories: torch.Tensor | None, token_mask: torch.Tensor, other_index: int) -> torch.Tensor:
    if categories is None:
        return torch.full(token_mask.shape, int(other_index), dtype=torch.long, device=token_mask.device)
    normalized = categories.to(device=token_mask.device, dtype=torch.long)
    if normalized.shape != token_mask.shape:
        raise ValueError(f"token_categories shape {tuple(normalized.shape)} must match mask {tuple(token_mask.shape)}")
    normalized = torch.where(normalized >= 0, normalized, torch.full_like(normalized, int(other_index)))
    return normalized


class GatedAttentionPool(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.tanh_path = nn.Linear(input_dim, hidden_dim)
        self.sigmoid_path = nn.Linear(input_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)
        self.empty_token = nn.Parameter(torch.zeros(input_dim))

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.ndim != 3:
            raise ValueError(f"tokens must be [B,T,D], got {tuple(tokens.shape)}")
        mask = token_mask.to(device=tokens.device, dtype=torch.bool)
        if mask.shape != tokens.shape[:2]:
            raise ValueError(f"token_mask shape {tuple(mask.shape)} must match {tuple(tokens.shape[:2])}")

        empty_rows = ~mask.any(dim=1)
        if empty_rows.any():
            tokens = tokens.clone()
            mask = mask.clone()
            tokens[empty_rows, 0] = self.empty_token
            mask[empty_rows, 0] = True

        gates = torch.tanh(self.tanh_path(tokens)) * torch.sigmoid(self.sigmoid_path(tokens))
        logits = self.score(gates).squeeze(-1)
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        attention = torch.softmax(logits, dim=1)
        attention = attention * mask.to(dtype=attention.dtype)
        attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        pooled = torch.sum(attention.unsqueeze(-1) * tokens, dim=1)
        return pooled, attention


class PatchTokenResidualMIL(nn.Module):
    """Small gated-attention head that can only make a bounded logit correction."""

    def __init__(self, config: PatchTokenResidualMILConfig | None = None) -> None:
        super().__init__()
        self.config = config or PatchTokenResidualMILConfig()
        cfg = self.config
        self.token_projection = nn.Linear(cfg.token_dim, cfg.projection_dim)
        self.row_embedding = nn.Embedding(cfg.grid_size, cfg.projection_dim)
        self.column_embedding = nn.Embedding(cfg.grid_size, cfg.projection_dim)
        self.category_embedding = nn.Embedding(cfg.category_count, cfg.projection_dim) if cfg.use_category_embeddings else None
        self.attention = GatedAttentionPool(cfg.projection_dim, cfg.attention_hidden_dim)
        self.global_context = nn.Sequential(nn.Linear(1, cfg.projection_dim), nn.GELU())
        self.residual_hidden = nn.Sequential(
            nn.Linear(cfg.projection_dim * 2, cfg.projection_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.residual_output = nn.Linear(cfg.projection_dim, 1)
        nn.init.zeros_(self.residual_output.weight)
        nn.init.zeros_(self.residual_output.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        base_logit: torch.Tensor,
        token_positions: torch.Tensor,
        token_categories: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> PatchTokenResidualMILOutput:
        if tokens.ndim != 3 or tokens.shape[-1] != self.config.token_dim:
            raise ValueError(f"tokens must be [B,T,{self.config.token_dim}], got {tuple(tokens.shape)}")
        batch, count, _ = tokens.shape
        mask = torch.ones((batch, count), dtype=torch.bool, device=tokens.device) if token_mask is None else token_mask.bool()
        if mask.shape != (batch, count):
            raise ValueError(f"token_mask must be {(batch, count)}, got {tuple(mask.shape)}")
        positions = token_positions.to(device=tokens.device, dtype=torch.long)
        if positions.ndim == 2:
            positions = positions.unsqueeze(0).expand(batch, -1, -1)
        if positions.shape != (batch, count, 2):
            raise ValueError(f"token_positions must be [T,2] or [B,T,2], got {tuple(positions.shape)}")
        if (positions < 0).any() or (positions >= self.config.grid_size).any():
            raise ValueError("token_positions contain coordinates outside the configured grid")

        projected = self.token_projection(tokens.float())
        projected = projected + self.row_embedding(positions[..., 0]) + self.column_embedding(positions[..., 1])
        categories = normalize_categories(token_categories, mask, self.config.other_category_index)
        if self.category_embedding is not None:
            if (categories >= self.config.category_count).any():
                raise ValueError("token_categories contain an out-of-range category index")
            projected = projected + self.category_embedding(categories)

        pooled, attention = self.attention(projected, mask)
        base = base_logit.to(device=tokens.device, dtype=torch.float32).reshape(batch)
        context = self.global_context(base.unsqueeze(-1))
        hidden = self.residual_hidden(torch.cat([pooled, context], dim=-1))
        raw = self.residual_output(hidden).squeeze(-1)
        bounded = float(self.config.beta) * torch.tanh(raw)
        final_logit = base + bounded
        entropy = -(attention.clamp_min(1e-12) * attention.clamp_min(1e-12).log()).sum(dim=1)
        return PatchTokenResidualMILOutput(
            base_logit=base,
            raw_residual=raw,
            bounded_residual=bounded,
            final_logit=final_logit,
            final_probability=torch.sigmoid(final_logit),
            attention_weights=attention,
            attention_entropy=entropy,
            attention_max=attention.max(dim=1).values,
        )


def residual_mil_loss(
    output: PatchTokenResidualMILOutput,
    labels: torch.Tensor,
    *,
    lambda_distill: float = 0.10,
    lambda_sparse: float = 0.01,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    target = labels.to(device=output.final_logit.device, dtype=torch.float32).reshape_as(output.final_logit)
    bce = F.binary_cross_entropy_with_logits(output.final_logit, target)
    distill = F.mse_loss(output.final_logit, output.base_logit.detach())
    sparse = output.bounded_residual.abs().mean()
    total = bce + float(lambda_distill) * distill + float(lambda_sparse) * sparse
    return total, {"bce": bce, "distill": distill, "sparse": sparse}


def save_residual_head_checkpoint(
    path: Path,
    model: PatchTokenResidualMIL,
    *,
    fold: int,
    epoch: int,
    metrics: dict[str, Any],
    optimizer_state_dict: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "experiment_id": "E026_patch_token_residual_mil_head",
            "fold": int(fold),
            "epoch": int(epoch),
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer_state_dict,
            "metrics": dict(metrics),
            "extra": dict(extra or {}),
        },
        path,
    )


def load_residual_head_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[PatchTokenResidualMIL, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Invalid E026 residual-head checkpoint: {path}")
    model = PatchTokenResidualMIL(PatchTokenResidualMILConfig.from_dict(payload.get("model_config")))
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    return model, payload
