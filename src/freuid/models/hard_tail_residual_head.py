from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


EXPERIMENT_ID = "E027A_e005d_hard_tail_pairwise_residual_head"


@dataclass(frozen=True)
class HardTailResidualConfig:
    input_dim: int = 1280
    beta: float = 0.5

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> "HardTailResidualConfig":
        source = dict(values or {})
        return cls(**{key: source[key] for key in ("input_dim", "beta") if key in source})


@dataclass
class HardTailResidualOutput:
    base_logit: torch.Tensor
    raw_residual: torch.Tensor
    bounded_residual: torch.Tensor
    final_logit: torch.Tensor
    final_probability: torch.Tensor


def freeze_module(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


class HardTailResidualHead(nn.Module):
    """A single bounded affine correction anchored to a frozen base logit."""

    def __init__(self, config: HardTailResidualConfig | None = None) -> None:
        super().__init__()
        self.config = config or HardTailResidualConfig()
        self.residual = nn.Linear(self.config.input_dim, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, features: torch.Tensor, base_logit: torch.Tensor) -> HardTailResidualOutput:
        if features.ndim != 2 or features.shape[1] != self.config.input_dim:
            raise ValueError(f"features must be [B,{self.config.input_dim}], got {tuple(features.shape)}")
        base = base_logit.to(device=features.device, dtype=torch.float32).reshape(-1)
        if len(base) != len(features):
            raise ValueError("features and base_logit batch sizes differ")
        raw = self.residual(features.float()).reshape(-1)
        bounded = float(self.config.beta) * torch.tanh(raw)
        final = base + bounded
        return HardTailResidualOutput(base, raw, bounded, final, torch.sigmoid(final))


def save_head_checkpoint(
    path: Path,
    model: HardTailResidualHead,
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
            "experiment_id": EXPERIMENT_ID,
            "fold": int(fold),
            "epoch": int(epoch),
            "model_config": asdict(model.config),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer_state_dict,
            "metrics": dict(metrics),
            "extra": dict(extra or {}),
        },
        path,
    )


def load_head_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[HardTailResidualHead, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("experiment_id") != EXPERIMENT_ID or "model_state_dict" not in payload:
        raise ValueError(f"Invalid E027A checkpoint: {path}")
    model = HardTailResidualHead(HardTailResidualConfig.from_dict(payload.get("model_config")))
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    return model, payload
