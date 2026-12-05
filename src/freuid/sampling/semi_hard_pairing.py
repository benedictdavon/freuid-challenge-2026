from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class SemiHardPairs:
    genuine_logits: torch.Tensor
    fraud_logits: torch.Tensor
    genuine_indices: torch.Tensor
    fraud_indices: torch.Tensor
    diagnostics: dict[str, float | int]


def pair_diagnostics(genuine_base: np.ndarray, fraud_base: np.ndarray, *, margin: float = 0.10, near_margin: float = 0.50) -> dict[str, float | int]:
    genuine = np.asarray(genuine_base, dtype=float).reshape(-1)
    fraud = np.asarray(fraud_base, dtype=float).reshape(-1)
    if len(genuine) != len(fraud):
        raise ValueError("Paired base logits must have equal length")
    gaps = fraud - genuine
    if len(gaps) == 0:
        return {key: 0 for key in ("pair_count", "margin_violation_count", "near_margin_count")} | {
            key: float("nan") for key in ("margin_violation_rate", "near_margin_rate", "gap_min", "gap_p01", "gap_p05", "gap_p50", "gap_p95", "gap_max", "gap_mean", "rank_loss")
        }
    violations = gaps < float(margin)
    near = gaps <= float(margin) + float(near_margin)
    return {
        "pair_count": int(len(gaps)),
        "margin_violation_count": int(violations.sum()),
        "margin_violation_rate": float(violations.mean()),
        "near_margin_count": int(near.sum()),
        "near_margin_rate": float(near.mean()),
        "gap_min": float(gaps.min()),
        "gap_p01": float(np.quantile(gaps, .01)),
        "gap_p05": float(np.quantile(gaps, .05)),
        "gap_p50": float(np.quantile(gaps, .50)),
        "gap_p95": float(np.quantile(gaps, .95)),
        "gap_max": float(gaps.max()),
        "gap_mean": float(gaps.mean()),
        "rank_loss": float(np.logaddexp(0.0, float(margin) - gaps).mean()),
    }


def construct_semi_hard_pairs(
    final_logits: torch.Tensor,
    base_logits: torch.Tensor,
    hard_genuine_mask: torch.Tensor,
    hard_fraud_mask: torch.Tensor,
    *,
    max_pairs: int = 4096,
    shifts: int = 8,
    margin: float = 0.10,
    near_margin: float = 0.50,
) -> SemiHardPairs:
    """Rank-pair the hardest rows without creating any Cartesian matrix."""
    final = final_logits.reshape(-1)
    base = base_logits.detach().reshape(-1)
    g = torch.nonzero(hard_genuine_mask.reshape(-1).bool(), as_tuple=False).flatten()
    f = torch.nonzero(hard_fraud_mask.reshape(-1).bool(), as_tuple=False).flatten()
    empty = final[:0]
    if max_pairs <= 0 or shifts <= 0 or g.numel() == 0 or f.numel() == 0:
        return SemiHardPairs(empty, empty, g[:0], f[:0], pair_diagnostics(np.array([]), np.array([]), margin=margin, near_margin=near_margin))
    g = g[torch.argsort(base[g], descending=True, stable=True)]
    f = f[torch.argsort(base[f], descending=False, stable=True)]
    width = max(int(g.numel()), int(f.numel()))
    pair_g: list[torch.Tensor] = []
    pair_f: list[torch.Tensor] = []
    remaining = int(max_pairs)
    for shift in range(int(shifts)):
        count = min(width, remaining)
        if count <= 0:
            break
        positions = torch.arange(count, device=final.device)
        pair_g.append(g[positions % g.numel()])
        pair_f.append(f[(positions + shift) % f.numel()])
        remaining -= count
    g_idx, f_idx = torch.cat(pair_g), torch.cat(pair_f)
    diagnostics = pair_diagnostics(
        base[g_idx].float().cpu().numpy(), base[f_idx].float().cpu().numpy(), margin=margin, near_margin=near_margin
    )
    return SemiHardPairs(final[g_idx], final[f_idx], g_idx, f_idx, diagnostics)
