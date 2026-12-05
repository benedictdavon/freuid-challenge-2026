from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from freuid.models.hard_tail_residual_head import HardTailResidualOutput


@dataclass
class HardTailLossOutput:
    total: torch.Tensor
    bce: torch.Tensor
    rank: torch.Tensor
    anchor: torch.Tensor
    sparse: torch.Tensor
    pair_count: int


def construct_bounded_pairs(
    genuine_logits: torch.Tensor,
    fraud_logits: torch.Tensor,
    *,
    max_pairs: int = 4096,
    repeats: int = 8,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build independently permuted one-to-one pairs without an all-pairs tensor."""
    genuine = genuine_logits.reshape(-1)
    fraud = fraud_logits.reshape(-1)
    if max_pairs <= 0 or repeats <= 0 or genuine.numel() == 0 or fraud.numel() == 0:
        return genuine[:0], fraud[:0]
    pair_genuine: list[torch.Tensor] = []
    pair_fraud: list[torch.Tensor] = []
    remaining = int(max_pairs)
    for _ in range(int(repeats)):
        if remaining <= 0:
            break
        count = min(int(genuine.numel()), int(fraud.numel()), remaining)
        g_order = torch.randperm(genuine.numel(), generator=generator)[:count].to(genuine.device)
        f_order = torch.randperm(fraud.numel(), generator=generator)[:count].to(fraud.device)
        pair_genuine.append(genuine[g_order])
        pair_fraud.append(fraud[f_order])
        remaining -= count
    return torch.cat(pair_genuine), torch.cat(pair_fraud)


def pairwise_ranking_loss(genuine_logits: torch.Tensor, fraud_logits: torch.Tensor, margin: float = 0.10) -> torch.Tensor:
    genuine = genuine_logits.reshape(-1)
    fraud = fraud_logits.reshape(-1)
    if genuine.numel() == 0 or fraud.numel() == 0:
        return (genuine.sum() + fraud.sum()) * 0.0
    if genuine.numel() != fraud.numel():
        raise ValueError("Pairwise ranking inputs must contain the same number of paired logits")
    return F.softplus(float(margin) + genuine.float() - fraud.float()).mean()


def hard_tail_objective(
    output: HardTailResidualOutput,
    labels: torch.Tensor,
    paired_genuine_logits: torch.Tensor,
    paired_fraud_logits: torch.Tensor,
    *,
    margin: float = 0.10,
    lambda_rank: float = 0.25,
    lambda_anchor: float = 0.10,
    lambda_sparse: float = 0.01,
) -> HardTailLossOutput:
    target = labels.to(device=output.final_logit.device, dtype=torch.float32).reshape_as(output.final_logit)
    bce = F.binary_cross_entropy_with_logits(output.final_logit, target)
    rank = pairwise_ranking_loss(paired_genuine_logits, paired_fraud_logits, margin)
    anchor = ((output.final_logit - output.base_logit.detach()) ** 2).mean()
    sparse = output.bounded_residual.abs().mean()
    total = bce + float(lambda_rank) * rank + float(lambda_anchor) * anchor + float(lambda_sparse) * sparse
    return HardTailLossOutput(total, bce, rank, anchor, sparse, int(paired_genuine_logits.numel()))
