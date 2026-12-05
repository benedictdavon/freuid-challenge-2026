from __future__ import annotations

import torch
from torch import nn

from freuid.external.sunlight_pooling import logmeanexp_pool_logits, pool_map_logits, spike_penalty, top_fraction_mean_pool_logits
from freuid.external.sunlight_training import disable_cuenet_map_sigmoid, frozen_pseudo_mask_loss, set_trainable_scope


def test_top_fraction_mean_pool_logits_uses_highest_one_percent() -> None:
    logits = torch.arange(100, dtype=torch.float32).reshape(1, 1, 10, 10)
    pooled = top_fraction_mean_pool_logits(logits, fraction=0.01)
    assert pooled.shape == (1,)
    assert pooled.item() == 99.0


def test_top_fraction_mean_pool_logits_ceil_fraction() -> None:
    logits = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 4)
    pooled = top_fraction_mean_pool_logits(logits, fraction=0.25)
    assert pooled.item() == torch.tensor([6.0, 7.0]).mean().item()


def test_top_fraction_mean_pool_logits_ignores_padding_mask() -> None:
    logits = torch.tensor([[[[1.0, 2.0, 1000.0, 1000.0]]]])
    mask = torch.tensor([[[[True, True, False, False]]]])
    pooled = top_fraction_mean_pool_logits(logits, fraction=0.50, valid_mask=mask)
    assert pooled.item() == 2.0


def test_named_pooling_variants_are_ordered_by_smoothness() -> None:
    logits = torch.tensor([[[[0.0, 1.0, 2.0, 3.0, 4.0]]]])

    top1 = pool_map_logits(logits, method="top1_mean")
    top5 = pool_map_logits(logits, method="top5_mean")
    top10 = pool_map_logits(logits, method="top10_mean")
    mean = pool_map_logits(logits, method="mean")

    assert top1.item() == 4.0
    assert top5.item() == 4.0
    assert top10.item() == 4.0
    assert mean.item() == 2.0


def test_logmeanexp_pooling_and_spike_penalty_are_finite() -> None:
    logits = torch.zeros((1, 1, 10, 10), dtype=torch.float32)
    logits[..., 0, 0] = 8.0
    pooled = logmeanexp_pool_logits(logits, tau=1.0)
    penalty = spike_penalty(logits)
    assert torch.isfinite(pooled).all()
    assert penalty.item() > 0.0


def test_frozen_pseudo_mask_loss_uses_fraud_hot_region_and_genuine_full_map() -> None:
    current = torch.zeros((2, 1, 4, 4), dtype=torch.float32)
    frozen = torch.zeros_like(current)
    frozen[0, :, 0, 0] = 8.0
    labels = torch.tensor([1.0, 0.0])
    mask = torch.ones((2, 1, 4, 4), dtype=torch.bool)

    loss = frozen_pseudo_mask_loss(current, frozen, mask, labels, top_fraction=0.10, min_prob=0.90)

    assert torch.isfinite(loss)
    assert loss.item() > 0.0


class _Outc(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1)
        self.activation = nn.Sigmoid()


class _TinyCueNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.stages = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2)])
        self.backbone.downsample_layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2)])
        self.backbone.norm = nn.LayerNorm(2)
        self.PPN = nn.Conv2d(1, 1, 1)
        self.FPN = nn.Conv2d(1, 1, 1)
        self.head = nn.Conv2d(1, 1, 1)
        self.outc = _Outc()
        self.cls_head = nn.Linear(2, 1)


def test_decoder_scope_freezes_backbone_and_trains_map_head() -> None:
    model = _TinyCueNet()
    stats = set_trainable_scope(model, "decoder_head")

    assert stats["trainable_params"] > 0
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    assert all(parameter.requires_grad for parameter in model.PPN.parameters())
    assert all(parameter.requires_grad for parameter in model.FPN.parameters())
    assert all(parameter.requires_grad for parameter in model.head.parameters())
    assert all(parameter.requires_grad for parameter in model.outc.parameters())
    assert all(not parameter.requires_grad for parameter in model.cls_head.parameters())


def test_last_stage_decoder_scope_trains_last_backbone_stage_only() -> None:
    model = _TinyCueNet()
    set_trainable_scope(model, "last_stage_decoder")

    assert all(not parameter.requires_grad for parameter in model.backbone.stages[0].parameters())
    assert all(parameter.requires_grad for parameter in model.backbone.stages[3].parameters())
    assert all(parameter.requires_grad for parameter in model.backbone.downsample_layers[3].parameters())
    assert all(parameter.requires_grad for parameter in model.PPN.parameters())


def test_disable_cuenet_map_sigmoid_switches_to_raw_logits() -> None:
    model = _TinyCueNet()
    assert model.outc.activation is not None
    disable_cuenet_map_sigmoid(model)
    assert model.outc.activation is None
