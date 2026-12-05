from __future__ import annotations

import pandas as pd
import torch

from freuid.pipeline import BCEFocalMixLoss, build_loss


def test_legacy_training_loss_matches_bce_with_logits() -> None:
    config = {"training": {"loss": "BCEWithLogitsLoss"}}
    criterion, info = build_loss(config)
    logits = torch.tensor([-2.0, 0.0, 2.0])
    labels = torch.tensor([0.0, 1.0, 1.0])

    expected = torch.nn.BCEWithLogitsLoss()(logits, labels)

    assert info["name"] == "bce"
    assert torch.allclose(criterion(logits, labels), expected)


def test_structured_bce_is_default_compatible() -> None:
    criterion, info = build_loss({"loss": {"name": "bce"}})
    logits = torch.tensor([-1.0, 1.0])
    labels = torch.tensor([0.0, 1.0])

    assert info["implementation"] == "BCEWithLogitsLoss"
    assert torch.allclose(criterion(logits, labels), torch.nn.BCEWithLogitsLoss()(logits, labels))


def test_bce_pos_weight_auto_uses_training_fold_labels_only() -> None:
    train_df = pd.DataFrame({"label": [0, 0, 0, 1]})
    config = {"data": {"label_col": "label"}, "loss": {"name": "bce_pos_weight", "pos_weight": "auto"}}

    criterion, info = build_loss(config, train_df)

    assert info["pos_weight"] == 3.0
    assert info["positives"] == 1
    assert info["negatives"] == 3
    logits = torch.tensor([0.0, 0.0])
    labels = torch.tensor([0.0, 1.0])
    expected = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]))(logits, labels)
    assert torch.allclose(criterion(logits, labels), expected)


def test_bce_focal_mix_is_finite_and_backpropagates_from_logits() -> None:
    criterion = BCEFocalMixLoss(focal_alpha=0.25, focal_gamma=1.5, focal_weight=0.25, bce_weight=0.75)
    logits = torch.tensor([-50.0, -2.0, 0.0, 2.0, 50.0], requires_grad=True)
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0])

    loss = criterion(logits, labels)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
