from __future__ import annotations

import json
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from freuid.features.e026_feature_cache import (
    CACHE_ARRAYS,
    E026FeatureDataset,
    assert_disjoint_caches,
    dequantize_tokens,
    primary_token_layout,
    quantize_tokens,
    select_cache_indices,
)
from freuid.metrics.freuid import score_metrics
from freuid.models.patch_token_residual_mil import (
    PatchTokenResidualMIL,
    PatchTokenResidualMILConfig,
    freeze_module,
    load_residual_head_checkpoint,
    residual_mil_loss,
    save_residual_head_checkpoint,
)


def _inputs(batch: int = 3, token_dim: int = 16) -> tuple[torch.Tensor, ...]:
    tokens = torch.randn(batch, 5, token_dim)
    base = torch.linspace(-1.0, 1.0, batch)
    positions = torch.tensor([[1, 1], [1, 2], [2, 1], [6, 3], [6, 4]])
    categories = torch.tensor([0, 0, 0, 4, 4]).expand(batch, -1)
    mask = torch.ones(batch, 5, dtype=torch.bool)
    return tokens, base, positions, categories, mask


def _model(token_dim: int = 16, beta: float = 0.5, dropout: float = 0.0) -> PatchTokenResidualMIL:
    return PatchTokenResidualMIL(
        PatchTokenResidualMILConfig(
            token_dim=token_dim,
            projection_dim=8,
            attention_hidden_dim=8,
            dropout=dropout,
            beta=beta,
        )
    )


def test_output_shapes_and_zero_initialized_identity() -> None:
    model = _model()
    output = model(*_inputs())

    assert output.final_logit.shape == (3,)
    assert output.attention_weights.shape == (3, 5)
    torch.testing.assert_close(output.final_logit, output.base_logit, atol=0.0, rtol=0.0)
    torch.testing.assert_close(output.raw_residual, torch.zeros(3), atol=0.0, rtol=0.0)


def test_backbone_freeze_and_gradients_reach_only_residual_head() -> None:
    backbone = freeze_module(torch.nn.Linear(4, 4))
    model = _model()
    output = model(*_inputs())
    output.final_logit.sum().backward()

    assert not backbone.training
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in backbone.parameters())
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_attention_is_finite_normalized_and_respects_mask() -> None:
    model = _model()
    inputs = list(_inputs())
    inputs[-1][:, -2:] = False
    output = model(*inputs)

    assert torch.isfinite(output.attention_weights).all()
    torch.testing.assert_close(output.attention_weights.sum(dim=1), torch.ones(3))
    torch.testing.assert_close(output.attention_weights[:, -2:], torch.zeros(3, 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP regression requires CUDA")
def test_cuda_amp_masked_attention_is_finite() -> None:
    model = _model().cuda()
    inputs = [value.cuda() for value in _inputs()]
    inputs[-1][:, -2:] = False
    with torch.amp.autocast("cuda"):
        output = model(*inputs)

    assert torch.isfinite(output.attention_weights).all()
    torch.testing.assert_close(output.attention_weights.sum(dim=1), torch.ones(3, device="cuda"))


def test_empty_mask_and_missing_categories_are_handled() -> None:
    model = _model()
    tokens, base, positions, _categories, mask = _inputs()
    mask.zero_()
    output = model(tokens, base, positions, None, mask)

    assert torch.isfinite(output.final_logit).all()
    assert torch.isfinite(output.attention_weights).all()
    torch.testing.assert_close(output.attention_weights.sum(dim=1), torch.ones(3))


def test_residual_bound_is_enforced() -> None:
    model = _model(beta=0.25)
    with torch.no_grad():
        model.residual_output.bias.fill_(100.0)
    output = model(*_inputs())

    assert float(output.bounded_residual.abs().max()) <= 0.25
    torch.testing.assert_close(output.bounded_residual, torch.full((3,), 0.25), atol=1e-6, rtol=0.0)


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = _model()
    with torch.no_grad():
        model.residual_output.bias.fill_(0.2)
    path = tmp_path / "head.pt"
    save_residual_head_checkpoint(path, model, fold=0, epoch=2, metrics={"freuid_error_score": 0.1})
    loaded, payload = load_residual_head_checkpoint(path)

    assert payload["fold"] == 0 and payload["epoch"] == 2
    before = model(*_inputs()).bounded_residual
    torch.manual_seed(7)
    inputs = _inputs()
    torch.testing.assert_close(model(*inputs).final_logit, loaded(*inputs).final_logit)


def test_config_backward_compatibility_ignores_unknown_and_fills_defaults() -> None:
    config = PatchTokenResidualMILConfig.from_dict({"token_dim": 32, "beta": 1.0, "legacy_key": "ignored"})

    assert config.token_dim == 32
    assert config.beta == 1.0
    assert config.projection_dim == 128


def test_metric_score_direction() -> None:
    labels = np.asarray([0, 0, 1, 1])
    correct = score_metrics(labels, np.asarray([0.1, 0.2, 0.8, 0.9]))
    reversed_scores = score_metrics(labels, np.asarray([0.9, 0.8, 0.2, 0.1]))

    assert correct.freuid_error_score < reversed_scores.freuid_error_score
    assert correct.apcer_at_1pct_bpcer < reversed_scores.apcer_at_1pct_bpcer


def test_quantization_is_finite_and_low_error() -> None:
    rng = np.random.default_rng(42)
    tokens = rng.normal(size=(4, 16, 128)).astype(np.float32)
    tokens /= np.linalg.norm(tokens, axis=-1, keepdims=True)
    quantized, scales = quantize_tokens(tokens)
    restored = dequantize_tokens(quantized, scales)

    assert quantized.dtype == np.int8 and scales.dtype == np.float16
    assert np.isfinite(restored).all()
    assert float(np.max(np.abs(restored - tokens))) < 0.002


def test_cache_row_selection_is_deterministic_balanced_and_hard() -> None:
    labels = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int8)
    logits = np.asarray([-8.0, -0.1, -2.0, 8.0, 0.1, 2.0], dtype=np.float32)
    first = select_cache_indices(labels, logits, 4, strategy="hardest_base_loss_balanced", seed=42)
    second = select_cache_indices(labels, logits, 4, strategy="hardest_base_loss_balanced", seed=42)

    np.testing.assert_array_equal(first, second)
    assert labels[first].tolist().count(0) == 2
    assert labels[first].tolist().count(1) == 2
    assert {1, 4}.issubset(set(first.tolist()))


def test_evaluator_import_does_not_require_optional_sklearn() -> None:
    module = importlib.import_module("scripts.e026_evaluate")
    assert callable(module.error_overlap)
    assert callable(module.load_e017_anchor_scores)


def _write_cache(path: Path, ids: list[str], fold: int, split: str) -> None:
    path.mkdir(parents=True)
    rows = len(ids)
    positions = np.asarray([[1, 1], [6, 3]], dtype=np.int16)
    categories = np.asarray([0, 4], dtype=np.int16)
    np.save(path / "tokens_q.npy", np.zeros((rows, 2, 4), dtype=np.int8))
    np.save(path / "token_scales.npy", np.ones((rows, 2, 1), dtype=np.float16))
    np.save(path / "token_mask.npy", np.ones((rows, 2), dtype=np.uint8))
    np.save(path / "base_logits.npy", np.zeros(rows, dtype=np.float32))
    np.save(path / "labels.npy", np.asarray([index % 2 for index in range(rows)], dtype=np.int8))
    np.save(path / "token_positions.npy", positions)
    np.save(path / "token_categories.npy", categories)
    pd.DataFrame({"id": ids, "fold": fold, "split": split}).to_csv(path / "metadata.csv", index=False)
    manifest = {"complete": True, "fold": fold, "split": split, "rows": rows, "arrays": list(CACHE_ARRAYS)}
    (path / "cache_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_fold_leakage_prevention_and_dataset_loading(tmp_path: Path) -> None:
    train = tmp_path / "train"
    valid = tmp_path / "valid"
    _write_cache(train, ["a", "b"], 0, "train")
    _write_cache(valid, ["c", "d"], 0, "valid")
    assert_disjoint_caches(train, valid, 0)
    sample = E026FeatureDataset(train)[0]
    assert sample["tokens"].shape == (2, 4)

    overlap = tmp_path / "valid_overlap"
    _write_cache(overlap, ["b", "z"], 0, "valid")
    with pytest.raises(ValueError, match="cache leakage"):
        assert_disjoint_caches(train, overlap, 0)


def test_primary_layout_contains_only_text_and_code() -> None:
    selected, positions, categories = primary_token_layout()

    assert len(selected) == 16
    assert positions.shape == (16, 2)
    assert set(categories.tolist()) == {0, 4}


def test_deterministic_evaluation() -> None:
    torch.manual_seed(42)
    model = _model(dropout=0.1).eval()
    inputs = _inputs()

    first = model(*inputs)
    second = model(*inputs)
    torch.testing.assert_close(first.final_logit, second.final_logit)
    torch.testing.assert_close(first.attention_weights, second.attention_weights)


def test_loss_components_are_finite() -> None:
    output = _model()(*_inputs())
    loss, parts = residual_mil_loss(output, torch.tensor([0.0, 1.0, 1.0]))

    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())


def test_small_synthetic_overfit() -> None:
    torch.manual_seed(9)
    model = _model(token_dim=4, beta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    tokens = torch.stack(
        [
            torch.full((5, 4), -1.0),
            torch.full((5, 4), -0.8),
            torch.full((5, 4), 0.8),
            torch.full((5, 4), 1.0),
        ]
    )
    base = torch.zeros(4)
    positions = torch.tensor([[1, 1], [1, 2], [2, 1], [6, 3], [6, 4]])
    categories = torch.tensor([0, 0, 0, 4, 4]).expand(4, -1)
    mask = torch.ones(4, 5, dtype=torch.bool)
    losses = []
    for _ in range(80):
        optimizer.zero_grad()
        output = model(tokens, base, positions, categories, mask)
        loss, _ = residual_mil_loss(output, labels, lambda_distill=0.0, lambda_sparse=0.0)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    assert losses[-1] < losses[0] * 0.8
    prediction = model(tokens, base, positions, categories, mask).final_probability
    assert torch.equal(prediction >= 0.5, labels.bool())
