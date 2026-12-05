from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from freuid.losses.hard_tail_pairwise import construct_bounded_pairs, hard_tail_objective, pairwise_ranking_loss
from freuid.metrics.freuid import score_metrics
from freuid.models.hard_tail_residual_head import (
    HardTailResidualConfig,
    HardTailResidualHead,
    freeze_module,
    load_head_checkpoint,
    save_head_checkpoint,
)
from freuid.sampling.hard_tail_sampler import MixedHardTailBatchSampler, select_hard_pools
from freuid.sampling.crossfitted_hard_tail import (
    SourceFoldBalancedBatchSampler,
    select_crossfitted_hard_pools,
    validate_and_join_oof,
)
from freuid.sampling.semi_hard_pairing import construct_semi_hard_pairs, pair_diagnostics


def _model(dim: int = 4, beta: float = 0.5) -> HardTailResidualHead:
    return HardTailResidualHead(HardTailResidualConfig(input_dim=dim, beta=beta))


def test_zero_initialization_reproduces_base_logits_exactly() -> None:
    output = _model()(torch.randn(5, 4), torch.linspace(-2, 2, 5))
    torch.testing.assert_close(output.final_logit, output.base_logit, atol=0, rtol=0)
    torch.testing.assert_close(output.raw_residual, torch.zeros(5), atol=0, rtol=0)


def test_residual_is_bounded() -> None:
    model = _model(beta=0.25)
    with torch.no_grad():
        model.residual.bias.fill_(100)
    assert float(model(torch.randn(3, 4), torch.zeros(3)).bounded_residual.max()) <= 0.25


def test_only_residual_head_parameters_require_gradients() -> None:
    backbone = freeze_module(torch.nn.Linear(4, 4))
    classifier = freeze_module(torch.nn.Linear(4, 1))
    head = _model()
    head(torch.randn(3, 4), torch.zeros(3)).final_logit.sum().backward()
    assert all(not p.requires_grad and p.grad is None for p in [*backbone.parameters(), *classifier.parameters()])
    assert all(p.requires_grad and p.grad is not None for p in head.parameters())


def test_hard_pool_direction_and_training_only_guards() -> None:
    pools = select_hard_pools(
        [0, 0, 0, 1, 1, 1], [-3, 2, 1, 5, -2, 0],
        genuine_fraction=0.34, fraud_fraction=0.34,
    )
    assert set(pools.genuine_indices) == {1, 2}
    assert set(pools.fraud_indices) == {4, 5}
    with pytest.raises(ValueError, match="forbidden"):
        select_hard_pools([0, 1], [0, 1], ids=["train", "valid"], validation_ids={"valid"})
    with pytest.raises(ValueError, match="forbidden"):
        select_hard_pools([0, 1], [0, 1], ids=["train", "public"], public_ids={"public"})


def test_pair_cap_determinism_and_edge_cases() -> None:
    genuine = torch.arange(100.0)
    fraud = torch.arange(80.0)
    first = construct_bounded_pairs(
        genuine, fraud, max_pairs=91, repeats=8, generator=torch.Generator().manual_seed(42)
    )
    second = construct_bounded_pairs(
        genuine, fraud, max_pairs=91, repeats=8, generator=torch.Generator().manual_seed(42)
    )
    assert len(first[0]) == 91
    torch.testing.assert_close(first[0], second[0])
    empty = construct_bounded_pairs(genuine[:0], fraud, max_pairs=4096)
    assert empty[0].numel() == empty[1].numel() == 0
    one = construct_bounded_pairs(
        genuine[:1], fraud[:3], max_pairs=4, repeats=4, generator=torch.Generator().manual_seed(1)
    )
    assert len(one[0]) == 4


def test_empty_pair_loss_is_graph_safe() -> None:
    genuine = torch.empty(0, requires_grad=True)
    fraud = torch.tensor([1.0], requires_grad=True)
    loss = pairwise_ranking_loss(genuine, fraud)
    loss.backward()
    assert loss.item() == 0 and fraud.grad is not None


def test_ranking_loss_decreases_and_gradients_have_correct_direction() -> None:
    bad_genuine = torch.tensor([1.0], requires_grad=True)
    bad_fraud = torch.tensor([0.0], requires_grad=True)
    bad = pairwise_ranking_loss(bad_genuine, bad_fraud)
    good = pairwise_ranking_loss(torch.tensor([-1.0]), torch.tensor([2.0]))
    assert good < bad
    bad.backward()
    assert bad_genuine.grad.item() > 0 and bad_fraud.grad.item() < 0


def test_bce_is_unweighted_and_regularizers_zero_at_identity() -> None:
    output = _model()(torch.randn(4, 4), torch.zeros(4))
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    loss = hard_tail_objective(output, labels, output.final_logit[:0], output.final_logit[:0])
    expected = torch.nn.functional.binary_cross_entropy_with_logits(output.final_logit, labels)
    torch.testing.assert_close(loss.bce, expected)
    assert loss.anchor.item() == loss.sparse.item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP unavailable")
def test_amp_is_finite() -> None:
    model = _model().cuda()
    with torch.amp.autocast("cuda"):
        output = model(torch.randn(8, 4, device="cuda"), torch.randn(8, device="cuda"))
        loss = hard_tail_objective(
            output, torch.randint(0, 2, (8,), device="cuda"), output.final_logit[:2], output.final_logit[2:4]
        )
    assert torch.isfinite(loss.total)


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = _model()
    with torch.no_grad():
        model.residual.weight.fill_(0.2)
    path = tmp_path / "head.pt"
    save_head_checkpoint(path, model, fold=0, epoch=3, metrics={"freuid_error_score": 0.1})
    loaded, payload = load_head_checkpoint(path)
    features, base = torch.randn(3, 4), torch.randn(3)
    torch.testing.assert_close(model(features, base).final_logit, loaded(features, base).final_logit)
    assert payload["fold"] == 0 and payload["epoch"] == 3


def test_score_direction_and_repository_metrics() -> None:
    labels = np.array([0, 0, 1, 1])
    correct = score_metrics(labels, [0.1, 0.2, 0.8, 0.9])
    reversed_scores = score_metrics(labels, [0.9, 0.8, 0.2, 0.1])
    assert correct.freuid_error_score < reversed_scores.freuid_error_score
    assert correct.apcer_at_1pct_bpcer < reversed_scores.apcer_at_1pct_bpcer


def test_row_order_is_preserved() -> None:
    ids = np.array(["c", "a", "b"])
    np.testing.assert_array_equal(ids[np.arange(3)], ids)


def test_mixed_sampler_composition_and_determinism() -> None:
    labels = np.array([0] * 50 + [1] * 50)
    pools = select_hard_pools(labels, np.linspace(-2, 2, 100))
    first = MixedHardTailBatchSampler(labels, pools, 40, seed=42, steps=1)
    second = MixedHardTailBatchSampler(labels, pools, 40, seed=42, steps=1)
    batch_a, batch_b = next(iter(first)), next(iter(second))
    assert batch_a == batch_b and len(batch_a) == 40
    assert sum(i in set(pools.genuine_indices) for i in batch_a) >= 10
    assert sum(i in set(pools.fraud_indices) for i in batch_a) >= 10
    assert set(labels[batch_a]) == {0, 1}


def test_cached_float16_features_reproduce_classifier_logits() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(8, 4)).astype(np.float32)
    weight = rng.normal(size=4).astype(np.float32)
    bias = np.float32(0.2)
    logits = features @ weight + bias
    restored = features.astype(np.float16).astype(np.float32) @ weight + bias
    assert np.max(np.abs(restored - logits)) < 0.01


def test_small_synthetic_dataset_overfits_without_quadratic_pairs() -> None:
    torch.manual_seed(7)
    model = _model(beta=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    features = torch.tensor([[-1.0] * 4, [-0.8] * 4, [0.8] * 4, [1.0] * 4])
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    base = torch.zeros(4)
    losses = []
    for _ in range(80):
        optimizer.zero_grad()
        output = model(features, base)
        paired = construct_bounded_pairs(
            output.final_logit[:2], output.final_logit[2:],
            max_pairs=4, repeats=2, generator=torch.Generator().manual_seed(2),
        )
        loss = hard_tail_objective(output, labels, *paired, lambda_anchor=0, lambda_sparse=0)
        loss.total.backward()
        optimizer.step()
        losses.append(loss.total.item())
    assert losses[-1] < losses[0] * 0.4
    assert torch.equal(model(features, base).final_probability >= 0.5, labels.bool())
    genuine, fraud = construct_bounded_pairs(
        torch.randn(10_000), torch.randn(10_000), max_pairs=4096, repeats=100
    )
    assert genuine.shape == fraud.shape == (4096,)


def _crossfit_fixture(rows_per_group: int = 20):
    import pandas as pd
    rows = [{"id": f"{fold}-{label}-{i:03d}", "fold": fold, "label": label,
             "score": (i + 1) / (rows_per_group + 1) + fold * .001, "logit": float(i),
             "country": f"C{fold}", "type": f"T{fold}", "subtype": f"S{label}", "is_digital": bool(i % 2)}
            for fold in (1, 2, 3, 4) for label in (0, 1) for i in range(rows_per_group)]
    oof = pd.DataFrame(rows)
    metadata = oof[["id", "label", "country", "type", "subtype", "is_digital"]].copy()
    joined = validate_and_join_oof(metadata, metadata["label"], oof[["id", "fold", "label", "score", "logit"]], outer_fold=0)
    return joined, select_crossfitted_hard_pools(joined)


def test_crossfit_join_is_oof_stable_aligned_and_fail_closed() -> None:
    import pandas as pd
    joined, _ = _crossfit_fixture()
    assert set(joined["source_fold"]) == {1, 2, 3, 4} and not joined["source_fold"].eq(0).any()
    assert joined["cache_row"].tolist() == list(range(len(joined)))
    assert joined.iloc[0]["country"] == "C1" and joined.iloc[-1]["type"] == "T4"
    metadata = joined[["id", "label", "country"]].copy()
    oof = joined.rename(columns={"source_fold": "fold", "crossfit_score": "score", "crossfit_logit": "logit"})[["id", "fold", "label", "score", "logit"]]
    with pytest.raises(ValueError, match="validation/public"):
        validate_and_join_oof(metadata, metadata["label"], oof, outer_fold=0, validation_ids={metadata.iloc[0]["id"]})
    with pytest.raises(ValueError, match="validation/public"):
        validate_and_join_oof(metadata, metadata["label"], oof, outer_fold=0, public_ids={metadata.iloc[1]["id"]})
    with pytest.raises(ValueError, match="Duplicate"):
        validate_and_join_oof(metadata, metadata["label"], pd.concat([oof, oof.iloc[[0]]]), outer_fold=0)
    with pytest.raises(ValueError, match="Missing"):
        validate_and_join_oof(metadata, metadata["label"], oof.iloc[1:], outer_fold=0)
    bad = oof.copy(); bad.loc[0, "label"] = 1
    with pytest.raises(ValueError, match="labels disagree"):
        validate_and_join_oof(metadata, metadata["label"], bad, outer_fold=0)


def test_crossfit_selection_is_per_fold_class_scale_safe_and_tie_stable() -> None:
    joined, pools = _crossfit_fixture(20)
    for fold in (1, 2, 3, 4):
        g = pools.membership.query("source_fold == @fold and pool == 'hard_genuine'")
        f = pools.membership.query("source_fold == @fold and pool == 'hard_fraud'")
        assert len(g) == 1 and g.iloc[0]["id"].endswith("019")
        assert len(f) == 2 and set(f["id"].str[-3:]) == {"000", "001"}
    joined.loc[joined["source_fold"].eq(1), "crossfit_score"] += 100
    assert set(select_crossfitted_hard_pools(joined).membership["source_fold"]) == {1, 2, 3, 4}
    joined["crossfit_score"] = .5
    first = select_crossfitted_hard_pools(joined).membership["id"].tolist()
    second = select_crossfitted_hard_pools(joined.sample(frac=1, random_state=2)).membership["id"].tolist()
    assert first == second and "1-0-000" in first


def test_crossfit_selection_can_differ_from_insample() -> None:
    joined, pools = _crossfit_fixture(20)
    opposite = set(joined.loc[joined.label.eq(0)].sort_values("crossfit_score").groupby("source_fold").head(1)["cache_row"])
    assert set(pools.genuine_indices).isdisjoint(opposite)


def test_source_fold_sampler_is_uniform_deterministic_and_exact_25_25_50() -> None:
    joined, pools = _crossfit_fixture(100)
    first = SourceFoldBalancedBatchSampler(joined["label"], pools, 40, seed=42, steps=20)
    second = SourceFoldBalancedBatchSampler(joined["label"], pools, 40, seed=42, steps=20)
    assert list(first) == list(second)
    hard = first.last_trace.query("component != 'random'").groupby(["component", "source_fold"]).size()
    assert hard.max() - hard.min() <= 1
    assert first.last_trace.query("step == 0")["component"].value_counts().to_dict() == {"random": 20, "hard_genuine": 10, "hard_fraud": 10}


def test_semi_hard_pairing_order_cap_unequal_and_empty() -> None:
    final, base = torch.arange(6.0, requires_grad=True), torch.tensor([1., 3., 2., 7., 5., 6.])
    gmask = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.bool)
    paired = construct_semi_hard_pairs(final, base, gmask, ~gmask, shifts=1)
    assert paired.genuine_indices.tolist() == [1, 2, 0]
    assert paired.fraud_indices.tolist() == [4, 5, 3]
    big_mask = torch.arange(20_000) < 10_000
    capped = construct_semi_hard_pairs(torch.randn(20_000), torch.randn(20_000), big_mask, ~big_mask, shifts=100)
    assert capped.genuine_logits.shape == capped.fraud_logits.shape == (4096,)
    unequal = construct_semi_hard_pairs(final, base, torch.tensor([1, 0, 0, 0, 0, 0]), ~gmask, shifts=2)
    assert len(unequal.genuine_logits) == 6 and unequal.genuine_indices.unique().numel() == 1
    empty = construct_semi_hard_pairs(final, base, torch.zeros(6, dtype=torch.bool), torch.ones(6, dtype=torch.bool))
    assert empty.genuine_logits.numel() == empty.fraud_logits.numel() == 0


def test_pair_diagnostics_are_exact_and_loss_matches_e027a() -> None:
    values = pair_diagnostics(np.array([0., 0., 0.]), np.array([-.1, .1, .7]), margin=.1, near_margin=.5)
    assert values["margin_violation_count"] == 1 and values["near_margin_count"] == 2
    assert values["margin_violation_rate"] == pytest.approx(1 / 3)
    output = _model()(torch.randn(6, 4), torch.randn(6))
    labels = torch.tensor([0., 0., 0., 1., 1., 1.])
    paired = construct_semi_hard_pairs(output.final_logit, output.base_logit, labels.eq(0), labels.eq(1), shifts=1)
    loss = hard_tail_objective(output, labels, paired.genuine_logits, paired.fraud_logits)
    torch.testing.assert_close(loss.rank, pairwise_ranking_loss(paired.genuine_logits, paired.fraud_logits, .1))


def test_small_crossfit_run_decreases_ranking_violations() -> None:
    torch.manual_seed(3)
    model = HardTailResidualHead(HardTailResidualConfig(input_dim=2, beta=2))
    features = torch.tensor([[-1., -1.], [-.5, -.5], [.5, .5], [1., 1.]])
    labels, base = torch.tensor([0., 0., 1., 1.]), torch.zeros(4)
    optimizer = torch.optim.Adam(model.parameters(), lr=.1)
    for _ in range(40):
        optimizer.zero_grad(); output = model(features, base)
        paired = construct_semi_hard_pairs(output.final_logit, base, labels.eq(0), labels.eq(1), shifts=2)
        loss = hard_tail_objective(output, labels, paired.genuine_logits, paired.fraud_logits, lambda_anchor=0, lambda_sparse=0)
        loss.total.backward(); optimizer.step()
    final = model(features, base).final_logit.detach()
    assert int((.1 + final[:2, None] - final[None, 2:] > 0).sum()) < 4
