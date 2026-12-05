from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from freuid.pipeline import build_train_sampler
from scripts import e025_hard_example_finetune as e025


def test_build_train_sampler_uses_positive_weight_column() -> None:
    frame = pd.DataFrame({"id": ["a", "b", "c"], "e025_sample_weight": [1.0, 2.5, 4.0]})
    sampler, shuffle, stats = build_train_sampler(
        frame,
        {"training": {"sample_weight_col": "e025_sample_weight", "weighted_sampler_epoch_multiplier": 1.5}},
    )

    assert sampler is not None
    assert shuffle is False
    assert stats is not None
    assert stats["sample_weight_col"] == "e025_sample_weight"
    assert stats["weighted_sampler_num_samples"] == 4
    assert stats["sample_weight_max"] == 4.0


def test_build_train_sampler_rejects_missing_or_invalid_weights() -> None:
    with pytest.raises(ValueError, match="missing"):
        build_train_sampler(pd.DataFrame({"id": ["a"]}), {"training": {"sample_weight_col": "weight"}})

    with pytest.raises(ValueError, match="finite and strictly positive"):
        build_train_sampler(
            pd.DataFrame({"id": ["a", "b"], "weight": [1.0, 0.0]}),
            {"training": {"sample_weight_col": "weight"}},
        )


def test_e025_mining_weights_match_hard_example_rules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    train_csv = tmp_path / "train.csv"
    e005d_oof = tmp_path / "e005d_oof.csv"
    pd.DataFrame(
        {
            "id": ["fraud_low", "fraud_patch", "genuine_patch", "plain"],
            "image_path": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
            "label": [1, 1, 0, 0],
            "type": ["A", "A", "B", "B"],
        }
    ).to_csv(train_csv, index=False)
    pd.DataFrame(
        {
            "id": ["fraud_low", "fraud_patch", "genuine_patch", "plain"],
            "score": [0.1, 0.8, 0.2, 0.3],
            "fold": [0, 0, 0, 0],
            "label": [1, 1, 0, 0],
        }
    ).to_csv(e005d_oof, index=False)

    def fake_load_e024c_frame(_prediction_dir, _folds, prefer_anchor):
        assert prefer_anchor == "e017"
        return pd.DataFrame(
            {
                "id": ["fraud_low", "fraud_patch", "genuine_patch", "plain"],
                "fold": [0, 0, 0, 0],
                "label": [1, 1, 0, 0],
                "anchor_score": [0.01, 0.8, 0.4, 0.5],
                "anchor_rank": [0.0, 1.0, 0.4, 0.6],
                "text_code_max_fold_rank": [0.2, 0.9, 0.99, 0.1],
                "text_code_max_raw_component": [0.2, 0.9, 0.99, 0.1],
            }
        )

    monkeypatch.setattr(e025, "load_e024c_frame", fake_load_e024c_frame)

    mined = e025.build_mining_frame(
        folds=(0,),
        train_csv=train_csv,
        e005d_oof=e005d_oof,
        e024b_dir=tmp_path,
        low_score_rank_quantile=0.25,
        fraud_e024c_rank_quantile=0.75,
        genuine_e024c_rank_quantile=0.95,
        fraud_low_classifier_bonus=2.0,
        fraud_high_e024c_bonus=1.5,
        genuine_hard_negative_bonus=1.0,
        max_sample_weight=4.0,
        class_normalize_weights=False,
    ).set_index("id")

    assert mined.loc["fraud_low", "e025_fraud_low_classifier"] == 1
    assert mined.loc["fraud_low", "e025_sample_weight"] == 3.0
    assert mined.loc["fraud_patch", "e025_fraud_high_e024c"] == 1
    assert mined.loc["fraud_patch", "e025_sample_weight"] == 2.5
    assert mined.loc["genuine_patch", "e025_genuine_high_e024c"] == 1
    assert mined.loc["genuine_patch", "e025_sample_weight"] == 2.0
    assert mined.loc["plain", "e025_sample_weight"] == 1.0


def test_e025_config_wires_checkpoint_and_weighted_sampler(tmp_path: Path) -> None:
    base_config = {
        "experiment": {"id": "base", "seed": 42},
        "data": {"train_csv": "data/train_labels.csv"},
        "training": {"epochs": 6, "learning_rate": 1e-4, "loss": "BCEWithLogitsLoss"},
        "outputs": {},
    }

    config = e025.build_config(
        base_config=base_config,
        experiment_id="E025_hard_example_e005d_finetune_lr2e5",
        weighted_train_csv=tmp_path / "train_labels_e025_hard_weights.csv",
        learning_rate=2e-5,
        epochs=2,
        checkpoint_template="outputs/checkpoints/e005d_fold{fold}.pt",
    )

    assert config["experiment"]["id"] == "E025_hard_example_e005d_finetune_lr2e5"
    assert config["data"]["train_csv"].endswith("train_labels_e025_hard_weights.csv")
    assert config["training"]["loss"] == "BCEWithLogitsLoss"
    assert config["training"]["learning_rate"] == 2e-5
    assert config["training"]["sample_weight_col"] == "e025_sample_weight"
    assert config["training"]["init_checkpoint_template"] == "outputs/checkpoints/e005d_fold{fold}.pt"
    assert config["outputs"]["checkpoints_dir"].endswith("E025_hard_example_e005d_finetune_lr2e5")
