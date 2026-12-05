from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from freuid.metrics.freuid import score_metrics
from freuid.pipeline import ModelEma, build_model, build_transforms, load_yaml, resolve_model_metadata, transform_config


CONFIG = Path("configs/E012_convnext_small_384_e005d_recipe_lr1e4.yaml")
E005D_CONFIG = Path("outputs/runs/E005d_effv2s_384_e002_safe_aug_lr1e4/fold0/effective_config.yaml")


def test_e012_config_is_exact_fixed_recipe() -> None:
    config = load_yaml(CONFIG)
    assert config["experiment"]["id"] == "E012_convnext_small_384_e005d_recipe_lr1e4"
    assert config["model"]["name"] == config["model"]["arch"] == "convnext_small"
    assert config["model"]["library"] == "torchvision"
    assert config["model"]["pretrained"] is True
    assert config["model"]["num_classes"] == 1
    assert config["model"]["image_size"] == config["preprocessing"]["target_size"] == 384
    assert config["training"]["learning_rate"] == config["training"]["lr"] == 1e-4
    assert config["training"]["epochs"] == config["training"]["max_epochs"] == 6
    assert config["training"]["early_stopping_patience"] == 2
    assert config["training"]["batch_size"] == 8
    assert config["training"]["grad_accum_steps"] == 2
    assert config["training"]["amp"] is config["training"]["ema"] is True
    assert config["experiment"]["seed"] == 42


def test_e012_preprocessing_and_augmentation_policy() -> None:
    config = load_yaml(CONFIG)
    e005d = load_yaml(E005D_CONFIG)
    assert config["preprocessing"]["mode"] == "direct_square_resize_no_padding"
    assert config["preprocessing"]["preserve_aspect_ratio"] is False
    assert "letterbox" not in config["preprocessing"]["train_order"]
    assert config["augmentations"]["train"]["color_jitter"] == "mild"
    assert config["augmentations"]["capture_jpeg"]["enabled"] is False
    assert config["augmentations"]["jpeg_compression"]["enabled"] is False
    assert not e005d["augmentations"].get("capture_jpeg", {}).get("enabled", False)
    assert config["training"]["loss"] == "BCEWithLogitsLoss"
    assert config["training"]["optimizer"] == "AdamW"


def test_direct_square_transform_does_not_letterbox() -> None:
    config = load_yaml(CONFIG)
    _, evaluate = build_transforms(32, transform_config(config))
    tensor = evaluate(Image.new("RGB", (64, 16), (0, 0, 0)))
    assert tensor.shape == (3, 32, 32)
    torch.testing.assert_close(tensor[:, 0, 16], tensor[:, 16, 16])


def test_metadata_resolves_convnext_small_not_tiny() -> None:
    config = load_yaml(CONFIG)
    metadata = resolve_model_metadata(config)
    assert metadata["resolved_name"] == metadata["resolved_arch"] == "convnext_small"
    assert metadata["resolved_library"] == "torchvision"
    assert metadata["weights_name"] == "ConvNeXt_Small_Weights.IMAGENET1K_V1"
    assert metadata["fallback_used"] is False
    assert "tiny" not in metadata["resolved_name"]


def test_build_model_requests_small_pretrained_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    import freuid.pipeline as pipeline
    seen = {}
    class Fake(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classifier = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity(), torch.nn.Linear(4, 1000))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.classifier[2](torch.ones(len(x), 4))
    def fake_small(*, weights):
        seen["weights"] = weights
        return Fake()
    monkeypatch.setattr(pipeline.models, "convnext_small", fake_small)
    monkeypatch.setattr(pipeline.models, "convnext_tiny", lambda **_: pytest.fail("ConvNeXt-Tiny fallback invoked"))
    model, deviations, metadata = build_model(load_yaml(CONFIG))
    assert not deviations
    assert metadata["resolved_name"] == "convnext_small"
    assert seen["weights"] == pipeline.models.ConvNeXt_Small_Weights.IMAGENET1K_V1
    assert model(torch.zeros(2, 3, 4, 4)).shape == (2, 1)


def test_fallback_is_explicit_and_cannot_change_family() -> None:
    config = load_yaml(CONFIG)
    assert config["model"]["allow_fallback"] is True
    assert config["model"]["fallback_library"] == "torchvision"
    assert config["model"]["fallback_name"] == "convnext_small"


def test_ema_state_roundtrip() -> None:
    model = torch.nn.Linear(3, 1)
    ema = ModelEma(model, decay=.9)
    with torch.no_grad():
        model.weight.add_(1)
    ema.update(model)
    state = ema.state_dict(model)
    clone = torch.nn.Linear(3, 1)
    clone.load_state_dict(state)
    for name, value in state.items():
        torch.testing.assert_close(clone.state_dict()[name], value)


def test_checkpoint_roundtrip_reproduces_output(tmp_path: Path) -> None:
    model = torch.nn.Linear(3, 1)
    x = torch.randn(2, 3)
    path = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict": model.state_dict(), "model_metadata": {"resolved_name": "convnext_small"}}, path)
    clone = torch.nn.Linear(3, 1)
    payload = torch.load(path, weights_only=False)
    clone.load_state_dict(payload["model_state_dict"])
    torch.testing.assert_close(model(x), clone(x))
    assert payload["model_metadata"]["resolved_name"] == "convnext_small"


def test_fold_outputs_are_distinct_and_public_is_disabled() -> None:
    config = load_yaml(CONFIG)
    template = config["outputs"]["oof_predictions"]
    assert template.format(fold=0) != template.format(fold=1)
    assert "E012_convnext_small_384_e005d_recipe_lr1e4" in template
    assert config["training"]["public_inference_after_training"] is False
    assert not Path(config["outputs"]["public_predictions"]).exists()


def test_existing_fold0_oof_matches_manifest_order_and_direction() -> None:
    oof_path = Path("outputs/oof/E012_convnext_small_384_e005d_recipe_lr1e4_fold0_oof.csv")
    if not oof_path.exists():
        pytest.skip("Prior fold0 provenance artifact not present")
    oof = pd.read_csv(oof_path, dtype={"id": str})
    split = pd.read_csv("outputs/splits/leave_one_type_out_fold0.csv", dtype={"id": str})
    valid = split.loc[split["role"].eq("valid")]
    assert oof["id"].tolist() == valid["id"].tolist()
    assert oof["label"].tolist() == valid["label"].tolist()
    assert np.isfinite(oof[["score", "logit"]]).all().all()
    assert score_metrics(oof["label"], oof["score"]).freuid_error_score < score_metrics(oof["label"], -oof["score"]).freuid_error_score


def test_e005d_and_metric_behavior_remain_backward_compatible() -> None:
    e005d = load_yaml(E005D_CONFIG)
    assert e005d["model"]["name"] in {"efficientnet_v2_s", "efficientnetv2_s"}
    perfect = score_metrics(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]))
    assert perfect.freuid_error_score == pytest.approx(0)

