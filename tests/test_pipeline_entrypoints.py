from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

import torch
from torchvision.transforms import InterpolationMode

from freuid.pipeline import (
    MultiViewLateFusionClassifier,
    ResidualForensicTransform,
    RunLogger,
    LetterboxResize,
    build_model,
    build_dataset,
    build_submission,
    build_transforms,
    compute_view_records,
    load_yaml,
    resolve_training_folds,
    train_main,
    transform_config,
)


def test_config_loading() -> None:
    config = load_yaml(Path("configs/sanity_convnext_tiny_384.yaml"))

    assert config["experiment"]["id"] == "sanity_convnext_tiny_384"
    assert config["model"]["image_size"] == 384


def test_logger_writes_text_file(tmp_path: Path) -> None:
    log_path = tmp_path / "run_log.txt"
    logger = RunLogger(log_path)

    logger.info("stage message")
    logger.progress("train", 1, 2, extra="loss=1.0")
    logger.close()

    text = log_path.read_text(encoding="utf-8")
    assert "stage message" in text
    assert "train progress 1/2" in text


def test_submission_stub_preserves_order_and_placeholders(tmp_path: Path) -> None:
    sample = tmp_path / "sample_submission.csv"
    resolution = tmp_path / "resolution.csv"
    output = tmp_path / "submission.csv"
    pd.DataFrame({"id": ["a", "b", "c"], "label": [0, 0, 0]}).to_csv(sample, index=False)
    pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "status": ["available_local_test", "unavailable_test_placeholder", "available_local_test"],
            "image_path": ["public_test/a.jpeg", "", "public_test/c.jpeg"],
            "resolved_path": ["public_test/a.jpeg", "", "public_test/c.jpeg"],
        }
    ).to_csv(resolution, index=False)
    predictions = pd.DataFrame({"id": ["a", "c"], "score": [0.25, 0.75]})

    stats = build_submission(sample, resolution, predictions, output)
    result = pd.read_csv(output)

    assert stats == {"rows": 3, "available_local_test_ids": 2, "unavailable_test_placeholder_ids": 1}
    assert result["id"].tolist() == ["a", "b", "c"]
    assert result["label"].tolist() == [0.25, 0.0, 0.75]


def test_package_entrypoints_importable() -> None:
    import freuid.infer  # noqa: F401
    import freuid.submit  # noqa: F401
    import freuid.train  # noqa: F401
    import freuid.validate  # noqa: F401


def test_training_fold_resolution_supports_default_single_multi_and_all() -> None:
    config = {"split": {"fold": 1, "fold_files": {"0": "fold0.csv", "1": "fold1.csv", "2": "fold2.csv"}}}

    assert resolve_training_folds(config, None, all_folds=False) == [1]
    assert resolve_training_folds(config, [2], all_folds=False) == [2]
    assert resolve_training_folds(config, [0, 2], all_folds=False) == [0, 2]
    assert resolve_training_folds(config, None, all_folds=True) == [0, 1, 2]


def test_train_main_accepts_multiple_explicit_folds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import freuid.pipeline as pipeline

    config = {
        "experiment": {"id": "multi_fold_cli_test", "seed": 123},
        "training": {"enabled": True},
        "split": {"fold": 0, "fold_files": {"0": "fold0.csv", "1": "fold1.csv", "2": "fold2.csv", "3": "fold3.csv", "4": "fold4.csv"}},
        "outputs": {"run_dir": str(tmp_path / "runs")},
    }
    seen_folds: list[int] = []

    def fake_train_one_fold(config_arg, config_path, fold, args, device):
        seen_folds.append(fold)
        assert args.fold == [2, 3, 4]
        return {"fold": fold}

    monkeypatch.setattr(pipeline, "load_yaml", lambda path: config)
    monkeypatch.setattr(pipeline, "set_seed", lambda seed: None)
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pipeline.torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(pipeline, "train_one_fold", fake_train_one_fold)

    train_main(["--config", "unused.yaml", "--fold", "2", "3", "4", "--num-workers", "0"])

    assert seen_folds == [2, 3, 4]
    assert (tmp_path / "runs" / "training_summary.json").exists()


def test_strict_timm_config_rejects_missing_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_find_spec(name: str) -> object | None:
        return None if name == "timm" else object()

    monkeypatch.setattr("freuid.pipeline.importlib.util.find_spec", fake_find_spec)
    config = {
        "model": {
            "library": "timm",
            "name": "convnext_tiny",
            "pretrained": True,
            "allow_pretrained_download": True,
            "allow_fallback": False,
            "fallback_library": "torchvision",
            "fallback_name": "convnext_tiny",
            "image_size": 384,
        }
    }

    with pytest.raises(RuntimeError, match="allow_fallback=false"):
        build_model(config)


def test_letterbox_transform_preserves_content_aspect_with_padding() -> None:
    _, eval_tf = build_transforms(
        32,
        {
            "safe_only": False,
            "interpolation": "nearest",
            "valid": {"resize_behavior": "letterbox"},
        },
    )
    image = Image.new("RGB", (20, 10), (0, 0, 0))

    tensor = eval_tf(image)

    assert tuple(tensor.shape) == (3, 32, 32)
    # A 2:1 image letterboxed to 32x32 should have white padding at the top,
    # while the center remains the original black content.
    assert float(tensor[0, 0, 16]) > float(tensor[0, 16, 16])


def test_transform_config_uses_resolved_model_preprocessing_metadata() -> None:
    config = {
        "model": {
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
            "interpolation": "bicubic",
        },
        "augmentations": {
            "safe_only": False,
            "interpolation": "bilinear",
            "valid": {"resize_behavior": "direct_square_resize_no_padding"},
        },
    }

    transforms_config = transform_config(config)
    _, eval_tf = build_transforms(8, transforms_config)
    tensor = eval_tf(Image.new("RGB", (8, 8), (0, 0, 0)))

    assert transforms_config["interpolation"] == "bicubic"
    assert transforms_config["mean"] == [0.5, 0.5, 0.5]
    assert transforms_config["std"] == [0.5, 0.5, 0.5]
    assert torch.allclose(tensor, torch.full_like(tensor, -1.0))


def test_multiview_crop_records_are_stable_and_do_not_export_crops() -> None:
    image = Image.new("RGB", (80, 40), (255, 255, 255))
    view_names = ["full", "top_band", "middle_band", "bottom_band", "upper_left", "upper_right", "text_density_patch", "edge_density_patch"]

    records = compute_view_records(image, view_names)

    assert [record["crop_name"] for record in records] == view_names
    assert len(records) == 8
    assert records[0]["x1"] == 0
    assert records[0]["y1"] == 0
    assert records[0]["x2"] == 80
    assert records[0]["y2"] == 40
    assert all(record["x2"] > record["x1"] and record["y2"] > record["y1"] for record in records)
    assert all("selector_score" in record for record in records)


def test_multiview_late_fusion_uses_fixed_weights() -> None:
    encoder = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 2, bias=False))
    model = MultiViewLateFusionClassifier(
        encoder,
        feature_dim=2,
        view_names=["full", "top_band", "middle_band"],
        full_weight=0.50,
        mean_crop_weight=0.25,
        max_crop_weight=0.25,
    )
    with torch.no_grad():
        model.encoder[1].weight.zero_()
        model.crop_head.weight.zero_()
        model.crop_head.bias.fill_(1.0)

    output = model(torch.zeros(2, 3, 3, 4, 4))

    assert tuple(output["view_logits"].shape) == (2, 3)
    assert torch.allclose(output["logit"], torch.ones(2))


def test_residual_forensic_transform_returns_finite_nonzero_tensor() -> None:
    image = Image.new("RGB", (48, 32), (128, 128, 128))
    for x in range(8, 40):
        for y in range(10, 22):
            image.putpixel((x, y), (240 if x % 2 else 20, 40, 200))
    transform = ResidualForensicTransform(LetterboxResize(64, interpolation=InterpolationMode.NEAREST), jpeg_quality=75)

    tensor = transform(image)

    assert tuple(tensor.shape) == (3, 64, 64)
    assert torch.isfinite(tensor).all()
    # Residual tensors are normalized to [0, 1] then mapped to [-1, 1].
    assert float(tensor.min()) >= -1.0
    assert float(tensor.max()) <= 1.0
    assert all(float(channel.std()) > 0.0 for channel in tensor)

def test_residual_letterbox_config_builds_dataset_without_exporting_images(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (36, 24), (255, 255, 255)).save(image_path)
    frame = pd.DataFrame({"id": ["sample"], "image_path": [str(image_path)], "label": [1]})
    config = load_yaml(Path("configs/efficientnetv2s_384_residual_letterbox.yaml"))
    _, eval_tf = build_transforms(64, transform_config(config))

    dataset = build_dataset(frame, tmp_path, eval_tf, require_label=True, config=config)
    item = dataset[0]

    assert tuple(item["image"].shape) == (3, 64, 64)
    assert torch.isfinite(item["image"]).all()
    assert list(tmp_path.glob("*.png")) == []


def test_capture_jpeg_transform_is_train_only_and_in_memory(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (48, 32), (140, 140, 140)).save(image_path)
    config = load_yaml(Path("configs/efficientnetv2s_384_capture_jpeg_aug.yaml"))
    train_tf, eval_tf = build_transforms(64, transform_config(config))
    image = Image.open(image_path).convert("RGB")

    train_tensor = train_tf(image)
    eval_tensor_1 = eval_tf(image)
    eval_tensor_2 = eval_tf(image)

    assert tuple(train_tensor.shape) == (3, 64, 64)
    assert torch.isfinite(train_tensor).all()
    assert torch.isfinite(eval_tensor_1).all()
    assert torch.allclose(eval_tensor_1, eval_tensor_2)
    assert list(tmp_path.glob("*.png")) == []
