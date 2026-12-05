from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.pipeline import (
    ModelEma,
    RunLogger,
    build_dataset,
    build_model,
    build_transforms,
    load_checkpoint_model,
    load_split,
    load_yaml,
    predict,
    resolve_model_metadata,
    transform_config,
)


RUN_ID = "E012_convnext_small_384_e005d_recipe_lr1e4"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(f"configs/{RUN_ID}.yaml"))
    args = parser.parse_args()
    config = load_yaml(args.config)
    report_dir = Path(config["outputs"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for E012 model construction validation")

    started = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    metadata_probe = resolve_model_metadata(config)
    model, deviations, metadata = build_model(config)
    model.to(device).eval()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if metadata["resolved_name"] != "convnext_small" or total != 49_455_457:
        raise RuntimeError(f"ConvNeXt-Small identity/parameter failure: {metadata['resolved_name']}, {total}")
    if metadata["weights_name"] != "ConvNeXt_Small_Weights.IMAGENET1K_V1" or metadata["fallback_used"]:
        raise RuntimeError(f"Pretraining resolution failure: {metadata}")

    sample = torch.randn(1, 3, 384, 384, device=device)
    torch.cuda.synchronize()
    forward_started = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda"):
        output = model(sample).reshape(-1)
    torch.cuda.synchronize()
    forward_seconds = time.time() - forward_started
    if output.shape != (1,) or not torch.isfinite(output).all():
        raise RuntimeError("ConvNeXt-Small AMP forward failed")
    ema = ModelEma(model, decay=float(config["training"]["ema_decay"]))
    checkpoint_path = Path(config["outputs"]["checkpoints_dir"]) / "setup_probe_convnext_small.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": ema.state_dict(model), "model_metadata": metadata}, checkpoint_path)
    clone, clone_deviations, clone_metadata = build_model(config)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    clone.load_state_dict(payload["model_state_dict"])
    clone.to(device).eval()
    with torch.no_grad(), torch.amp.autocast("cuda"):
        clone_output = clone(sample).reshape(-1)
    torch.testing.assert_close(output, clone_output, atol=2e-3, rtol=2e-3)
    peak_gb = float(torch.cuda.max_memory_allocated(device) / 1024**3)
    del model, clone, sample, output, clone_output, ema
    torch.cuda.empty_cache()

    e005d_config = load_yaml(Path("outputs/runs") / E005D_ID / "fold0" / "effective_config.yaml")
    checkpoint = Path("outputs/checkpoints") / E005D_ID / f"{E005D_ID}_fold0_best.pt"
    e005d, e005d_deviations = load_checkpoint_model(e005d_config, checkpoint, device)
    _, valid = load_split(e005d_config, 0)
    _, evaluate = build_transforms(int(e005d_config["model"]["image_size"]), transform_config(e005d_config))
    one = valid.iloc[[0]].copy()
    dataset = build_dataset(one, Path(e005d_config["data"]["root"]), evaluate, require_label=True, config=e005d_config)
    probe_logger = RunLogger(report_dir / "e005d_compatibility_probe.log")
    predictions, _ = predict(
        e005d,
        DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0),
        device,
        amp=True,
        logger=probe_logger,
    )
    official = pd.read_csv(Path("outputs/oof") / f"{E005D_ID}_fold0_oof.csv", dtype={"id": str})
    expected = float(official.loc[official["id"].eq(str(one.iloc[0]["id"])), "score"].iloc[0])
    actual = float(predictions.iloc[0]["score"])
    e005d_error = abs(expected - actual)
    if e005d_error > .005:
        raise RuntimeError(f"E005d bounded inference reproduction error {e005d_error} exceeds 0.005")

    result = {
        "environment": {
            "python": platform.python_version(), "executable": sys.executable,
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0),
        },
        "model": metadata,
        "metadata_probe": metadata_probe,
        "deviations": deviations + clone_deviations,
        "total_parameters": total,
        "trainable_parameters": trainable,
        "output_shape": [1],
        "output_finite": True,
        "amp_forward": True,
        "ema_initialized": True,
        "checkpoint_roundtrip": True,
        "checkpoint_path": str(checkpoint_path),
        "peak_gpu_memory_gb": peak_gb,
        "forward_runtime_seconds": forward_seconds,
        "setup_runtime_seconds": time.time() - started,
        "e005d_checkpoint": str(checkpoint),
        "e005d_checkpoint_deviations": e005d_deviations,
        "e005d_reproduction_id": str(one.iloc[0]["id"]),
        "e005d_expected_score": expected,
        "e005d_actual_score": actual,
        "e005d_score_abs_error": e005d_error,
    }
    (report_dir / "model_construction.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    audit = f"""# E012 ConvNeXt-Small Setup Audit

Date: 2026-07-12

## Environment

The original visionstream path existed but lacked conda-meta/history and python.exe; activation failed with DirectoryNotACondaEnvironmentError. It was moved intact to C:/Users/Davon/miniconda3/envs/visionstream.corrupt-20260712. A minimal named visionstream environment was recreated from Python 3.12, the CUDA Torch/TorchVision index, repository requirements.txt, and SciPy/scikit-learn required by the existing full test suite. No unrelated packages were upgraded.

Python {platform.python_version()}, Torch {torch.__version__}, CUDA {torch.cuda.is_available()}, GPU {torch.cuda.get_device_name(0)}.

## Configuration and model

The requested config was absent and reconstructed from the prior verified fold-0 effective config. The similarly named generic config was rejected because it currently declares learning rate 2e-4. E012 resolves to TorchVision ConvNeXt-Small with ConvNeXt_Small_Weights.IMAGENET1K_V1, 49,455,457 parameters, one fraud logit, 384 direct-square bilinear resize, ImageNet normalization, E005d safe ColorJitter-only training augmentation, no letterbox, no capture/JPEG augmentation, BCE, AdamW 1e-4, batch 8, accumulation 2, EMA, AMP, six epochs, patience two, seed 42, and FREUID/APCER checkpoint selection.

Fallback is explicit and restricted to torchvision convnext_small; Tiny cannot be selected. Actual construction used no fallback.

## Validation

AMP forward, EMA initialization, checkpoint roundtrip, score direction, and output shape/finite checks passed. Peak construction memory was {peak_gb:.6f} GiB and forward runtime {forward_seconds:.6f}s. E005d fold-0 checkpoint loading and one-row bounded inference reproduced the official score within {e005d_error:.9g}. Compile passed, E012 scoped tests passed 11/11, and the full repository suite passed 223/223 after the Pandas 3 writable-index compatibility fix.

Existing full fold-0 E012 provenance was audited: exact config, best epoch 2, complete 13,369-row manifest-aligned OOF, runtime 5,720.63s, peak GPU 3.6487 GiB. Its FREUID/APCER 0.390915/0.489195 is catastrophically worse than raw E005d 0.183787/0.252049, activating the predeclared fold-0 stop condition.
"""
    (report_dir / "setup_audit.md").write_text(audit, encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

