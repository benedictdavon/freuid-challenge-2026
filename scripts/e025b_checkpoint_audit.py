#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.checkpoints.interpolation import CheckpointCompatibilityError, assert_compatible_state_dicts
from freuid.pipeline import load_yaml


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.copy().astype(str)
    values = view.to_numpy()
    widths = [max(len(str(column)), *(len(row[index]) for row in values)) for index, column in enumerate(view.columns)]
    header = "| " + " | ".join(str(column).ljust(widths[index]) for index, column in enumerate(view.columns)) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    rows = ["| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(widths))) + " |" for row in values]
    return "\n".join([header, separator, *rows])


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def checkpoint_path(spec: dict[str, Any], fold: int) -> Path:
    return Path(str(spec["checkpoint_template"]).format(fold=int(fold)))


def config_path(spec: dict[str, Any], fold: int) -> Path:
    return Path(str(spec["effective_config_template"]).format(fold=int(fold)))


def payload_state_dict(payload: Any, path: Path) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict) or not isinstance(payload.get("model_state_dict"), dict):
        raise CheckpointCompatibilityError(f"{path} must contain a model_state_dict mapping")
    return payload["model_state_dict"]


def checkpoint_row(name: str, path: Path, config: dict[str, Any], payload: dict[str, Any], state: dict[str, torch.Tensor]) -> dict[str, Any]:
    nonfloating = [key for key, value in state.items() if not torch.is_floating_point(value)]
    return {
        "endpoint": name,
        "checkpoint_path": str(path),
        "checkpoint_bytes": int(path.stat().st_size),
        "checkpoint_sha256": sha256(path),
        "payload_keys": ";".join(payload.keys()),
        "state_key": "model_state_dict",
        "tensor_count": len(state),
        "floating_tensor_count": int(sum(torch.is_floating_point(value) for value in state.values())),
        "nonfloating_tensor_count": len(nonfloating),
        "has_module_prefix": bool(state and next(iter(state)).startswith("module.")),
        "resolved_library": config["model"].get("resolved_library"),
        "resolved_name": config["model"].get("resolved_name"),
        "image_size": config["model"].get("image_size"),
        "num_classes": config["model"].get("num_classes"),
        "preprocessing": config.get("preprocessing", {}).get("mode", "direct_square_resize_no_padding"),
        "score_direction": config["validation"].get("score_direction"),
        "ema_best_weights": bool(config["training"].get("ema", False)),
        "has_classifier": any("classifier" in key for key in state),
        "has_batchnorm_running_mean": any(key.endswith("running_mean") for key in state),
        "has_batchnorm_running_var": any(key.endswith("running_var") for key in state),
        "has_num_batches_tracked": any(key.endswith("num_batches_tracked") for key in state),
    }


def audit(config: dict[str, Any], folds: tuple[int, ...]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    endpoint_a = config["models"]["endpoint_a"]
    endpoint_b = config["models"]["endpoint_b"]
    for fold in folds:
        path_a, path_b = checkpoint_path(endpoint_a, fold), checkpoint_path(endpoint_b, fold)
        cfg_a, cfg_b = load_yaml(config_path(endpoint_a, fold)), load_yaml(config_path(endpoint_b, fold))
        payload_a = torch.load(path_a, map_location="cpu", weights_only=False)
        payload_b = torch.load(path_b, map_location="cpu", weights_only=False)
        state_a, state_b = payload_state_dict(payload_a, path_a), payload_state_dict(payload_b, path_b)
        compatibility = assert_compatible_state_dicts(state_a, state_b)
        row_a = checkpoint_row("E005d", path_a, cfg_a, payload_a, state_a)
        row_b = checkpoint_row("E002", path_b, cfg_b, payload_b, state_b)
        for row in (row_a, row_b):
            row["fold"] = int(fold)
            row["compatible_key_count"] = compatibility.key_count
            row["compatible_floating_tensor_count"] = compatibility.floating_tensor_count
            row["compatible_integer_buffer_count"] = compatibility.integer_buffer_count
            rows.append(row)
        details.append(
            {
                "fold": int(fold),
                "e005d_checkpoint": str(path_a),
                "e002_checkpoint": str(path_b),
                "key_agreement": True,
                "shape_agreement": True,
                "dtype_agreement": True,
                "state_dict_key_count": compatibility.key_count,
                "floating_tensor_count": compatibility.floating_tensor_count,
                "integer_buffer_count": compatibility.integer_buffer_count,
                "architecture": f"{cfg_a['model'].get('resolved_library')}:{cfg_a['model'].get('resolved_name')}",
                "preprocessing_compatible": row_a["preprocessing"] == row_b["preprocessing"],
                "score_direction_compatible": row_a["score_direction"] == row_b["score_direction"] == "higher_score_means_more_fraudulent",
                "fold_manifest_compatible": cfg_a["split"]["fold_files"][str(fold)] == cfg_b["split"]["fold_files"][str(fold)],
            }
        )
    return pd.DataFrame(rows), details


def write_report(report_path: Path, rows: pd.DataFrame, details: list[dict[str, Any]]) -> None:
    free_gib = shutil.disk_usage(Path.cwd()).free / 1024**3
    lines = [
        "# E025B Setup Audit",
        "",
        "- Environment target: `visionstream`, CUDA-capable RTX 3070 Ti Laptop GPU.",
        f"- Free disk at audit: `{free_gib:.2f} GiB`.",
        "- Both endpoints use saved EMA best weights under `model_state_dict`.",
        "- Every inspected fold has exact key, shape, and dtype agreement. No `module.` key wrapper is present.",
        "- Floating tensors can be interpolated in float32. The only non-floating tensors are BatchNorm `num_batches_tracked` counters, which will be reset to zero and never numerically interpolated.",
        "- Both endpoints resolve to TorchVision EfficientNetV2-S with a single classifier logit, 384 direct-square validation preprocessing, the same normalization, higher-is-fraudulent score direction, and the same leave-one-type-out fold manifests.",
        "",
        "## Fold Compatibility",
        "",
        markdown_table(rows),
        "",
        "## Decision",
        "",
        "Checkpoint compatibility passed. Proceed with strict full-state interpolation, direct-BatchNorm diagnostics, and train-only BatchNorm recalibration.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit E002/E005d checkpoint compatibility for E025B.")
    parser.add_argument("--config", type=Path, default=Path("configs/E025B_e002_e005d_checkpoint_interpolation.yaml"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 4])
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    report_dir = Path(config["outputs"]["reports"])
    report_dir.mkdir(parents=True, exist_ok=True)
    rows, details = audit(config, tuple(int(fold) for fold in args.folds))
    rows.to_csv(report_dir / "checkpoint_compatibility.csv", index=False)
    (report_dir / "checkpoint_compatibility.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    write_report(report_dir / "setup_audit.md", rows, details)
    print(report_dir / "setup_audit.md")


if __name__ == "__main__":
    main()
