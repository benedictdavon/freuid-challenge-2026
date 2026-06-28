"""Thin FREUID-side wrapper for the Sunlight/CueNet DeepID model.

The external API reports a score where higher means real/bonafide. FREUID
scores use the opposite convention, so this module always returns both the
raw real score and the inverted fraud score.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

try:
    from scipy import ndimage
except Exception:  # pragma: no cover - only used when scipy is unavailable.
    ndimage = None


DEFAULT_EXTERNAL_REPO = Path("external/ICCV-DeepID2025-Sunlight-main")
DEFAULT_CUENET_SRC = DEFAULT_EXTERNAL_REPO / "CueNet-docker" / "src"
DEFAULT_CHECKPOINT_DIR = DEFAULT_CUENET_SRC / "Cue_Net" / "checkpoint"
DEFAULT_API_CHECKPOINT_NAME = "ICCV2025_DeepID_Localization_1st_Sunlight.pt"
PREFERRED_CHECKPOINT_NAMES = (
    DEFAULT_API_CHECKPOINT_NAME,
    "ICCV2025_DeepID_Detection_1st_Sunlight-002.pt",
    "Re-MTKD_Official_AAAI2025-001.pt",
)
MAP_STAT_COLUMNS = (
    "map_min",
    "map_mean",
    "map_std",
    "map_max",
    "map_p50",
    "map_p90",
    "map_p95",
    "map_p99",
    "map_p995",
    "map_p999",
    "map_top0p1pct_mean",
    "map_top1pct_mean",
    "map_top5pct_mean",
    "map_area_gt_0p1",
    "map_area_gt_0p3",
    "map_area_gt_0p5",
    "map_area_gt_0p7",
    "map_area_gt_0p9",
    "map_entropy",
    "map_probability_like",
    "map_sigmoid_applied",
)
CC_THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
CC_STAT_COLUMNS = tuple(
    f"{name}_gt_{str(threshold).replace('.', 'p')}"
    for threshold in CC_THRESHOLDS
    for name in (
        "cc_count",
        "cc_largest_area_ratio",
        "cc_largest_mean_score",
        "cc_largest_max_score",
        "cc_top3_area_ratio",
        "cc_largest_bbox_area_ratio",
        "cc_largest_bbox_aspect_ratio",
    )
)
REGIONS = (
    "full",
    "top_band",
    "middle_band",
    "bottom_band",
    "left_third",
    "center_third",
    "right_third",
    "upper_left",
    "upper_center",
    "upper_right",
    "middle_left",
    "middle_center",
    "middle_right",
    "lower_left",
    "lower_center",
    "lower_right",
)
REGION_STAT_COLUMNS = tuple(
    f"{region}_{name}"
    for region in REGIONS
    for name in ("mean", "p99", "top1pct_mean", "area_gt_0p5")
)
SUNLIGHT_FEATURE_COLUMNS = (*MAP_STAT_COLUMNS, *CC_STAT_COLUMNS, *REGION_STAT_COLUMNS)
BASE_OUTPUT_METADATA_COLUMNS = (
    "checkpoint_name",
    "checkpoint_type",
    "checkpoint_path",
    "model_output_shape",
    "score_direction",
    "runtime_ms",
    "error_flag",
    "error_message",
)


@dataclass(frozen=True)
class CheckpointInfo:
    path: Path
    size_bytes: int
    candidate_type: str
    is_default_api_checkpoint: bool
    mtime_iso: str = ""
    selected: bool = False
    selected_reason: str = ""

    @property
    def name(self) -> str:
        return self.path.name


@dataclass(frozen=True)
class SunlightPrediction:
    image_path: Path
    sunlight_real_score: float
    sunlight_fraud_score: float
    map_stats: dict[str, float]
    runtime_ms: float
    checkpoint_name: str
    checkpoint_type: str
    checkpoint_path: Path
    raw_output_shape: tuple[int, ...]
    device: str

    def to_score_row(self) -> dict[str, Any]:
        return {
            "sunlight_real_score": self.sunlight_real_score,
            "sunlight_fraud_score": self.sunlight_fraud_score,
            "runtime_ms": self.runtime_ms,
            "checkpoint_name": self.checkpoint_name,
            "checkpoint_type": self.checkpoint_type,
            "checkpoint_path": str(self.checkpoint_path),
            "model_output_shape": str(self.raw_output_shape),
            "score_direction": "higher_sunlight_fraud_score_means_more_fraudulent",
            "error_flag": False,
            "error_message": "",
            **self.map_stats,
        }


def infer_checkpoint_type(path: Path) -> str:
    name = path.name.lower()
    if "backbone" in name:
        return "backbone"
    if "localization" in name:
        return "localization"
    if "detection" in name:
        return "detection"
    if "re-mtkd" in name or "remtkd" in name:
        return "general_ifdl"
    return "unknown"


def discover_checkpoints(checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR) -> list[CheckpointInfo]:
    root = Path(checkpoint_dir)
    if not root.exists():
        return []
    checkpoints = []
    for path in sorted(root.glob("*.pt"), key=lambda item: item.name.lower()):
        stat = path.stat()
        checkpoints.append(
            CheckpointInfo(
                path=path,
                size_bytes=stat.st_size,
                candidate_type=infer_checkpoint_type(path),
                is_default_api_checkpoint=path.name == DEFAULT_API_CHECKPOINT_NAME,
                mtime_iso=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
            )
        )
    return checkpoints


def select_checkpoint(
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
    checkpoint_path: str | Path | None = None,
) -> CheckpointInfo:
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Requested Sunlight checkpoint does not exist: {path}")
        stat = path.stat()
        return CheckpointInfo(
            path=path,
            size_bytes=stat.st_size,
            candidate_type=infer_checkpoint_type(path),
            is_default_api_checkpoint=path.name == DEFAULT_API_CHECKPOINT_NAME,
            mtime_iso=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
            selected=True,
            selected_reason="explicit_cli_checkpoint",
        )

    checkpoints = discover_checkpoints(checkpoint_dir)
    if not checkpoints:
        raise FileNotFoundError(f"No .pt checkpoints found in {checkpoint_dir}")

    by_name = {info.name: info for info in checkpoints}
    for preferred_name in PREFERRED_CHECKPOINT_NAMES:
        info = by_name.get(preferred_name)
        if info is not None and info.candidate_type != "backbone":
            reason = "external_main_default" if preferred_name == DEFAULT_API_CHECKPOINT_NAME else "preferred_available_checkpoint"
            return CheckpointInfo(
                path=info.path,
                size_bytes=info.size_bytes,
                candidate_type=info.candidate_type,
                is_default_api_checkpoint=info.is_default_api_checkpoint,
                mtime_iso=info.mtime_iso,
                selected=True,
                selected_reason=reason,
            )

    for info in checkpoints:
        if info.candidate_type != "backbone":
            return CheckpointInfo(
                path=info.path,
                size_bytes=info.size_bytes,
                candidate_type=info.candidate_type,
                is_default_api_checkpoint=info.is_default_api_checkpoint,
                mtime_iso=info.mtime_iso,
                selected=True,
                selected_reason="first_non_backbone_checkpoint",
            )
    raise RuntimeError(f"Only backbone checkpoints were found in {checkpoint_dir}; no full CueNet scorer checkpoint is available.")


def mark_selected_checkpoint(infos: list[CheckpointInfo], selected: CheckpointInfo) -> list[CheckpointInfo]:
    marked = []
    for info in infos:
        marked.append(
            CheckpointInfo(
                path=info.path,
                size_bytes=info.size_bytes,
                candidate_type=info.candidate_type,
                is_default_api_checkpoint=info.is_default_api_checkpoint,
                mtime_iso=info.mtime_iso,
                selected=info.path.resolve() == selected.path.resolve(),
                selected_reason=selected.selected_reason if info.path.resolve() == selected.path.resolve() else "",
            )
        )
    return marked


def checkpoint_table_rows(infos: list[CheckpointInfo]) -> list[dict[str, Any]]:
    return [
        {
            "checkpoint_filename": info.name,
            "size_bytes": info.size_bytes,
            "size_gb": info.size_bytes / (1024**3),
            "mtime": info.mtime_iso,
            "candidate_type": info.candidate_type,
            "is_default_api_checkpoint": info.is_default_api_checkpoint,
            "selected": info.selected,
            "selected_reason": info.selected_reason,
        }
        for info in infos
    ]


def preprocess_image_array(image: np.ndarray) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return transform(image)


def _top_fraction_mean(values: np.ndarray, fraction: float) -> float:
    flat = values.reshape(-1).astype(float)
    if flat.size == 0:
        return math.nan
    k = max(1, int(math.ceil(flat.size * fraction)))
    threshold_index = flat.size - k
    top_values = np.partition(flat, threshold_index)[threshold_index:]
    return float(np.mean(top_values))


def _clean_probability_map(forged_probability_map: np.ndarray) -> tuple[np.ndarray, bool, bool]:
    values = np.asarray(forged_probability_map, dtype=float)
    if values.ndim != 2:
        values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2D forged probability map after squeeze; got shape {values.shape}.")
    if values.size == 0:
        raise ValueError("Forged probability map is empty.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Forged probability map contains NaN or inf.")
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    probability_like = -1e-4 <= min_value <= 1.0 + 1e-4 and -1e-4 <= max_value <= 1.0 + 1e-4
    sigmoid_applied = False
    if not probability_like:
        values = 1.0 / (1.0 + np.exp(-np.clip(values, -50.0, 50.0)))
        sigmoid_applied = True
    return np.clip(values.astype(np.float32), 0.0, 1.0), probability_like, sigmoid_applied


def _entropy(values: np.ndarray, bins: int = 64) -> float:
    counts, _ = np.histogram(values.reshape(-1), bins=bins, range=(0.0, 1.0), density=False)
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probs = counts.astype(float) / total
    probs = probs[probs > 0]
    return float(-(probs * np.log2(probs)).sum())


def _region_slices(height: int, width: int) -> dict[str, tuple[slice, slice]]:
    h1, h2 = height // 3, (2 * height) // 3
    w1, w2 = width // 3, (2 * width) // 3
    return {
        "full": (slice(0, height), slice(0, width)),
        "top_band": (slice(0, h1), slice(0, width)),
        "middle_band": (slice(h1, h2), slice(0, width)),
        "bottom_band": (slice(h2, height), slice(0, width)),
        "left_third": (slice(0, height), slice(0, w1)),
        "center_third": (slice(0, height), slice(w1, w2)),
        "right_third": (slice(0, height), slice(w2, width)),
        "upper_left": (slice(0, h1), slice(0, w1)),
        "upper_center": (slice(0, h1), slice(w1, w2)),
        "upper_right": (slice(0, h1), slice(w2, width)),
        "middle_left": (slice(h1, h2), slice(0, w1)),
        "middle_center": (slice(h1, h2), slice(w1, w2)),
        "middle_right": (slice(h1, h2), slice(w2, width)),
        "lower_left": (slice(h2, height), slice(0, w1)),
        "lower_center": (slice(h2, height), slice(w1, w2)),
        "lower_right": (slice(h2, height), slice(w2, width)),
    }


def compute_region_stats(values: np.ndarray) -> dict[str, float]:
    height, width = values.shape
    rows: dict[str, float] = {}
    for region, (ys, xs) in _region_slices(height, width).items():
        patch = values[ys, xs]
        if patch.size == 0:
            rows[f"{region}_mean"] = 0.0
            rows[f"{region}_p99"] = 0.0
            rows[f"{region}_top1pct_mean"] = 0.0
            rows[f"{region}_area_gt_0p5"] = 0.0
            continue
        rows[f"{region}_mean"] = float(np.mean(patch))
        rows[f"{region}_p99"] = float(np.quantile(patch, 0.99))
        rows[f"{region}_top1pct_mean"] = _top_fraction_mean(patch, 0.01)
        rows[f"{region}_area_gt_0p5"] = float(np.mean(patch > 0.5))
    return rows


def compute_connected_component_stats(values: np.ndarray) -> dict[str, float]:
    rows: dict[str, float] = {}
    total_area = float(values.size)
    for threshold in CC_THRESHOLDS:
        suffix = str(threshold).replace(".", "p")
        defaults = {
            f"cc_count_gt_{suffix}": 0.0,
            f"cc_largest_area_ratio_gt_{suffix}": 0.0,
            f"cc_largest_mean_score_gt_{suffix}": 0.0,
            f"cc_largest_max_score_gt_{suffix}": 0.0,
            f"cc_top3_area_ratio_gt_{suffix}": 0.0,
            f"cc_largest_bbox_area_ratio_gt_{suffix}": 0.0,
            f"cc_largest_bbox_aspect_ratio_gt_{suffix}": 0.0,
        }
        mask = values > threshold
        if not np.any(mask) or ndimage is None:
            rows.update(defaults)
            continue
        labeled, count = ndimage.label(mask)
        if count <= 0:
            rows.update(defaults)
            continue
        component_ids = np.arange(1, count + 1)
        areas = ndimage.sum(mask.astype(np.float32), labeled, component_ids).astype(float)
        order = np.argsort(areas)[::-1]
        largest_id = int(component_ids[order[0]])
        largest_mask = labeled == largest_id
        ys, xs = np.where(largest_mask)
        bbox_area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)) if ys.size else 0.0
        bbox_aspect = float((xs.max() - xs.min() + 1) / max(1, ys.max() - ys.min() + 1)) if ys.size else 0.0
        rows.update(
            {
                f"cc_count_gt_{suffix}": float(count),
                f"cc_largest_area_ratio_gt_{suffix}": float(areas[order[0]] / total_area),
                f"cc_largest_mean_score_gt_{suffix}": float(np.mean(values[largest_mask])),
                f"cc_largest_max_score_gt_{suffix}": float(np.max(values[largest_mask])),
                f"cc_top3_area_ratio_gt_{suffix}": float(np.sum(areas[order[:3]]) / total_area),
                f"cc_largest_bbox_area_ratio_gt_{suffix}": float(bbox_area / total_area),
                f"cc_largest_bbox_aspect_ratio_gt_{suffix}": bbox_aspect,
            }
        )
    return rows


def compute_fraud_map_stats(forged_probability_map: np.ndarray) -> dict[str, float]:
    values, probability_like, sigmoid_applied = _clean_probability_map(forged_probability_map)
    flat = values.reshape(-1)
    return {
        "map_min": float(np.min(values)),
        "map_mean": float(np.mean(values)),
        "map_std": float(np.std(values)),
        "map_max": float(np.max(values)),
        "map_p50": float(np.quantile(flat, 0.50)),
        "map_p90": float(np.quantile(flat, 0.90)),
        "map_p95": float(np.quantile(flat, 0.95)),
        "map_p99": float(np.quantile(flat, 0.99)),
        "map_p995": float(np.quantile(flat, 0.995)),
        "map_p999": float(np.quantile(flat, 0.999)),
        "map_top0p1pct_mean": _top_fraction_mean(values, 0.001),
        "map_top1pct_mean": _top_fraction_mean(values, 0.01),
        "map_top5pct_mean": _top_fraction_mean(values, 0.05),
        "map_area_gt_0p1": float(np.mean(values > 0.1)),
        "map_area_gt_0p3": float(np.mean(values > 0.3)),
        "map_area_gt_0p5": float(np.mean(values > 0.5)),
        "map_area_gt_0p7": float(np.mean(values > 0.7)),
        "map_area_gt_0p9": float(np.mean(values > 0.9)),
        "map_entropy": _entropy(values),
        "map_probability_like": float(probability_like),
        "map_sigmoid_applied": float(sigmoid_applied),
        **compute_connected_component_stats(values),
        **compute_region_stats(values),
    }


def real_score_from_forged_map(forged_probability_map: np.ndarray) -> float:
    stats = compute_fraud_map_stats(forged_probability_map)
    real_score = 1.0 - stats["map_max"]
    return float(np.clip(real_score, 0.0, 1.0))


def fraud_score_from_real_score(real_score: float) -> float:
    if not np.isfinite(real_score):
        raise ValueError("Sunlight real score must be finite.")
    return float(np.clip(1.0 - float(real_score), 0.0, 1.0))


def _normalise_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if state_dict and all(key.startswith("module.") for key in state_dict):
        return {key.removeprefix("module."): value for key, value in state_dict.items()}
    return state_dict


def _extract_model_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict) and value and all(hasattr(tensor, "shape") for tensor in value.values()):
                return _normalise_state_dict_keys(value)
    if isinstance(checkpoint, dict) and checkpoint and all(hasattr(tensor, "shape") for tensor in checkpoint.values()):
        return _normalise_state_dict_keys(checkpoint)
    raise ValueError("Could not find a model state dict in the Sunlight checkpoint.")


def _torch_load_checkpoint(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        # Sunlight checkpoints include NumPy scalar metadata that PyTorch's
        # restricted loader rejects. These are trusted local checkpoint files
        # already placed in the external repository for this experiment.
        return torch.load(path, map_location="cpu", weights_only=False)


def _add_external_src_to_path(external_repo: str | Path) -> Path:
    src_dir = Path(external_repo) / "CueNet-docker" / "src"
    if not src_dir.exists():
        raise FileNotFoundError(f"Sunlight CueNet source directory does not exist: {src_dir}")
    src_text = str(src_dir.resolve())
    if src_text not in sys.path:
        sys.path.insert(0, src_text)
    return src_dir


def load_cuenet_model(
    checkpoint_path: str | Path,
    *,
    external_repo: str | Path = DEFAULT_EXTERNAL_REPO,
    device: str | torch.device | None = None,
) -> nn.Module:
    _add_external_src_to_path(external_repo)
    from Cue_Net.model.CueNet import CueNet

    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = CueNet(backbone="backbone", num_classes=1, pretrained=False).to(resolved_device)
    # The external backbone only swaps this classifier head when pretrained=True,
    # but pretrained=True also tries to read a hardcoded /app checkpoint path.
    # The head is not used by CueNet.forward, yet its shape must match the full
    # Sunlight checkpoint for strict loading.
    if hasattr(model, "backbone") and hasattr(model.backbone, "head") and hasattr(model.backbone, "dims"):
        model.backbone.head = nn.Linear(model.backbone.dims[-1], 1).to(resolved_device)
    checkpoint = _torch_load_checkpoint(Path(checkpoint_path))
    state_dict = _extract_model_state(checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


class SunlightCueNetScorer:
    """Direct local Sunlight/CueNet scorer.

    This bypasses the external FastAPI layer and does not write masks or images.
    """

    def __init__(
        self,
        *,
        external_repo: str | Path = DEFAULT_EXTERNAL_REPO,
        checkpoint_path: str | Path | None = None,
        checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
        device: str | torch.device | None = None,
    ) -> None:
        self.external_repo = Path(external_repo)
        self.checkpoint_info = select_checkpoint(checkpoint_dir, checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = load_cuenet_model(self.checkpoint_info.path, external_repo=self.external_repo, device=self.device)

    def _forward_map(self, image_tensor: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            batch = image_tensor.unsqueeze(0).to(self.device)
            outputs = self.model(batch)
            if not isinstance(outputs, (tuple, list)) or len(outputs) == 0:
                raise RuntimeError(f"Unexpected CueNet output type: {type(outputs)}")
            return outputs[0]

    def predict_array(self, image: np.ndarray, *, image_path: str | Path = "") -> SunlightPrediction:
        started = time.perf_counter()
        image_tensor = preprocess_image_array(image)
        pred = self._forward_map(image_tensor)
        raw_shape = tuple(int(dim) for dim in pred.shape)
        forged_map = pred.detach().cpu().numpy().squeeze()
        map_stats = compute_fraud_map_stats(forged_map)
        real_score = float(np.clip(1.0 - map_stats["map_max"], 0.0, 1.0))
        fraud_score = fraud_score_from_real_score(real_score)
        runtime_ms = (time.perf_counter() - started) * 1000.0
        return SunlightPrediction(
            image_path=Path(image_path),
            sunlight_real_score=real_score,
            sunlight_fraud_score=fraud_score,
            map_stats=map_stats,
            runtime_ms=runtime_ms,
            checkpoint_name=self.checkpoint_info.name,
            checkpoint_type=self.checkpoint_info.candidate_type,
            checkpoint_path=self.checkpoint_info.path,
            raw_output_shape=raw_shape,
            device=str(self.device),
        )

    def predict_path(self, image_path: str | Path) -> SunlightPrediction:
        path = Path(image_path)
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"))
        return self.predict_array(rgb, image_path=path)


def score_direction_summary() -> str:
    return (
        "External Sunlight/CueNet API score is real/bonafide: model.py computes "
        "1.0 - max(forged_probability_map). FREUID stores sunlight_fraud_score "
        "as 1.0 - sunlight_real_score, so higher means more fraudulent."
    )
