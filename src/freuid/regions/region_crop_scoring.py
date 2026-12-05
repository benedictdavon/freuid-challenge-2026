from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from freuid.embeddings.e005d_embeddings import default_e005d_checkpoint_path, load_e005d_fold_config
from freuid.fields.field_features import Box
from freuid.pipeline import build_model, build_transforms, resolve_image_path, transform_config


SCORED_REGION_NAMES = [
    "document_crop",
    "top_border",
    "bottom_border",
    "left_border",
    "right_border",
    "top_left_corner",
    "top_right_corner",
    "bottom_left_corner",
    "bottom_right_corner",
    "center_texture_patch",
    "inner_document_without_border",
]


@dataclass(frozen=True)
class CropScoreRun:
    aggregate: pd.DataFrame
    detail: pd.DataFrame
    seconds: float


class RegionCropDataset(Dataset):
    def __init__(self, region_frame: pd.DataFrame, data_root: Path, transform: Any) -> None:
        self.frame = region_frame.reset_index(drop=True).copy()
        self.data_root = data_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        path = resolve_image_path(self.data_root, str(row["image_path"]))
        box = Box(float(row["region_box_x1"]), float(row["region_box_y1"]), float(row["region_box_x2"]), float(row["region_box_y2"]))
        started = time.time()
        error = ""
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                crop = rgb.crop((int(round(box.x1)), int(round(box.y1)), int(round(box.x2)), int(round(box.y2))))
                tensor = self.transform(crop)
        except Exception as exc:
            tensor = self.transform(Image.new("RGB", (8, 8), (255, 255, 255)))
            error = str(exc)[:300]
        return {
            "image": tensor,
            "id": str(row["id"]),
            "region_name": str(row["region_name"]),
            "runtime_ms": float((time.time() - started) * 1000.0),
            "error_message": error,
        }


def load_frozen_e005d_model(config: dict[str, Any], checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    model, _deviations, _metadata = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def score_region_crops(
    *,
    fold: int,
    region_boxes: pd.DataFrame,
    batch_size: int = 64,
    num_workers: int = 0,
    device: torch.device | None = None,
    checkpoint_path: Path | None = None,
    config: dict[str, Any] | None = None,
) -> CropScoreRun:
    started = time.time()
    config = config or load_e005d_fold_config(fold)
    checkpoint_path = checkpoint_path or default_e005d_checkpoint_path(fold)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, eval_tf = build_transforms(int(config["model"]["image_size"]), transform_config(config))
    rows = region_boxes.loc[region_boxes["region_name"].isin(SCORED_REGION_NAMES)].copy()
    rows = rows.sort_values(["id", "region_name"]).reset_index(drop=True)
    dataset = RegionCropDataset(rows, Path(config["data"]["root"]), eval_tf)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda")
    model = load_frozen_e005d_model(config, checkpoint_path, device)

    scores: list[np.ndarray] = []
    ids: list[str] = []
    names: list[str] = []
    runtimes: list[float] = []
    errors: list[str] = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(image).view(-1)
        scores.append(torch.sigmoid(logits).detach().float().cpu().numpy())
        ids.extend(str(value) for value in batch["id"])
        names.extend(str(value) for value in batch["region_name"])
        runtimes.extend(float(value) for value in batch["runtime_ms"])
        errors.extend(str(value) for value in batch["error_message"])

    scored = rows.copy()
    if len(scored) != len(ids):
        raise RuntimeError(f"Scored row mismatch: input={len(scored)} output={len(ids)}")
    scored["region_e005d_score"] = np.concatenate(scores, axis=0).astype(float)
    scored["region_runtime_ms"] = np.asarray(runtimes, dtype=float)
    scored["region_error_flag"] = [bool(message) for message in errors]
    scored["region_error_message"] = errors
    detail_cols = [
        "id",
        "fold",
        "label",
        "region_name",
        "region_box_x1",
        "region_box_y1",
        "region_box_x2",
        "region_box_y2",
        "region_e005d_score",
        "region_runtime_ms",
        "region_error_flag",
        "region_error_message",
    ]
    detail = scored[detail_cols].copy()
    aggregate = aggregate_region_scores(scored)
    return CropScoreRun(aggregate=aggregate, detail=detail, seconds=float(time.time() - started))


def aggregate_region_scores(scored: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    border = {"top_border", "bottom_border", "left_border", "right_border"}
    corner = {"top_left_corner", "top_right_corner", "bottom_left_corner", "bottom_right_corner"}
    for (image_id, fold), group in scored.groupby(["id", "fold"], sort=True):
        by_name = group.set_index("region_name")["region_e005d_score"].to_dict()
        border_scores = np.asarray([by_name[name] for name in border if name in by_name], dtype=float)
        corner_scores = np.asarray([by_name[name] for name in corner if name in by_name], dtype=float)
        all_scores = group["region_e005d_score"].to_numpy(dtype=float)
        first = group.iloc[0]
        rows.append(
            {
                "id": str(image_id),
                "fold": int(fold),
                "label": int(first["label"]),
                "doc_crop_score": float(by_name.get("document_crop", np.nan)),
                "inner_doc_score": float(by_name.get("inner_document_without_border", np.nan)),
                "border_score_max": float(np.max(border_scores)) if border_scores.size else np.nan,
                "border_score_mean": float(np.mean(border_scores)) if border_scores.size else np.nan,
                "border_score_std": float(np.std(border_scores)) if border_scores.size else np.nan,
                "corner_score_max": float(np.max(corner_scores)) if corner_scores.size else np.nan,
                "corner_score_mean": float(np.mean(corner_scores)) if corner_scores.size else np.nan,
                "corner_score_std": float(np.std(corner_scores)) if corner_scores.size else np.nan,
                "top_border_score": float(by_name.get("top_border", np.nan)),
                "bottom_border_score": float(by_name.get("bottom_border", np.nan)),
                "left_border_score": float(by_name.get("left_border", np.nan)),
                "right_border_score": float(by_name.get("right_border", np.nan)),
                "center_texture_score": float(by_name.get("center_texture_patch", np.nan)),
                "region_score_max": float(np.max(all_scores)) if all_scores.size else np.nan,
                "region_score_mean": float(np.mean(all_scores)) if all_scores.size else np.nan,
                "region_score_std": float(np.std(all_scores)) if all_scores.size else np.nan,
                "num_valid_regions": int(np.isfinite(all_scores).sum()),
                "document_fallback_used": bool(first.get("document_fallback_used", False)),
            }
        )
    out = pd.DataFrame(rows)
    score_cols = [col for col in out.columns if col.endswith("_score") or col.endswith("_max") or col.endswith("_mean") or col.endswith("_std")]
    for col in score_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out

