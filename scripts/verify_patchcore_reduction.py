#!/usr/bin/env python
"""Verify lossless text/code memory reduction against frozen public artifacts.

The report contains aggregate statistics only. No competition IDs, feature
vectors, or per-row scores are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from freuid.anomaly.patchcore_categories import CATEGORY_TO_INDEX, assign_patch_categories


TEXT_COLUMN = "text_like_top5_distance"
CODE_COLUMN = "code_like_top5_distance"
FROZEN_FEATURE_DIR = Path("outputs/anomaly/E024A_vanilla_patchcore_e005d_features")
FROZEN_MEMORY_DIR = Path("outputs/anomaly/E024B_generalized_patchcore_e005d_features")
FROZEN_SCORE_DIR = Path("outputs/predictions/E024C_text_code_only_patchcore")
FROZEN_RANK_FILE = FROZEN_SCORE_DIR / "public_text_code_patchcore_ranks.csv"
FROZEN_FINAL_FILE = FROZEN_SCORE_DIR / "E024C_text_code_patchcore_public_predictions.csv"
FROZEN_ANCHOR_FILE = Path(
    "outputs/predictions/E017_tta_probe/E002_original_E005d_tta_center_crop_0p95_public_predictions.csv"
)


class ReductionParityError(RuntimeError):
    """Raised when source/reduced memories or frozen artifacts are incompatible."""


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_torch(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_npz(path: Path, max_rows: int | None = None) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise ReductionParityError(f"Required patch cache is missing: {path}")
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    required = {"ids", "patch_features", "patch_indices", "patch_grid_shape"}
    missing = required - set(payload)
    if missing:
        raise ReductionParityError(f"Patch cache {path} is missing fields: {sorted(missing)}")
    if max_rows is not None:
        if max_rows <= 0:
            raise ReductionParityError("max_rows must be positive")
        original_row_count = len(payload["ids"])
        row_count = min(int(max_rows), original_row_count)
        for name, value in list(payload.items()):
            if isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == original_row_count:
                payload[name] = value[:row_count]
    return payload


def rank01(values: np.ndarray) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=np.float64))
    if len(series) <= 1:
        return np.zeros(len(series), dtype=np.float64)
    return ((series.rank(method="average") - 1.0) / (len(series) - 1.0)).to_numpy(dtype=np.float64)


def difference_stats(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ReductionParityError(f"Cannot compare arrays shaped {a.shape} and {b.shape}")
    absolute = np.abs(a - b)
    return {
        "rows": int(a.size),
        "max_absolute_difference": float(np.max(absolute)),
        "mean_absolute_difference": float(np.mean(absolute)),
        "p50_absolute_difference": float(np.quantile(absolute, 0.50)),
        "p95_absolute_difference": float(np.quantile(absolute, 0.95)),
        "p99_absolute_difference": float(np.quantile(absolute, 0.99)),
        "differing_rows": int(np.count_nonzero(absolute > 0.0)),
        "differing_rows_above_1e_6": int(np.count_nonzero(absolute > 1e-6)),
        "differing_rows_above_1e_5": int(np.count_nonzero(absolute > 1e-5)),
        "exact_equal": bool(np.array_equal(a, b)),
    }


def tie_stats(values: np.ndarray) -> dict[str, int]:
    _unique, counts = np.unique(np.asarray(values, dtype=np.float64), return_counts=True)
    tied = counts[counts > 1]
    return {
        "tie_groups": int(len(tied)),
        "rows_in_ties": int(tied.sum()) if len(tied) else 0,
        "maximum_tie_size": int(tied.max()) if len(tied) else 1,
    }


def _memory_tensors(payload: Any, path: Path) -> tuple[dict[str, torch.Tensor], Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        raise ReductionParityError(f"Memory payload is not a mapping: {path}")
    memories = payload.get("category_memory")
    metadata = payload.get("metadata")
    if not isinstance(memories, Mapping) or not isinstance(metadata, Mapping):
        raise ReductionParityError(f"Memory payload lacks category_memory/metadata: {path}")
    selected: dict[str, torch.Tensor] = {}
    for category in ("text_like", "code_like"):
        tensor = memories.get(category)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape[0] == 0:
            raise ReductionParityError(f"Memory {path} has invalid {category} tensor")
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ReductionParityError(f"Memory {path} {category} must be finite float32")
        selected[category] = tensor.detach().cpu().contiguous()
    return selected, metadata


def _top_fraction_mean(distances: torch.Tensor, fraction: float = 0.05) -> float:
    if distances.ndim != 1 or distances.numel() == 0:
        raise ReductionParityError("Category distance vector is empty")
    count = max(1, int(math.ceil(distances.numel() * fraction)))
    return float(torch.topk(distances, k=count, largest=True, sorted=False).values.mean().item())


def score_text_code_cache(
    cache: Mapping[str, np.ndarray],
    memories: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    features = np.asarray(cache["patch_features"], dtype=np.float32)
    patch_indices = np.asarray(cache["patch_indices"], dtype=np.int64)
    grid_shapes = np.asarray(cache["patch_grid_shape"], dtype=np.int64)
    visual_stats = np.asarray(cache["patch_visual_stats"], dtype=np.float32) if "patch_visual_stats" in cache else None
    if features.ndim != 3 or patch_indices.shape != features.shape[:2]:
        raise ReductionParityError("Patch cache tensor shapes are inconsistent")
    categories = assign_patch_categories(
        patch_indices,
        grid_shapes,
        patch_visual_stats=visual_stats,
    )
    normalized_memories = {
        name: torch.nn.functional.normalize(tensor.to(device), p=2, dim=1, eps=1e-12)
        for name, tensor in memories.items()
    }
    output = {
        "text_like": np.empty(len(features), dtype=np.float32),
        "code_like": np.empty(len(features), dtype=np.float32),
    }
    with torch.inference_mode():
        for row_index in range(len(features)):
            patch_tensor = torch.as_tensor(features[row_index], dtype=torch.float32, device=device)
            patch_tensor = torch.nn.functional.normalize(patch_tensor, p=2, dim=1, eps=1e-12)
            for category in ("text_like", "code_like"):
                mask = categories[row_index] == CATEGORY_TO_INDEX[category]
                if not np.any(mask):
                    raise ReductionParityError(f"Row {row_index} has no {category} patches")
                selected = patch_tensor[torch.as_tensor(mask, dtype=torch.bool, device=device)]
                distances = 1.0 - torch.max(selected @ normalized_memories[category].T, dim=1).values
                output[category][row_index] = _top_fraction_mean(distances)
    return output


def _aligned_column(path: Path, ids: Sequence[str], column: str) -> np.ndarray:
    if not path.is_file():
        raise ReductionParityError(f"Frozen reference is missing: {path}")
    frame = pd.read_csv(path, dtype={"id": str})
    if "id" not in frame or column not in frame:
        raise ReductionParityError(f"Frozen reference {path} lacks id/{column}")
    if frame["id"].duplicated().any():
        raise ReductionParityError(f"Frozen reference {path} has duplicate IDs")
    indexed = frame.set_index("id")
    id_list = [str(image_id) for image_id in ids]
    missing = sorted(set(id_list) - set(indexed.index))
    if missing:
        raise ReductionParityError(f"Frozen reference {path} is missing {len(missing)} cache IDs")
    values = indexed.loc[id_list, column].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ReductionParityError(f"Frozen reference {path} contains non-finite {column}")
    return values


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# E024C Text/Code Memory Reduction Parity",
        "",
        f"- verdict: `{report['verdict']}`",
        f"- compared folds: `{report['folds']}`",
        f"- complete public cohort: `{report['complete_public_cohort']}`",
        f"- tolerance: `{report['tolerance']}`",
        "- report contains aggregate statistics only; no competition IDs or per-row scores.",
        "",
        "## Fold Results",
        "",
        "| fold | rows | tensor_equal | raw max diff | rank max diff | frozen raw max diff | frozen rank max diff |",
        "| ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for fold in report["fold_results"]:
        lines.append(
            "| {fold} | {rows} | {tensor_equal} | {raw} | {rank} | {frozen_raw} | {frozen_rank} |".format(
                fold=fold["fold"],
                rows=fold["rows"],
                tensor_equal=fold["source_reduced_tensor_equal"],
                raw=fold["max_full_vs_reduced"]["max_absolute_difference"],
                rank=fold["rank_full_vs_reduced"]["max_absolute_difference"],
                frozen_raw=fold["max_full_vs_frozen"]["max_absolute_difference"],
                frozen_rank=fold["rank_full_vs_frozen"]["max_absolute_difference"],
            )
        )
    if report.get("allfold") is not None:
        allfold = report["allfold"]
        lines.extend(
            [
                "",
                "## All-Fold Result",
                "",
                f"- correction-rank max absolute difference: `{allfold['mean_rank_vs_frozen']['max_absolute_difference']}`",
                f"- final E024C max absolute difference: `{allfold['final_score_vs_frozen']['max_absolute_difference']}`",
                f"- final exact rank equality: `{allfold['final_rank_equality']}`",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_reduction(
    *,
    root: Path,
    assets_dir: Path,
    folds: Sequence[int],
    device: str,
    tolerance: float,
    max_rows: int | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    assets_dir = Path(assets_dir).resolve()
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise ReductionParityError("CUDA was requested but is unavailable")
    if tolerance < 0.0:
        raise ReductionParityError("tolerance must be non-negative")
    normalized_folds = sorted({int(fold) for fold in folds})
    if not normalized_folds or any(fold not in range(5) for fold in normalized_folds):
        raise ReductionParityError("folds must be a non-empty subset of 0..4")

    fold_results: list[dict[str, Any]] = []
    rank_frames: list[pd.DataFrame] = []
    for fold in normalized_folds:
        cache_path = root / FROZEN_FEATURE_DIR / f"fold{fold}_public_patch_features.npz"
        original_path = root / FROZEN_MEMORY_DIR / f"fold{fold}_category_memory_bank.pt"
        reduced_path = assets_dir / "memories" / f"fold{fold}_text_code.pt"
        frozen_score_path = root / FROZEN_SCORE_DIR / f"fold{fold}_public_generalized_patchcore_scores.csv"
        cache = load_npz(cache_path, max_rows=max_rows)
        ids = np.asarray(cache["ids"]).astype(str)
        if len(set(ids)) != len(ids):
            raise ReductionParityError(f"Fold {fold} public cache has duplicate IDs")
        original, original_metadata = _memory_tensors(load_torch(original_path), original_path)
        reduced, reduced_metadata = _memory_tensors(load_torch(reduced_path), reduced_path)
        tensor_equal = all(
            original[name].shape == reduced[name].shape
            and original[name].dtype == reduced[name].dtype
            and torch.equal(original[name], reduced[name])
            for name in ("text_like", "code_like")
        )
        if int(original_metadata.get("fold", -1)) != fold or int(reduced_metadata.get("fold", -1)) != fold:
            raise ReductionParityError(f"Fold {fold} memory metadata mismatch")

        original_scores = score_text_code_cache(cache, original, device=torch_device)
        reduced_scores = score_text_code_cache(cache, reduced, device=torch_device)
        original_max = np.maximum(original_scores["text_like"], original_scores["code_like"])
        reduced_max = np.maximum(reduced_scores["text_like"], reduced_scores["code_like"])
        original_rank = rank01(original_max)
        reduced_rank = rank01(reduced_max)
        frozen_text = _aligned_column(frozen_score_path, ids, TEXT_COLUMN)
        frozen_code = _aligned_column(frozen_score_path, ids, CODE_COLUMN)
        frozen_max = np.maximum(frozen_text, frozen_code)
        frozen_rank = rank01(frozen_max)
        if max_rows is None:
            rank_path = root / FROZEN_RANK_FILE
            frozen_recorded_rank = _aligned_column(rank_path, ids, f"text_code_rank_fold{fold}")
        else:
            frozen_recorded_rank = frozen_rank

        result = {
            "fold": fold,
            "rows": int(len(ids)),
            "source_memory_sha256": sha256_file(original_path),
            "reduced_memory_sha256": sha256_file(reduced_path),
            "source_reduced_tensor_equal": tensor_equal,
            "text_full_vs_reduced": difference_stats(original_scores["text_like"], reduced_scores["text_like"]),
            "code_full_vs_reduced": difference_stats(original_scores["code_like"], reduced_scores["code_like"]),
            "max_full_vs_reduced": difference_stats(original_max, reduced_max),
            "rank_full_vs_reduced": difference_stats(original_rank, reduced_rank),
            "text_full_vs_frozen": difference_stats(original_scores["text_like"], frozen_text),
            "code_full_vs_frozen": difference_stats(original_scores["code_like"], frozen_code),
            "max_full_vs_frozen": difference_stats(original_max, frozen_max),
            "rank_full_vs_frozen": difference_stats(original_rank, frozen_recorded_rank),
            "tie_statistics": tie_stats(original_max),
            "rank_exact_equal_reduced": bool(np.array_equal(original_rank, reduced_rank)),
            "rank_exact_equal_frozen": bool(np.array_equal(original_rank, frozen_recorded_rank)),
        }
        result["passed"] = bool(
            tensor_equal
            and result["text_full_vs_reduced"]["max_absolute_difference"] <= tolerance
            and result["code_full_vs_reduced"]["max_absolute_difference"] <= tolerance
            and result["rank_full_vs_reduced"]["max_absolute_difference"] <= tolerance
            and result["text_full_vs_frozen"]["max_absolute_difference"] <= tolerance
            and result["code_full_vs_frozen"]["max_absolute_difference"] <= tolerance
            and result["rank_full_vs_frozen"]["max_absolute_difference"] <= tolerance
        )
        fold_results.append(result)
        rank_frames.append(pd.DataFrame({"id": ids, f"rank_fold{fold}": original_rank}))

    complete = normalized_folds == [0, 1, 2, 3, 4] and max_rows is None
    allfold: dict[str, Any] | None = None
    if complete:
        ranks = rank_frames[0]
        for frame in rank_frames[1:]:
            ranks = ranks.merge(frame, on="id", how="inner", validate="one_to_one")
        if len(ranks) != fold_results[0]["rows"]:
            raise ReductionParityError("Fold public cache ID populations differ")
        rank_columns = [f"rank_fold{fold}" for fold in range(5)]
        mean_rank = ranks[rank_columns].mean(axis=1).to_numpy(dtype=np.float64)
        ids = ranks["id"].astype(str).to_numpy()
        frozen_mean_rank = _aligned_column(root / FROZEN_RANK_FILE, ids, "e024c_text_code_rank")
        anchor = _aligned_column(root / FROZEN_ANCHOR_FILE, ids, "score")
        final = 0.95 * anchor + 0.05 * mean_rank
        frozen_final = _aligned_column(root / FROZEN_FINAL_FILE, ids, "score")
        final_rank = rank01(final)
        frozen_final_rank = rank01(frozen_final)
        allfold = {
            "rows": int(len(ids)),
            "mean_rank_vs_frozen": difference_stats(mean_rank, frozen_mean_rank),
            "final_score_vs_frozen": difference_stats(final, frozen_final),
            "final_rank_difference": difference_stats(final_rank, frozen_final_rank),
            "final_rank_equality": bool(np.array_equal(final_rank, frozen_final_rank)),
            "frozen_rank_file_sha256": sha256_file(root / FROZEN_RANK_FILE),
            "frozen_final_file_sha256": sha256_file(root / FROZEN_FINAL_FILE),
        }
        allfold["passed"] = bool(
            allfold["mean_rank_vs_frozen"]["max_absolute_difference"] <= tolerance
            and allfold["final_score_vs_frozen"]["max_absolute_difference"] <= tolerance
            and allfold["final_rank_equality"]
        )

    passed = all(result["passed"] for result in fold_results) and (allfold is None or bool(allfold["passed"]))
    return {
        "schema_version": 1,
        "gate": "lossless_text_code_memory_reduction_public_parity",
        "verdict": "pass" if passed else "fail",
        "tolerance": float(tolerance),
        "folds": normalized_folds,
        "complete_public_cohort": complete,
        "max_rows": max_rows,
        "device": str(torch_device),
        "contains_competition_ids": False,
        "contains_per_row_scores": False,
        "fold_results": fold_results,
        "allfold": allfold,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "assets")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--max-rows", type=int, default=None, help="Smoke-only row cap; skips complete-cohort final parity.")
    parser.add_argument("--json", type=Path, default=None, help="Optional aggregate-only JSON report path.")
    parser.add_argument("--markdown", type=Path, default=None, help="Optional aggregate-only Markdown report path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = verify_reduction(
        root=args.root,
        assets_dir=args.assets_dir,
        folds=args.folds,
        device=args.device,
        tolerance=float(args.tolerance),
        max_rows=args.max_rows,
    )
    if args.json is not None:
        _atomic_json(Path(args.json), report)
    if args.markdown is not None:
        _write_markdown(Path(args.markdown), report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if report["verdict"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
