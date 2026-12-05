from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pandas as pd
import torch
from PIL import Image

from freuid.fields.detectors import FieldDetector, RegionProposal, build_default_detectors, dependency_inventory
from freuid.fields.field_features import box_area_ratio, box_aspect_ratio
from freuid.fields.region_selection import keep_valid_regions
from freuid.fields.sam_refinement import NoOpSamRefiner, Sam3HFBoxRefiner, SamBoxRefiner
from freuid.pipeline import resolve_image_path


EXPERIMENT = "E015_field_aware_detector_sam_crop_embedding_probe"
REPORT_DIR = Path("reports") / EXPERIMENT
FIELDS_DIR = Path("outputs") / "fields" / EXPERIMENT


def main() -> None:
    args = parse_args()
    report_dir = Path(args.report_dir)
    fields_dir = Path(args.fields_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    fields_dir.mkdir(parents=True, exist_ok=True)

    inventory = dependency_inventory()
    sam_checkpoint = Path(args.sam_checkpoint)
    write_setup_report(report_dir / "setup_report.md", inventory, sam_checkpoint=sam_checkpoint, sam_backend=args.sam_backend, sam3_model_id=args.sam3_model_id)
    if args.setup_only:
        return

    sample = build_smoke_sample(
        data_root=Path(args.data_root),
        train_csv=Path(args.train_csv),
        split_dir=Path(args.split_dir),
        folds=args.folds,
        rows_per_fold=args.rows_per_fold,
    )
    regions = run_smoke(
        sample,
        data_root=Path(args.data_root),
        sam_backend=args.sam_backend,
        sam_checkpoint=sam_checkpoint,
        sam_model_type=args.sam_model_type,
        sam3_model_id=args.sam3_model_id,
    )
    output_csv = fields_dir / "smoke_regions.csv"
    regions.to_csv(output_csv, index=False)
    write_smoke_report(report_dir / "smoke_test.md", regions, output_csv, sample)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Field-aware detector inventory and bounded smoke test.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--train-csv", default="data/train_labels.csv")
    parser.add_argument("--split-dir", default="outputs/splits")
    parser.add_argument("--report-dir", default=str(REPORT_DIR))
    parser.add_argument("--fields-dir", default=str(FIELDS_DIR))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 4])
    parser.add_argument("--rows-per-fold", type=int, default=10)
    parser.add_argument("--sam-checkpoint", default="model_weights/sam/sam_vit_l_0b3195.pth")
    parser.add_argument("--sam-model-type", default="vit_l")
    parser.add_argument("--sam-backend", choices=["vit_l", "sam3_hf", "none"], default="vit_l")
    parser.add_argument("--sam3-model-id", default="facebook/sam3")
    parser.add_argument("--setup-only", action="store_true")
    return parser.parse_args()


def write_setup_report(path: Path, inventory: Any, *, sam_checkpoint: Path, sam_backend: str, sam3_model_id: str) -> None:
    cuda_available = torch.cuda.is_available()
    device = "cuda" if cuda_available else "cpu"
    if cuda_available:
        device += f" ({torch.cuda.get_device_name(0)})"
    dep_lines = [f"- {name}: `{available}`" for name, available in inventory.dependencies.items()]
    fallback_lines = [f"- {note}" for note in inventory.fallback_notes] or ["- None."]
    text = [
        f"# {EXPERIMENT} Setup Report",
        "",
        "## Selected Components",
        f"- Available OCR/text detector: `{inventory.text_detector}`",
        f"- Available face detector: `{inventory.face_detector}`",
        f"- Available SAM implementation: `{inventory.sam_implementation}`",
        f"- Selected SAM backend: `{sam_backend}`",
        f"- SAM3 model id: `{sam3_model_id}`",
        f"- Device used: `{device}`",
        "",
        "## Dependencies",
        *dep_lines,
        "",
        "## Model Weights Paths/Sources",
        "- PaddleOCR weights: package-managed runtime cache; download may be attempted by PaddleOCR if not already cached.",
        "- Face detector weights: package-managed runtime cache; download may be attempted by RetinaFace if not already cached.",
        f"- SAM weights: `{sam_checkpoint}` exists=`{sam_checkpoint.exists()}`.",
        "",
        "## License/Rule Concerns",
        "- Runtime model downloads, if triggered by PaddleOCR/RetinaFace package caches, are shown in command output and should be logged.",
        "- No neural model training or fine-tuning was run.",
        "- No raw crops, masks, heatmaps, or images are exported by this phase.",
        "",
        "## Fallbacks Selected",
        *fallback_lines,
        "",
        "## Deferred Install Commands",
        "- None for this run; `paddleocr`, `paddlepaddle`, `segment-anything`, `retina-face`, and `tf-keras` are installed in `visionstream`.",
    ]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def build_smoke_sample(
    *,
    data_root: Path,
    train_csv: Path,
    split_dir: Path,
    folds: list[int],
    rows_per_fold: int,
) -> pd.DataFrame:
    metadata = pd.read_csv(train_csv, dtype={"id": str}).reset_index(drop=True)
    metadata["row_index"] = range(len(metadata))
    samples: list[pd.DataFrame] = []
    for fold in folds:
        split = pd.read_csv(split_dir / f"leave_one_type_out_fold{fold}.csv", dtype={"id": str})
        valid = split.loc[split["role"] == "valid", ["row_index", "fold_id"]].head(rows_per_fold).copy()
        merged = valid.merge(metadata, on="row_index", how="left", validate="one_to_one")
        merged["fold"] = int(fold)
        merged["resolved_image_path"] = merged["image_path"].map(lambda value: str(resolve_image_path(data_root, str(value))))
        samples.append(merged)
    return pd.concat(samples, ignore_index=True)


def run_smoke(
    sample: pd.DataFrame,
    *,
    data_root: Path,
    sam_backend: str,
    sam_checkpoint: Path,
    sam_model_type: str,
    sam3_model_id: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    refiner = build_refiner(sam_backend=sam_backend, sam_checkpoint=sam_checkpoint, sam_model_type=sam_model_type, sam3_model_id=sam3_model_id)
    detectors = build_default_detectors()
    records = sample.to_dict(orient="records")
    run_start = time.perf_counter()
    total = len(records)
    for index, record in enumerate(records, start=1):
        start = time.perf_counter()
        image_path = resolve_image_path(data_root, str(record["image_path"]))
        log_progress("image", image_path, index, total, run_start)
        try:
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
                width, height = rgb.size
                proposals = keep_valid_regions(
                    run_detectors_with_progress(rgb, detectors, image_path=image_path, index=index, total=total, run_start=run_start),
                    width=width,
                    height=height,
                    max_area_ratio=1.0,
                )
                if not proposals:
                    proposals = []
                for proposal in proposals:
                    if proposal.error_flag:
                        log_stage(
                            f"{proposal.detector_stage} reported {proposal.region_type} error",
                            image_path,
                            index,
                            total,
                            run_start,
                        )
                    else:
                        log_stage(
                            f"running {sam_label(sam_backend)} on {proposal.detector_stage}/{proposal.region_type}",
                            image_path,
                            index,
                            total,
                            run_start,
                        )
                    refinement = refiner.refine(rgb, proposal)
                    runtime_ms = (time.perf_counter() - start) * 1000.0
                    area_ratio = box_area_ratio(refinement.refined_box, width, height)
                    rows.append(
                        {
                            "id": str(record["id"]),
                            "fold": int(record["fold"]),
                            "label": int(record["label"]),
                            "image_path": str(image_path),
                            "width": int(width),
                            "height": int(height),
                            "detector_stage": proposal.detector_stage,
                            "region_type": proposal.region_type,
                            "box_x1": float(proposal.box.x1),
                            "box_y1": float(proposal.box.y1),
                            "box_x2": float(proposal.box.x2),
                            "box_y2": float(proposal.box.y2),
                            "box_confidence": float(proposal.confidence),
                            "sam_used": bool(refinement.sam_used),
                            "sam_success": bool(refinement.sam_success),
                            "refined_x1": float(refinement.refined_box.x1),
                            "refined_y1": float(refinement.refined_box.y1),
                            "refined_x2": float(refinement.refined_box.x2),
                            "refined_y2": float(refinement.refined_box.y2),
                            "mask_area_ratio": float(refinement.mask_area_ratio),
                            "region_area_ratio": float(area_ratio),
                            "region_aspect_ratio": float(box_aspect_ratio(refinement.refined_box)),
                            "runtime_ms": float(runtime_ms),
                            "error_flag": bool(proposal.error_flag),
                            "error_message": str(proposal.error_message or refinement.error_message),
                        }
                    )
        except Exception as exc:
            runtime_ms = (time.perf_counter() - start) * 1000.0
            rows.append(error_row(record, image_path, runtime_ms, exc))
    return pd.DataFrame(rows, columns=SMOKE_COLUMNS)


def run_detectors_with_progress(
    image: Image.Image,
    detectors: list[FieldDetector],
    *,
    image_path: Path,
    index: int,
    total: int,
    run_start: float,
) -> list[RegionProposal]:
    proposals: list[RegionProposal] = []
    for detector in detectors:
        label = detector.name
        if label == "paddleocr_text_detection":
            label = "PaddleOCR"
        elif label == "retinaface":
            label = "RetinaFace"
        elif label == "layout_fallback":
            label = "layout fallback"
        log_stage(f"running {label}", image_path, index, total, run_start)
        stage_start = time.perf_counter()
        detector_proposals = detector.detect(image)
        elapsed = time.perf_counter() - stage_start
        print(
            f"- finished {label} on {image_path.name} [{index}/{total}] "
            f"regions={len(detector_proposals)} stage_elapsed={format_duration(elapsed)} "
            f"eta={eta_text(index, total, run_start)}",
            flush=True,
        )
        proposals.extend(detector_proposals)
    return proposals


def log_progress(stage: str, image_path: Path, index: int, total: int, run_start: float) -> None:
    print(
        f"- {stage} {image_path.name} [{index}/{total}] "
        f"elapsed={format_duration(time.perf_counter() - run_start)} eta={eta_text(index - 1, total, run_start)}",
        flush=True,
    )


def log_stage(message: str, image_path: Path, index: int, total: int, run_start: float) -> None:
    print(
        f"- {message} on {image_path.name} [{index}/{total}] "
        f"elapsed={format_duration(time.perf_counter() - run_start)} eta={eta_text(index - 1, total, run_start)}",
        flush=True,
    )


def eta_text(completed: int, total: int, run_start: float) -> str:
    completed = max(0, int(completed))
    total = max(0, int(total))
    if completed <= 0 or total <= completed:
        return "estimating"
    elapsed = time.perf_counter() - run_start
    seconds = elapsed / completed * (total - completed)
    return format_duration(seconds)


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)}m{int(rem):02d}s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h{int(minutes):02d}m"


def sam_label(sam_backend: str) -> str:
    if sam_backend == "sam3_hf":
        return "SAM3 HF"
    if sam_backend == "none":
        return "SAM skipped"
    return "SAM Vit-L"


def build_refiner(*, sam_backend: str, sam_checkpoint: Path, sam_model_type: str, sam3_model_id: str):
    if sam_backend == "none":
        return NoOpSamRefiner()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if sam_backend == "sam3_hf":
        try:
            return Sam3HFBoxRefiner(sam3_model_id, device=device, fp16=True)
        except Exception as exc:
            print(f"- SAM3 HF unavailable, falling back to no-op refinement: {exc}", flush=True)
            return NoOpSamRefiner()
    if sam_checkpoint.exists():
        try:
            return SamBoxRefiner(sam_checkpoint, model_type=sam_model_type, device=device)
        except Exception:
            return NoOpSamRefiner()
    return NoOpSamRefiner()


def error_row(record: dict[str, Any], image_path: Path, runtime_ms: float, exc: Exception) -> dict[str, Any]:
    return {
        "id": str(record.get("id", "")),
        "fold": int(record.get("fold", -1)),
        "label": int(record.get("label", -1)),
        "image_path": str(image_path),
        "width": 0,
        "height": 0,
        "detector_stage": "error",
        "region_type": "error",
        "box_x1": 0.0,
        "box_y1": 0.0,
        "box_x2": 0.0,
        "box_y2": 0.0,
        "box_confidence": 0.0,
        "sam_used": False,
        "sam_success": False,
        "refined_x1": 0.0,
        "refined_y1": 0.0,
        "refined_x2": 0.0,
        "refined_y2": 0.0,
        "mask_area_ratio": 0.0,
        "region_area_ratio": 0.0,
        "region_aspect_ratio": 0.0,
        "runtime_ms": float(runtime_ms),
        "error_flag": True,
        "error_message": str(exc),
    }


def write_smoke_report(path: Path, regions: pd.DataFrame, output_csv: Path, sample: pd.DataFrame) -> None:
    image_count = sample["id"].nunique()
    region_count = len(regions)
    errors = int(regions["error_flag"].sum()) if len(regions) else 0
    sam_used = bool(regions["sam_used"].any()) if len(regions) else False
    per_image_runtime = regions.groupby("id")["runtime_ms"].max() if len(regions) else pd.Series(dtype=float)
    by_fold = (
        regions.groupby("fold")
        .agg(rows=("id", "nunique"), regions=("id", "size"), mean_row_runtime_ms=("runtime_ms", "mean"))
        .reset_index()
    )
    by_type = regions.groupby("region_type").size().reset_index(name="regions").sort_values("regions", ascending=False)
    text = [
        f"# {EXPERIMENT} Smoke Test",
        "",
        "## Scope",
        "- Ran only Phase 0 and Phase 1.",
        f"- Sample: {image_count} train validation images total, {sample.groupby('fold')['id'].nunique().to_dict()} by fold.",
        "- No public-test inference or submission generation was run.",
        "- No raw crops, masks, heatmaps, or images were exported.",
        "",
        "## Detector Result",
        f"- Region rows written: {region_count}",
        f"- Images with at least one region row: {regions['id'].nunique() if len(regions) else 0}",
        f"- Error rows: {errors}",
        f"- SAM used: `{sam_used}`",
        f"- Mean runtime per image: {per_image_runtime.mean():.2f} ms" if len(per_image_runtime) else "- Mean runtime per image: not_available",
        f"- Mean runtime per region row: {regions['runtime_ms'].mean():.2f} ms" if len(regions) else "- Mean runtime per region row: not_available",
        f"- Output CSV: `{output_csv}`",
        "",
        "## Coverage By Fold",
        "```text",
        by_fold.to_string(index=False) if len(by_fold) else "no rows",
        "```",
        "",
        "## Region Types",
        "```text",
        by_type.to_string(index=False) if len(by_type) else "no rows",
        "```",
        "",
        "## Decision",
        "- Phase 1 completed on the bounded fold0/fold4 smoke sample.",
        f"- SAM success rows: {int(regions['sam_success'].sum()) if len(regions) else 0}.",
        "- Detector-specific failures, if any, are captured in `error_flag` and `error_message` rows.",
    ]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


SMOKE_COLUMNS = [
    "id",
    "fold",
    "label",
    "image_path",
    "width",
    "height",
    "detector_stage",
    "region_type",
    "box_x1",
    "box_y1",
    "box_x2",
    "box_y2",
    "box_confidence",
    "sam_used",
    "sam_success",
    "refined_x1",
    "refined_y1",
    "refined_x2",
    "refined_y2",
    "mask_area_ratio",
    "region_area_ratio",
    "region_aspect_ratio",
    "runtime_ms",
    "error_flag",
    "error_message",
]


if __name__ == "__main__":
    main()
