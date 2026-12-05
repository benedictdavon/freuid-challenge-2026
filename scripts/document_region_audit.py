from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.embeddings.e005d_embeddings import default_e005d_checkpoint_path, load_e005d_fold_config, split_frame
from freuid.fields.selective_anchor import build_anchor_scores, summarize_anchor_metrics, validate_split_match
from freuid.regions.border_regions import REGION_NAMES, define_border_regions, valid_box
from freuid.regions.border_source_features import compute_region_features
from freuid.regions.document_geometry import detection_record, detect_document_region, load_rgb_image
from freuid.pipeline import resolve_image_path


EXPERIMENT = "E016_segment_border_source_probe"
REGION_DIR = Path("outputs") / "regions" / EXPERIMENT
PREDICTION_DIR = Path("outputs") / "predictions" / EXPERIMENT
EMBEDDING_DIR = Path("outputs") / "embeddings" / EXPERIMENT
REPORT_DIR = Path("reports") / EXPERIMENT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run document and border region audit for fold validation rows.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--report-dir", default=str(REPORT_DIR))
    parser.add_argument("--region-dir", default=str(REGION_DIR))
    parser.add_argument("--split-dir", default=str(Path("outputs") / "splits"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_dir = Path(args.report_dir)
    region_dir = Path(args.region_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    region_dir.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

    setup = write_setup_report(report_dir, tuple(args.folds), Path(args.split_dir))
    summaries = []
    all_rows = []
    for fold in args.folds:
        rows, summary = audit_fold(int(fold))
        out_path = region_dir / f"fold{fold}_region_boxes.csv"
        rows.to_csv(out_path, index=False)
        summaries.append(summary | {"fold": int(fold), "region_boxes": str(out_path)})
        all_rows.append(rows)
        print(f"fold{fold}: rows={summary['images_processed']} fallback_rate={summary['fallback_rate']:.4f} runtime_ms={summary['runtime_ms_per_image']:.2f}", flush=True)
        if summary["error_rate"] > 0.05 or summary["fallback_rate"] > 0.50 or summary["valid_region_rate"] < 0.95:
            print(f"fold{fold}: early-reject geometry gate tripped; stopping remaining folds.", flush=True)
            break
    combined = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    coverage_by_fold = pd.DataFrame(summaries)
    coverage_by_fold.to_csv(report_dir / "document_detection_coverage_by_fold.csv", index=False)
    write_type_coverage(combined, report_dir / "document_detection_coverage_by_type.csv")
    write_audit_report(report_dir / "document_region_audit.md", coverage_by_fold, combined, setup)
    print(f"report={report_dir / 'document_region_audit.md'}", flush=True)


def write_setup_report(report_dir: Path, folds: tuple[int, ...], split_dir: Path) -> dict[str, Any]:
    checkpoint_rows = []
    for fold in range(5):
        try:
            ckpt = default_e005d_checkpoint_path(fold)
            exists = ckpt.exists()
        except FileNotFoundError:
            ckpt = Path("missing")
            exists = False
        checkpoint_rows.append({"fold": fold, "path": str(ckpt), "exists": bool(exists)})
    if not all(row["exists"] for row in checkpoint_rows):
        missing = [row for row in checkpoint_rows if not row["exists"]]
        raise FileNotFoundError(f"E005d checkpoints missing; refusing to proceed: {missing}")

    anchor, anchor_info = build_anchor_scores(folds=folds)
    anchor_metrics = summarize_anchor_metrics(anchor)
    anchor_metrics.to_csv(report_dir / "anchor_metrics.csv", index=False)
    anchor.to_csv(PREDICTION_DIR / "fold0_fold4_anchor_scores.csv", index=False)
    split_checks = validate_split_match(anchor, split_dir, folds)
    config = load_e005d_fold_config(folds[0])
    available = {
        "e002_oof": sorted(str(path) for path in Path("outputs/oof").glob("E002*_oof.csv")),
        "e005d_oof": sorted(str(path) for path in Path("outputs/oof").glob("E005d*_oof.csv")),
        "e005d_checkpoints": checkpoint_rows,
        "e014_oof": str(Path("outputs/predictions") / anchor_info["e014_id"] / "oof_predictions.csv"),
        "split_files": sorted(str(path) for path in split_dir.glob("leave_one_type_out_fold*.csv")),
        "image_root": str(Path(config["data"]["root"])),
    }
    setup = {
        "experiment": EXPERIMENT,
        "available": available,
        "device": {"cuda_available": bool(torch.cuda.is_available()), "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
        "selected_anchor": anchor_info["primary_anchor_column"],
        "anchor_info": anchor_info,
        "planned_folds": list(folds),
        "split_checks": split_checks,
        "files_modules_scripts_added": [
            "src/freuid/regions/document_geometry.py",
            "src/freuid/regions/border_regions.py",
            "src/freuid/regions/border_source_features.py",
            "src/freuid/regions/region_crop_scoring.py",
            "src/freuid/regions/border_source_fusion.py",
            "scripts/document_region_audit.py",
            "scripts/border_crop_score.py",
            "scripts/border_source_fusion_diagnostic.py",
            "scripts/border_source_run_allfold.py",
        ],
    }
    (report_dir / "setup_params.json").write_text(json.dumps(setup, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [
        "# E016 Segment / Border / Source Probe Setup",
        "",
        f"- Experiment label: `{EXPERIMENT}`",
        f"- Selected anchor: `{anchor_info['primary_anchor_column']}`",
        f"- Planned folds: `{list(folds)}`",
        f"- CUDA available: `{torch.cuda.is_available()}`",
        f"- Device: `{setup['device']['cuda_device']}`",
        f"- E014 available: `{anchor_info.get('e014', {}).get('available', False)}`",
        "",
        "## Available Assets",
        "",
        f"- E002 OOF/prediction files: `{len(available['e002_oof'])}`",
        f"- E005d OOF files: `{len(available['e005d_oof'])}`",
        f"- E005d checkpoints: `{sum(row['exists'] for row in checkpoint_rows)}/5`",
        f"- E014 best fusion OOF: `{available['e014_oof']}`",
        f"- Split files: `{len(available['split_files'])}`",
        f"- Image root: `{available['image_root']}`",
        "",
        "## Split Match",
        "",
        markdown_table(pd.DataFrame(split_checks)),
        "",
        "No training, public inference, submission generation, raw crop export, raw mask export, or heatmap export is planned.",
    ]
    (report_dir / "setup_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return setup


def audit_fold(fold: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    config = load_e005d_fold_config(fold)
    valid = split_frame(config, fold, "valid")
    data_root = Path(config["data"]["root"])
    rows: list[dict[str, Any]] = []
    image_errors = 0
    fallback_images = 0
    started = time.time()
    for index, row in valid.reset_index(drop=True).iterrows():
        if index and index % 1000 == 0:
            elapsed = time.time() - started
            print(f"fold{fold}: audited {index}/{len(valid)} images elapsed={elapsed:.1f}s", flush=True)
        row_started = time.time()
        error_message = ""
        try:
            image_path = resolve_image_path(data_root, str(row["image_path"]))
            image = load_rgb_image(image_path)
            width, height = image.size
            detection = detect_document_region(image)
            fallback_images += int(detection.fallback_used)
            det = detection_record(detection, width, height)
            regions = define_border_regions(detection.box, width, height, fallback_used=detection.fallback_used)
            for region in regions:
                feature = compute_region_features(image, region.box)
                rows.append(
                    {
                        "id": str(row["id"]),
                        "fold": int(fold),
                        "label": int(row["label"]),
                        "row_index": int(row.get("row_index", index)),
                        "image_path": str(row["image_path"]),
                        "type": str(row.get("type", "unknown")),
                        "is_digital": row.get("is_digital", row.get("is_digital_normalized", "")),
                        "image_width": int(width),
                        "image_height": int(height),
                        **det,
                        "region_name": region.region_name,
                        "region_box_x1": float(region.box.x1),
                        "region_box_y1": float(region.box.y1),
                        "region_box_x2": float(region.box.x2),
                        "region_box_y2": float(region.box.y2),
                        "region_box_valid": bool(valid_box(region.box, width, height)),
                        "region_runtime_ms": float((time.time() - row_started) * 1000.0),
                        "region_error_flag": False,
                        "region_error_message": "",
                        **{f"region_{key}": value for key, value in feature.items()},
                    }
                )
        except Exception as exc:
            image_errors += 1
            error_message = str(exc)[:500]
            for region_name in REGION_NAMES:
                rows.append(
                    {
                        "id": str(row["id"]),
                        "fold": int(fold),
                        "label": int(row["label"]),
                        "row_index": int(row.get("row_index", index)),
                        "image_path": str(row.get("image_path", "")),
                        "type": str(row.get("type", "unknown")),
                        "region_name": region_name,
                        "region_box_valid": False,
                        "region_runtime_ms": float((time.time() - row_started) * 1000.0),
                        "region_error_flag": True,
                        "region_error_message": error_message,
                    }
                )
    frame = pd.DataFrame(rows)
    images = int(len(valid))
    summary = {
        "images_processed": images,
        "region_rows": int(len(frame)),
        "error_images": int(image_errors),
        "error_rate": float(image_errors / max(1, images)),
        "fallback_images": int(fallback_images),
        "fallback_rate": float(fallback_images / max(1, images)),
        "mean_document_area_ratio": float(frame.drop_duplicates("id")["document_box_area_ratio"].mean()) if "document_box_area_ratio" in frame else 0.0,
        "valid_region_rate": float(frame["region_box_valid"].fillna(False).mean()) if "region_box_valid" in frame else 0.0,
        "runtime_ms_per_image": float((time.time() - started) * 1000.0 / max(1, images)),
    }
    return frame, summary


def write_type_coverage(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty or "type" not in frame.columns:
        pd.DataFrame().to_csv(path, index=False)
        return
    image_rows = frame.drop_duplicates("id")
    rows = []
    for type_name, group in image_rows.groupby("type", dropna=False):
        rows.append(
            {
                "type": type_name,
                "images": int(len(group)),
                "fallback_rate": float(group["document_fallback_used"].astype(bool).mean()),
                "mean_document_area_ratio": float(group["document_box_area_ratio"].mean()),
                "mean_document_aspect_ratio": float(group["document_box_aspect_ratio"].mean()),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def write_audit_report(path: Path, coverage_by_fold: pd.DataFrame, frame: pd.DataFrame, setup: dict[str, Any]) -> None:
    image_rows = frame.drop_duplicates("id") if not frame.empty else pd.DataFrame()
    fold_lines = markdown_table(coverage_by_fold)
    geometry_diff = "not_available"
    if not image_rows.empty and image_rows["fold"].nunique() > 1:
        by_fold = image_rows.groupby("fold")["document_box_area_ratio"].mean().to_dict()
        geometry_diff = ", ".join(f"fold{int(k)} mean_area={v:.4f}" for k, v in sorted(by_fold.items()))
    reject = bool((coverage_by_fold["error_rate"] > 0.05).any() or (coverage_by_fold["fallback_rate"] > 0.50).any() or (coverage_by_fold["valid_region_rate"] < 0.95).any())
    lines = [
        "# E016 Document Region Audit",
        "",
        f"- Selected anchor: `{setup['selected_anchor']}`",
        f"- Rows processed: `{int(coverage_by_fold['images_processed'].sum())}` images, `{len(frame)}` region rows",
        f"- Early reject by geometry quality: `{reject}`",
        f"- Fold0/fold4 geometry: {geometry_diff}",
        "",
        "## Coverage By Fold",
        "",
        fold_lines,
        "",
        "## Aspect Ratio Distribution",
        "",
        aspect_summary(image_rows),
        "",
        "No raw crop images, masks, or heatmaps were exported.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aspect_summary(frame: pd.DataFrame) -> str:
    if frame.empty or "document_box_aspect_ratio" not in frame.columns:
        return "No rows."
    rows = []
    for fold, group in frame.groupby("fold"):
        values = group["document_box_aspect_ratio"].to_numpy(dtype=float)
        rows.append(
            {
                "fold": int(fold),
                "q10": float(values.quantile(0.10)) if hasattr(values, "quantile") else float(pd.Series(values).quantile(0.10)),
                "q50": float(pd.Series(values).quantile(0.50)),
                "q90": float(pd.Series(values).quantile(0.90)),
            }
        )
    return markdown_table(pd.DataFrame(rows))


def markdown_table(frame: pd.DataFrame, digits: int = 6) -> str:
    if frame.empty:
        return "No rows."
    view = frame.copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{float(value):.{digits}f}")
    view = view.astype(str)
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator, *rows])


if __name__ == "__main__":
    main()
