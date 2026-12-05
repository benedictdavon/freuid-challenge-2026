from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from freuid.fields.field_features import (
    Box,
    box_area,
    box_area_ratio,
    box_aspect_ratio,
    box_center,
    box_contains_ratio,
    box_iou,
    clip_box,
)
from freuid.fields.sam3_prompt_policy import CONCEPT_GROUPS, GROUP_CAPS, PROMPTS, group_for_prompt, is_near_full_allowed
from freuid.pipeline import resolve_image_path


EXPERIMENT = "E015_field_aware_detector_sam_crop_embedding_probe"
DEFAULT_OUTPUT_DIR = Path("outputs") / "fields" / EXPERIMENT / "sam3_prompt_group_audit"
DEFAULT_REPORT_DIR = Path("reports") / EXPERIMENT
DEFAULT_E005D_OOF = Path("outputs") / "predictions" / "E014a_e005d_embedding_svm_knn_anomaly_probe" / "oof_predictions.csv"
GROUP_PRIORITY = {
    "portrait_identity": 0,
    "signature_handwritten": 1,
    "machine_readable_codes": 2,
    "text_header": 3,
    "official_symbols": 4,
    "security_background": 5,
}
PORTRAIT_ALIASES = {"portrait photo", "profile photo", "headshot", "ID photo", "passport photo"}
SIGNATURE_ALIASES = {"signature", "handwritten signature", "signature line"}
TEXT_HEADER_ALIASES = {"document title", "document header", "printed text", "text block"}
STAMP_SEAL_ALIASES = {"official seal", "stamp"}
BARCODE_ALIASES = {"barcode", "PDF417 barcode", "machine readable code", "MRZ"}
QR_ALIASES = {"QR code"}


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    sample = build_sample(
        data_root=Path(args.data_root),
        train_csv=Path(args.train_csv),
        split_dir=Path(args.split_dir),
        folds=args.folds,
        rows_per_fold=args.rows_per_fold,
    )
    sample = attach_e005d_scores(sample, Path(args.e005d_oof))

    if args.reuse_raw_csv:
        raw_frame = pd.read_csv(args.reuse_raw_csv, dtype={"id": str})
        if args.reuse_timing_csv:
            timing_frame = pd.read_csv(args.reuse_timing_csv, dtype={"id": str})
        else:
            timing_path = output_dir / "prompt_runtime.csv"
            timing_frame = pd.read_csv(timing_path, dtype={"id": str}) if timing_path.exists() else pd.DataFrame()
        print(f"- reusing raw SAM3 audit boxes: {args.reuse_raw_csv}", flush=True)
    else:
        detector = Sam3PromptAuditDetector(args.model_id, threshold=args.threshold, max_boxes_per_prompt=args.max_boxes_per_prompt, cpu=args.cpu)
        raw_frame, timing_frame = detector.detect_sample(sample, data_root=Path(args.data_root))
    raw_frame, selected_frame = select_group_boxes(
        raw_frame,
        min_area_ratio=args.min_area_ratio,
        near_full_area_ratio=args.near_full_area_ratio,
        nms_iou=args.nms_iou,
        max_total_selected=args.max_total_selected,
    )
    feature_frame = derive_image_features(sample, raw_frame, selected_frame, face_instance_threshold=args.face_instance_threshold)
    prompt_summary = summarize_level("prompt", sample, raw_frame, selected_frame, timing_frame)
    group_summary = summarize_level("concept_group", sample, raw_frame, selected_frame, timing_frame)
    by_fold_type_label = summarize_by_fold_type_label(sample, raw_frame, selected_frame)

    raw_path = output_dir / "raw_prompt_boxes.csv"
    selected_path = output_dir / "selected_group_boxes.csv"
    feature_path = output_dir / "image_features.csv"
    timing_path = output_dir / "prompt_runtime.csv"
    prompt_summary_path = output_dir / "prompt_summary.csv"
    group_summary_path = output_dir / "group_summary.csv"
    by_fold_type_label_path = output_dir / "detection_rate_by_fold_type_label.csv"
    report_path = report_dir / "sam3_prompt_group_audit.md"

    raw_frame.to_csv(raw_path, index=False)
    selected_frame.to_csv(selected_path, index=False)
    feature_frame.to_csv(feature_path, index=False)
    timing_frame.to_csv(timing_path, index=False)
    prompt_summary.to_csv(prompt_summary_path, index=False)
    group_summary.to_csv(group_summary_path, index=False)
    by_fold_type_label.to_csv(by_fold_type_label_path, index=False)
    write_report(
        report_path=report_path,
        sample=sample,
        raw_frame=raw_frame,
        selected_frame=selected_frame,
        prompt_summary=prompt_summary,
        group_summary=group_summary,
        paths={
            "raw boxes": raw_path,
            "selected boxes": selected_path,
            "image features": feature_path,
            "prompt runtime": timing_path,
            "prompt summary": prompt_summary_path,
            "group summary": group_summary_path,
            "fold/type/label rates": by_fold_type_label_path,
        },
        args=args,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit grouped SAM3 text prompts before field crop scoring.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--train-csv", default="data/train_labels.csv")
    parser.add_argument("--split-dir", default="outputs/splits")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 4])
    parser.add_argument("--rows-per-fold", type=int, default=10)
    parser.add_argument("--model-id", default="facebook/sam3")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--max-boxes-per-prompt", type=int, default=5)
    parser.add_argument("--min-area-ratio", type=float, default=0.0005)
    parser.add_argument("--near-full-area-ratio", type=float, default=0.95)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-total-selected", type=int, default=8)
    parser.add_argument("--face-instance-threshold", type=float, default=0.75)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--e005d-oof", default=str(DEFAULT_E005D_OOF))
    parser.add_argument("--reuse-raw-csv", default="")
    parser.add_argument("--reuse-timing-csv", default="")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


class Sam3PromptAuditDetector:
    def __init__(self, model_id: str, *, threshold: float, max_boxes_per_prompt: int, cpu: bool) -> None:
        self.device = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.threshold = threshold
        self.max_boxes_per_prompt = max_boxes_per_prompt
        print(f"- loading SAM3 grouped prompt audit `{model_id}` on {self.device}", flush=True)
        self.processor = Sam3Processor.from_pretrained(model_id, token=True)
        self.model = Sam3Model.from_pretrained(model_id, token=True, torch_dtype=self.dtype).to(self.device).eval()

    def detect_sample(self, sample: pd.DataFrame, *, data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows: list[dict[str, Any]] = []
        timings: list[dict[str, Any]] = []
        records = sample.to_dict(orient="records")
        total_work = len(records) * len(PROMPTS)
        completed = 0
        raw_box_id = 0
        run_start = time.perf_counter()
        for image_index, record in enumerate(records, start=1):
            image_path = resolve_image_path(data_root, str(record["image_path"]))
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
            print(f"- SAM3 grouped audit image {image_path.name} [{image_index}/{len(records)}] eta={eta_text(completed, total_work, run_start)}", flush=True)
            for prompt in PROMPTS:
                group = group_for_prompt(prompt)
                completed += 1
                prompt_start = time.perf_counter()
                print(f"- running SAM3 alias `{prompt}` group={group.name} on {image_path.name} [{completed}/{total_work}] eta={eta_text(completed - 1, total_work, run_start)}", flush=True)
                try:
                    detections = self.detect_prompt(image, prompt)
                    runtime_ms = float((time.perf_counter() - prompt_start) * 1000.0)
                    for rank, (score, box) in enumerate(detections, start=1):
                        clipped = clip_box(box, image.width, image.height)
                        if clipped is None:
                            continue
                        area_ratio = box_area_ratio(clipped, image.width, image.height)
                        cx, cy = box_center(clipped)
                        rows.append(
                            {
                                "raw_box_id": raw_box_id,
                                "id": str(record["id"]),
                                "fold": int(record["fold"]),
                                "label": int(record["label"]),
                                "type": str(record["type"]),
                                "image_path": str(image_path),
                                "width": int(image.width),
                                "height": int(image.height),
                                "concept_group": group.name,
                                "group_display_name": group.display_name,
                                "diagnostic_only": bool(group.diagnostic_only),
                                "prompt": prompt,
                                "alias_rank": rank,
                                "region_type": group.region_type,
                                "box_x1": float(clipped.x1),
                                "box_y1": float(clipped.y1),
                                "box_x2": float(clipped.x2),
                                "box_y2": float(clipped.y2),
                                "box_confidence": float(score),
                                "region_area_ratio": float(area_ratio),
                                "region_aspect_ratio": float(box_aspect_ratio(clipped)),
                                "center_x_norm": float(cx / max(1, image.width)),
                                "center_y_norm": float(cy / max(1, image.height)),
                                "tiny_box_flag": False,
                                "near_full_image_flag": False,
                                "duplicate_suppressed": False,
                                "selected": False,
                                "filtered_reason": "",
                                "runtime_ms": runtime_ms,
                                "error_flag": False,
                                "error_message": "",
                            }
                        )
                        raw_box_id += 1
                    timings.append(timing_row(record, image_path, group.name, prompt, runtime_ms, len(detections), ""))
                    print(f"- finished alias `{prompt}` raw_regions={len(detections)} stage_elapsed={format_duration(runtime_ms / 1000.0)} eta={eta_text(completed, total_work, run_start)}", flush=True)
                except Exception as exc:
                    runtime_ms = float((time.perf_counter() - prompt_start) * 1000.0)
                    timings.append(timing_row(record, image_path, group.name, prompt, runtime_ms, 0, str(exc)))
                    print(f"- alias `{prompt}` failed: {exc}", flush=True)
        raw_frame = pd.DataFrame(rows)
        if raw_frame.empty:
            raw_frame = pd.DataFrame(columns=raw_columns())
        timing_frame = pd.DataFrame(timings)
        return raw_frame, timing_frame

    def detect_prompt(self, image: Image.Image, prompt: str) -> list[tuple[float, Box]]:
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = {
            key: value.to(device=self.device, dtype=self.dtype)
            if torch.is_tensor(value) and value.is_floating_point()
            else value.to(self.device)
            if hasattr(value, "to")
            else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            outputs = self.model(**inputs)
        processed = self.processor.post_process_object_detection(outputs, threshold=self.threshold, target_sizes=[image.size[::-1]])[0]
        scores = processed["scores"].detach().float().cpu().tolist()
        boxes = processed["boxes"].detach().float().cpu().tolist()
        ranked = sorted(zip(scores, boxes), key=lambda item: item[0], reverse=True)[: self.max_boxes_per_prompt]
        return [(float(score), Box(float(box[0]), float(box[1]), float(box[2]), float(box[3]))) for score, box in ranked]


def timing_row(record: dict[str, Any], image_path: Path, concept_group: str, prompt: str, runtime_ms: float, raw_boxes: int, error_message: str) -> dict[str, Any]:
    return {
        "id": str(record["id"]),
        "fold": int(record["fold"]),
        "label": int(record["label"]),
        "type": str(record["type"]),
        "image_path": str(image_path),
        "concept_group": concept_group,
        "prompt": prompt,
        "runtime_ms": float(runtime_ms),
        "raw_boxes": int(raw_boxes),
        "error_flag": bool(error_message),
        "error_message": error_message,
    }


def raw_columns() -> list[str]:
    return [
        "raw_box_id",
        "id",
        "fold",
        "label",
        "type",
        "image_path",
        "width",
        "height",
        "concept_group",
        "group_display_name",
        "diagnostic_only",
        "prompt",
        "alias_rank",
        "region_type",
        "box_x1",
        "box_y1",
        "box_x2",
        "box_y2",
        "box_confidence",
        "region_area_ratio",
        "region_aspect_ratio",
        "center_x_norm",
        "center_y_norm",
        "tiny_box_flag",
        "near_full_image_flag",
        "duplicate_suppressed",
        "selected",
        "filtered_reason",
        "runtime_ms",
        "error_flag",
        "error_message",
    ]


def build_sample(*, data_root: Path, train_csv: Path, split_dir: Path, folds: list[int], rows_per_fold: int) -> pd.DataFrame:
    metadata = pd.read_csv(train_csv, dtype={"id": str}).reset_index(drop=True)
    metadata["row_index"] = range(len(metadata))
    samples: list[pd.DataFrame] = []
    for fold in folds:
        split = pd.read_csv(split_dir / f"leave_one_type_out_fold{fold}.csv", dtype={"id": str})
        valid = split.loc[split["role"] == "valid", ["row_index", "fold_id", "type", "country", "subtype"]].head(rows_per_fold).copy()
        merged = valid.merge(metadata.drop(columns=["type"], errors="ignore"), on="row_index", how="left", validate="one_to_one")
        merged["fold"] = int(fold)
        merged["resolved_image_path"] = merged["image_path"].map(lambda value: str(resolve_image_path(data_root, str(value))))
        samples.append(merged)
    return pd.concat(samples, ignore_index=True)


def attach_e005d_scores(sample: pd.DataFrame, e005d_path: Path) -> pd.DataFrame:
    sample = sample.copy()
    sample["e005d_score"] = np.nan
    sample["e005d_abs_error"] = np.nan
    sample["e005d_wrong_0p5"] = np.nan
    if not e005d_path.exists():
        print(f"- E005d OOF file not found; E005d error correlations disabled: {e005d_path}", flush=True)
        return sample
    oof = pd.read_csv(e005d_path, dtype={"id": str})
    if "e005d_score" not in oof.columns and "score" in oof.columns:
        oof = oof.rename(columns={"score": "e005d_score"})
    cols = [col for col in ["id", "e005d_score"] if col in oof.columns]
    if cols != ["id", "e005d_score"]:
        print(f"- E005d OOF file lacks id/e005d_score; correlations disabled: {e005d_path}", flush=True)
        return sample
    merged = sample.drop(columns=["e005d_score", "e005d_abs_error", "e005d_wrong_0p5"]).merge(oof[cols], on="id", how="left")
    merged["e005d_abs_error"] = (merged["e005d_score"].astype(float) - merged["label"].astype(float)).abs()
    merged["e005d_wrong_0p5"] = ((merged["e005d_score"].astype(float) >= 0.5).astype(int) != merged["label"].astype(int)).astype(float)
    return merged


def select_group_boxes(raw_frame: pd.DataFrame, *, min_area_ratio: float, near_full_area_ratio: float, nms_iou: float, max_total_selected: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw_frame.empty:
        return raw_frame, raw_frame.copy()

    raw_frame = raw_frame.copy()
    raw_frame["raw_box_id"] = raw_frame["raw_box_id"].astype(int)
    for column in ["box_x1", "box_y1", "box_x2", "box_y2", "box_confidence", "region_area_ratio", "region_aspect_ratio", "center_x_norm", "center_y_norm"]:
        raw_frame[column] = raw_frame[column].astype(float)
    raw_frame["duplicate_suppressed"] = False
    raw_frame["selected"] = False
    raw_frame["filtered_reason"] = ""
    raw_frame["tiny_box_flag"] = raw_frame["region_area_ratio"].astype(float) < min_area_ratio
    raw_frame["near_full_image_flag"] = raw_frame["region_area_ratio"].astype(float) > near_full_area_ratio
    raw_frame.loc[raw_frame["tiny_box_flag"], "filtered_reason"] = "tiny"
    near_full_blocked = raw_frame["near_full_image_flag"] & ~raw_frame["prompt"].map(is_near_full_allowed)
    raw_frame.loc[near_full_blocked, "filtered_reason"] = "near_full"

    selected_rows: list[pd.Series] = []
    for (_image_id, concept_group), part in raw_frame.groupby(["id", "concept_group"], sort=True):
        candidates = part.loc[part["filtered_reason"] == ""].sort_values("box_confidence", ascending=False)
        selected_ids: list[int] = []
        for _, row in candidates.iterrows():
            box = row_to_box(row)
            duplicate = False
            for selected_id in selected_ids:
                previous = row_to_box(raw_frame.loc[raw_frame["raw_box_id"] == selected_id].iloc[0])
                if box_iou(box, previous) >= nms_iou:
                    duplicate = True
                    raw_frame.loc[raw_frame["raw_box_id"] == row["raw_box_id"], ["duplicate_suppressed", "filtered_reason"]] = [True, "duplicate_nms"]
                    break
            if duplicate:
                continue
            selected_ids.append(int(row["raw_box_id"]))
            if len(selected_ids) >= GROUP_CAPS[str(concept_group)]:
                break
        capped_ids = set(selected_ids)
        for _, row in candidates.iterrows():
            raw_id = int(row["raw_box_id"])
            if raw_id not in capped_ids and str(raw_frame.loc[raw_frame["raw_box_id"] == raw_id, "filtered_reason"].iloc[0]) == "":
                raw_frame.loc[raw_frame["raw_box_id"] == raw_id, "filtered_reason"] = "group_cap"
        selected_rows.extend(raw_frame.loc[raw_frame["raw_box_id"].isin(selected_ids)].itertuples(index=False, name=None))

    selected = pd.DataFrame(selected_rows, columns=raw_frame.columns)
    if selected.empty:
        raw_frame["selected"] = False
        return raw_frame, pd.DataFrame(columns=list(raw_frame.columns) + ["selected_rank", "group_rank"])

    selected = selected.sort_values(
        by=["id", "concept_group", "box_confidence"],
        key=lambda series: series.map(GROUP_PRIORITY) if series.name == "concept_group" else series,
        ascending=[True, True, False],
    )

    global_selected_ids: list[int] = []
    for image_id, part in selected.groupby("id", sort=True):
        ranked = part.copy()
        ranked["group_priority"] = ranked["concept_group"].map(GROUP_PRIORITY).astype(int)
        ranked = ranked.sort_values(["group_priority", "box_confidence"], ascending=[True, False]).head(max_total_selected)
        global_selected_ids.extend(ranked["raw_box_id"].astype(int).tolist())
        dropped = set(part["raw_box_id"].astype(int)) - set(ranked["raw_box_id"].astype(int))
        if dropped:
            raw_frame.loc[raw_frame["raw_box_id"].isin(dropped), "filtered_reason"] = "global_cap"

    raw_frame["selected"] = raw_frame["raw_box_id"].isin(global_selected_ids)
    selected = raw_frame.loc[raw_frame["selected"]].copy()
    selected["group_priority"] = selected["concept_group"].map(GROUP_PRIORITY).astype(int)
    selected = selected.sort_values(["id", "group_priority", "box_confidence"], ascending=[True, True, False])
    selected["selected_rank"] = selected.groupby("id").cumcount() + 1
    selected["group_rank"] = selected.groupby(["id", "concept_group"]).cumcount() + 1
    selected = selected.drop(columns=["group_priority"])
    return raw_frame, selected


def row_to_box(row: pd.Series) -> Box:
    return Box(float(row["box_x1"]), float(row["box_y1"]), float(row["box_x2"]), float(row["box_y2"]))


def derive_image_features(sample: pd.DataFrame, raw_frame: pd.DataFrame, selected_frame: pd.DataFrame, *, face_instance_threshold: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, image in sample.iterrows():
        image_id = str(image["id"])
        raw = raw_frame.loc[raw_frame["id"] == image_id] if not raw_frame.empty else pd.DataFrame()
        selected = selected_frame.loc[selected_frame["id"] == image_id] if not selected_frame.empty else pd.DataFrame()
        width = int(raw["width"].iloc[0]) if len(raw) else 0
        height = int(raw["height"].iloc[0]) if len(raw) else 0
        feature = {
            "id": image_id,
            "fold": int(image["fold"]),
            "label": int(image["label"]),
            "type": str(image["type"]),
            "image_path": str(resolve_image_path(Path("data"), str(image["image_path"]))),
            "e005d_score": float(image["e005d_score"]) if pd.notna(image["e005d_score"]) else math.nan,
            "e005d_abs_error": float(image["e005d_abs_error"]) if pd.notna(image["e005d_abs_error"]) else math.nan,
            "e005d_wrong_0p5": float(image["e005d_wrong_0p5"]) if pd.notna(image["e005d_wrong_0p5"]) else math.nan,
        }
        for group in CONCEPT_GROUPS:
            group_rows = selected.loc[selected["concept_group"] == group.name] if len(selected) else pd.DataFrame()
            feature[f"{group.name}_present"] = int(len(group_rows) > 0)
            feature[f"{group.name}_count"] = int(len(group_rows))
            feature[f"{group.name}_area_ratio"] = float(group_rows["region_area_ratio"].astype(float).sum()) if len(group_rows) else 0.0
            feature[f"{group.name}_max_score"] = float(group_rows["box_confidence"].astype(float).max()) if len(group_rows) else 0.0
        add_portrait_features(feature, raw, selected, width, height, face_instance_threshold=face_instance_threshold)
        add_signature_features(feature, selected)
        add_text_code_symbol_features(feature, selected)
        rows.append(feature)
    return pd.DataFrame(rows)


def add_portrait_features(feature: dict[str, Any], raw: pd.DataFrame, selected: pd.DataFrame, width: int, height: int, *, face_instance_threshold: float) -> None:
    usable = raw.loc[(~raw["tiny_box_flag"].astype(bool)) & (~raw["near_full_image_flag"].astype(bool))] if len(raw) else pd.DataFrame()
    face_rows_all = usable.loc[usable["prompt"] == "face"].sort_values("box_confidence", ascending=False) if len(usable) else pd.DataFrame()
    face_rows = face_rows_all.loc[face_rows_all["box_confidence"].astype(float) >= face_instance_threshold] if len(face_rows_all) else pd.DataFrame()
    portrait_rows = usable.loc[usable["prompt"].isin(PORTRAIT_ALIASES)].sort_values("box_confidence", ascending=False) if len(usable) else pd.DataFrame()
    main_face = face_rows.iloc[0] if len(face_rows) else None
    main_portrait = portrait_rows.iloc[0] if len(portrait_rows) else None
    feature["main_face_score"] = float(main_face["box_confidence"]) if main_face is not None else 0.0
    feature["main_portrait_score"] = float(main_portrait["box_confidence"]) if main_portrait is not None else 0.0
    feature["num_face_instances"] = int(len(face_rows))
    feature["secondary_face_count"] = max(0, int(len(face_rows)) - 1)
    feature["portrait_box_area_ratio"] = float(main_portrait["region_area_ratio"]) if main_portrait is not None else 0.0
    feature["face_area_over_portrait_area"] = 0.0
    feature["face_inside_portrait_ratio"] = 0.0
    feature["face_center_offset_from_portrait_center"] = 0.0
    for prefix, row in [("main_face", main_face), ("main_portrait", main_portrait)]:
        if row is None:
            for coord in ["x1", "y1", "x2", "y2"]:
                feature[f"{prefix}_{coord}"] = math.nan
            continue
        feature[f"{prefix}_x1"] = float(row["box_x1"])
        feature[f"{prefix}_y1"] = float(row["box_y1"])
        feature[f"{prefix}_x2"] = float(row["box_x2"])
        feature[f"{prefix}_y2"] = float(row["box_y2"])
    if main_face is not None and main_portrait is not None:
        face_box = row_to_box(main_face)
        portrait_box = row_to_box(main_portrait)
        portrait_area = max(1e-9, box_area(portrait_box))
        feature["face_area_over_portrait_area"] = float(box_area(face_box) / portrait_area)
        feature["face_inside_portrait_ratio"] = float(box_contains_ratio(portrait_box, face_box))
        face_center = box_center(face_box)
        portrait_center = box_center(portrait_box)
        feature["face_center_offset_from_portrait_center"] = float(
            math.sqrt(((face_center[0] - portrait_center[0]) / max(1, width)) ** 2 + ((face_center[1] - portrait_center[1]) / max(1, height)) ** 2)
        )


def add_signature_features(feature: dict[str, Any], selected: pd.DataFrame) -> None:
    signatures = selected.loc[selected["concept_group"] == "signature_handwritten"] if len(selected) else pd.DataFrame()
    texts = selected.loc[selected["concept_group"] == "text_header"] if len(selected) else pd.DataFrame()
    feature["signature_present"] = int(len(signatures) > 0)
    feature["signature_area_ratio"] = float(signatures["region_area_ratio"].astype(float).sum()) if len(signatures) else 0.0
    feature["signature_region_crop_score"] = float(signatures["box_confidence"].astype(float).max()) if len(signatures) else 0.0
    feature["signature_position_x"] = float(signatures.iloc[0]["center_x_norm"]) if len(signatures) else math.nan
    feature["signature_position_y"] = float(signatures.iloc[0]["center_y_norm"]) if len(signatures) else math.nan
    max_overlap = 0.0
    for _, signature in signatures.iterrows():
        signature_box = row_to_box(signature)
        for _, text in texts.iterrows():
            max_overlap = max(max_overlap, box_iou(signature_box, row_to_box(text)))
    feature["signature_overlap_with_text"] = float(max_overlap)


def add_text_code_symbol_features(feature: dict[str, Any], selected: pd.DataFrame) -> None:
    text_rows = selected.loc[selected["concept_group"] == "text_header"] if len(selected) else pd.DataFrame()
    symbol_rows = selected.loc[selected["concept_group"] == "official_symbols"] if len(selected) else pd.DataFrame()
    code_rows = selected.loc[selected["concept_group"] == "machine_readable_codes"] if len(selected) else pd.DataFrame()
    title_rows = text_rows.loc[text_rows["prompt"].isin({"document title", "document header"})] if len(text_rows) else pd.DataFrame()
    bottom_text_or_mrz = pd.concat(
        [
            text_rows.loc[text_rows["center_y_norm"].astype(float) >= 0.66] if len(text_rows) else pd.DataFrame(),
            code_rows.loc[(code_rows["prompt"] == "MRZ") | (code_rows["center_y_norm"].astype(float) >= 0.66)] if len(code_rows) else pd.DataFrame(),
        ],
        ignore_index=True,
    )
    feature["title_present"] = int(len(title_rows) > 0)
    feature["title_box_position_x"] = float(title_rows.iloc[0]["center_x_norm"]) if len(title_rows) else math.nan
    feature["title_box_position_y"] = float(title_rows.iloc[0]["center_y_norm"]) if len(title_rows) else math.nan
    feature["text_area_ratio"] = float(text_rows["region_area_ratio"].astype(float).sum()) if len(text_rows) else 0.0
    feature["num_text_boxes"] = int(len(text_rows))
    feature["largest_text_group_area"] = float(text_rows["region_area_ratio"].astype(float).max()) if len(text_rows) else 0.0
    feature["top_text_group_crop_score"] = float(text_rows["box_confidence"].astype(float).max()) if len(text_rows) else 0.0
    feature["bottom_text_or_MRZ_crop_score"] = float(bottom_text_or_mrz["box_confidence"].astype(float).max()) if len(bottom_text_or_mrz) else 0.0
    feature["symbol_count"] = int(len(symbol_rows))
    feature["symbol_area_ratio"] = float(symbol_rows["region_area_ratio"].astype(float).sum()) if len(symbol_rows) else 0.0
    feature["stamp_or_seal_present"] = int(len(symbol_rows.loc[symbol_rows["prompt"].isin(STAMP_SEAL_ALIASES)]) > 0) if len(symbol_rows) else 0
    feature["largest_symbol_crop_score"] = float(symbol_rows["box_confidence"].astype(float).max()) if len(symbol_rows) else 0.0
    feature["barcode_present"] = int(len(code_rows.loc[code_rows["prompt"].isin(BARCODE_ALIASES)]) > 0) if len(code_rows) else 0
    feature["qr_present"] = int(len(code_rows.loc[code_rows["prompt"].isin(QR_ALIASES)]) > 0) if len(code_rows) else 0
    feature["bottom_code_present"] = int(len(code_rows.loc[code_rows["center_y_norm"].astype(float) >= 0.5]) > 0) if len(code_rows) else 0
    feature["code_area_ratio"] = float(code_rows["region_area_ratio"].astype(float).sum()) if len(code_rows) else 0.0
    feature["bottom_code_area_ratio"] = float(code_rows.loc[code_rows["center_y_norm"].astype(float) >= 0.5, "region_area_ratio"].astype(float).sum()) if len(code_rows) else 0.0
    feature["code_crop_score"] = float(code_rows["box_confidence"].astype(float).max()) if len(code_rows) else 0.0
    feature["code_position_x"] = float(code_rows.iloc[0]["center_x_norm"]) if len(code_rows) else math.nan
    feature["code_position_y"] = float(code_rows.iloc[0]["center_y_norm"]) if len(code_rows) else math.nan


def summarize_level(level: str, sample: pd.DataFrame, raw_frame: pd.DataFrame, selected_frame: pd.DataFrame, timing_frame: pd.DataFrame) -> pd.DataFrame:
    keys = list(PROMPTS) if level == "prompt" else [group.name for group in CONCEPT_GROUPS]
    image_count = int(sample["id"].nunique())
    rows: list[dict[str, Any]] = []
    sample_index = sample[["id", "label", "e005d_abs_error", "e005d_wrong_0p5"]].drop_duplicates("id")
    for key in keys:
        raw = raw_frame.loc[raw_frame[level] == key] if len(raw_frame) else pd.DataFrame()
        selected = selected_frame.loc[selected_frame[level] == key] if len(selected_frame) else pd.DataFrame()
        timing = timing_frame.loc[timing_frame[level] == key] if len(timing_frame) else pd.DataFrame()
        raw_image_scores = sample_index[["id", "label", "e005d_abs_error", "e005d_wrong_0p5"]].copy()
        if len(raw):
            max_scores = raw.groupby("id")["box_confidence"].max().reset_index(name="max_score")
            raw_counts = raw.groupby("id").size().reset_index(name="raw_boxes")
            raw_image_scores = raw_image_scores.merge(max_scores, on="id", how="left").merge(raw_counts, on="id", how="left")
        else:
            raw_image_scores["max_score"] = np.nan
            raw_image_scores["raw_boxes"] = np.nan
        raw_image_scores["max_score"] = raw_image_scores["max_score"].fillna(0.0)
        raw_image_scores["raw_boxes"] = raw_image_scores["raw_boxes"].fillna(0.0)
        row = {
            level: key,
            "concept_group": group_for_prompt(key).name if level == "prompt" else key,
            "images": image_count,
            "raw_rows": int(len(raw)),
            "selected_rows": int(len(selected)),
            "raw_detection_rate": float(raw["id"].nunique() / image_count) if image_count else 0.0,
            "selected_detection_rate": float(selected["id"].nunique() / image_count) if image_count else 0.0,
            "mean_raw_boxes_per_image": float(len(raw) / max(1, image_count)),
            "mean_selected_boxes_per_image": float(len(selected) / max(1, image_count)),
            "tiny_box_rate": safe_mean(raw.get("tiny_box_flag")),
            "near_full_image_rate": safe_mean(raw.get("near_full_image_flag")),
            "duplicate_rate": safe_mean(raw.get("duplicate_suppressed")),
            "runtime_ms_mean": float(timing["runtime_ms"].astype(float).mean()) if len(timing) else math.nan,
            "runtime_ms_total": float(timing["runtime_ms"].astype(float).sum()) if len(timing) else math.nan,
            "score_corr_label": safe_corr(raw_image_scores["max_score"], raw_image_scores["label"]),
            "score_corr_e005d_abs_error": safe_corr(raw_image_scores["max_score"], raw_image_scores["e005d_abs_error"]),
            "score_corr_e005d_wrong_0p5": safe_corr(raw_image_scores["max_score"], raw_image_scores["e005d_wrong_0p5"]),
        }
        add_distribution(row, raw, "region_area_ratio", "area_ratio")
        add_distribution(row, raw, "center_x_norm", "center_x")
        add_distribution(row, raw, "center_y_norm", "center_y")
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_by_fold_type_label(sample: pd.DataFrame, raw_frame: pd.DataFrame, selected_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    dimensions = sample[["fold", "type", "label"]].drop_duplicates().sort_values(["fold", "type", "label"])
    for level, keys in [("prompt", list(PROMPTS)), ("concept_group", [group.name for group in CONCEPT_GROUPS])]:
        for key in keys:
            raw = raw_frame.loc[raw_frame[level] == key] if len(raw_frame) else pd.DataFrame()
            selected = selected_frame.loc[selected_frame[level] == key] if len(selected_frame) else pd.DataFrame()
            for _, dim in dimensions.iterrows():
                subset = sample.loc[(sample["fold"] == dim["fold"]) & (sample["type"] == dim["type"]) & (sample["label"] == dim["label"])]
                ids = set(subset["id"].astype(str))
                images = len(ids)
                raw_part = raw.loc[raw["id"].isin(ids)] if len(raw) and "id" in raw.columns else pd.DataFrame(columns=raw.columns)
                selected_part = selected.loc[selected["id"].isin(ids)] if len(selected) and "id" in selected.columns else pd.DataFrame(columns=selected.columns)
                rows.append(
                    {
                        "summary_level": level,
                        "summary_key": key,
                        "concept_group": group_for_prompt(key).name if level == "prompt" else key,
                        "fold": int(dim["fold"]),
                        "type": str(dim["type"]),
                        "label": int(dim["label"]),
                        "images": int(images),
                        "raw_detection_rate": float(raw_part["id"].nunique() / images) if images else 0.0,
                        "selected_detection_rate": float(selected_part["id"].nunique() / images) if images else 0.0,
                        "mean_raw_boxes_per_image": float(len(raw_part) / max(1, images)),
                        "mean_selected_boxes_per_image": float(len(selected_part) / max(1, images)),
                        "mean_max_score": float(raw_part.groupby("id")["box_confidence"].max().mean()) if len(raw_part) else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def add_distribution(row: dict[str, Any], frame: pd.DataFrame, column: str, prefix: str) -> None:
    if len(frame) == 0 or column not in frame.columns:
        row[f"{prefix}_q10"] = math.nan
        row[f"{prefix}_q50"] = math.nan
        row[f"{prefix}_q90"] = math.nan
        row[f"{prefix}_mean"] = math.nan
        return
    values = frame[column].astype(float).to_numpy()
    row[f"{prefix}_q10"] = float(np.quantile(values, 0.10))
    row[f"{prefix}_q50"] = float(np.quantile(values, 0.50))
    row[f"{prefix}_q90"] = float(np.quantile(values, 0.90))
    row[f"{prefix}_mean"] = float(np.mean(values))


def safe_mean(values: pd.Series | None) -> float:
    if values is None:
        return math.nan
    if len(values) == 0:
        return math.nan
    return float(pd.Series(values).astype(float).mean())


def safe_corr(left: pd.Series, right: pd.Series) -> float:
    values = pd.DataFrame({"left": left, "right": right}).dropna()
    if len(values) < 3:
        return math.nan
    if values["left"].nunique() < 2 or values["right"].nunique() < 2:
        return math.nan
    return float(values["left"].corr(values["right"]))


def write_report(
    *,
    report_path: Path,
    sample: pd.DataFrame,
    raw_frame: pd.DataFrame,
    selected_frame: pd.DataFrame,
    prompt_summary: pd.DataFrame,
    group_summary: pd.DataFrame,
    paths: dict[str, Path],
    args: argparse.Namespace,
) -> None:
    lines = [
        "# SAM3 Prompt Group Audit",
        "",
        "This audit uses grouped SAM3 text-prompt aliases as proposal sources only. It does not use layout fallback boxes or hard fraud rules.",
        "",
        "## Run",
        "",
        f"- Model: `{args.model_id}`",
        f"- Folds: `{args.folds}`",
        f"- Rows per fold: `{args.rows_per_fold}`",
        f"- Images: {sample['id'].nunique()}",
        f"- Aliases: {len(PROMPTS)}",
        f"- Raw boxes: {len(raw_frame)}",
        f"- Selected boxes after filters/NMS/caps: {len(selected_frame)}",
        f"- Threshold: {args.threshold}",
        f"- Max boxes per alias: {args.max_boxes_per_prompt}",
        f"- Min area ratio: {args.min_area_ratio}",
        f"- Near-full area ratio: {args.near_full_area_ratio}",
        f"- NMS IoU: {args.nms_iou}",
        f"- Max selected crops per image: {args.max_total_selected}",
        f"- Face instance threshold: {args.face_instance_threshold}",
        "",
        "## Concept Groups",
        "",
    ]
    for group in CONCEPT_GROUPS:
        diagnostic = " diagnostic" if group.diagnostic_only else ""
        lines.append(f"- `{group.name}` max={group.max_selected}{diagnostic}: " + ", ".join(f"`{alias}`" for alias in group.aliases))
    lines.extend(
        [
            "",
            "## Output Files",
            "",
        ]
    )
    for label, path in paths.items():
        lines.append(f"- {label}: `{path}`")
    lines.extend(
        [
            "",
            "## Group Summary",
            "```text",
            compact_table(group_summary, ["concept_group", "raw_detection_rate", "selected_detection_rate", "mean_raw_boxes_per_image", "mean_selected_boxes_per_image", "tiny_box_rate", "near_full_image_rate", "duplicate_rate", "score_corr_label", "score_corr_e005d_abs_error"]),
            "```",
            "",
            "## Prompt Summary",
            "```text",
            compact_table(prompt_summary, ["prompt", "concept_group", "raw_detection_rate", "selected_detection_rate", "mean_raw_boxes_per_image", "tiny_box_rate", "near_full_image_rate", "duplicate_rate", "runtime_ms_mean", "score_corr_label", "score_corr_e005d_abs_error"]),
            "```",
            "",
            "## Notes",
            "",
            "- Presence/absence features are numeric weak signals only.",
            "- Multiple faces are counted as numeric features and are not treated as fraud directly.",
            "- Signature absence is not treated as fraud directly.",
            "- `security_background` is diagnostic-only in this audit.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compact_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "no rows"
    existing = [col for col in columns if col in frame.columns]
    display = frame[existing].copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda value: "" if pd.isna(value) else f"{float(value):.4f}")
    return display.to_string(index=False)


def eta_text(completed: int, total: int, run_start: float) -> str:
    if completed <= 0 or completed >= total:
        return "estimating"
    elapsed = time.perf_counter() - run_start
    return format_duration(elapsed / completed * (total - completed))


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60)
    return f"{int(minutes)}m{int(rem):02d}s"


if __name__ == "__main__":
    main()
