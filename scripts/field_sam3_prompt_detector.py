from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from freuid.fields.field_features import Box, box_area_ratio, box_aspect_ratio, clip_box
from freuid.pipeline import resolve_image_path


EXPERIMENT = "E015_field_aware_detector_sam_crop_embedding_probe"
DEFAULT_OUTPUT = Path("outputs") / "fields" / EXPERIMENT / "sam3_prompt_detector_regions.csv"
DEFAULT_REPORT = Path("reports") / EXPERIMENT / "sam3_prompt_detector.md"
PROMPTS = [
    "face",
    "portrait photo",
    "text field",
    "document title",
    "signature",
    "stamp",
    "seal",
    "flag",
    "logo",
    "emblem",
    "barcode",
    "QR code",
    "watermark",
    "security pattern",
    "document border",
]
PROMPT_REGION_TYPES = {
    "face": "sam3_face_box",
    "portrait photo": "sam3_portrait_photo_box",
    "text field": "sam3_text_field_box",
    "document title": "sam3_title_box",
    "signature": "sam3_signature_box",
    "stamp": "sam3_stamp_or_seal_box",
    "seal": "sam3_stamp_or_seal_box",
    "flag": "sam3_flag_box",
    "logo": "sam3_logo_or_emblem_box",
    "emblem": "sam3_logo_or_emblem_box",
    "barcode": "sam3_machine_code_box",
    "QR code": "sam3_machine_code_box",
    "watermark": "sam3_security_feature_box",
    "security pattern": "sam3_security_feature_box",
    "document border": "sam3_document_border_box",
}


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_csv)
    report_path = Path(args.report_md)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    sample = build_sample(
        data_root=Path(args.data_root),
        train_csv=Path(args.train_csv),
        split_dir=Path(args.split_dir),
        folds=args.folds,
        rows_per_fold=args.rows_per_fold,
    )
    detector = Sam3PromptDetector(args.model_id, threshold=args.threshold, max_boxes_per_prompt=args.max_boxes_per_prompt, cpu=args.cpu)
    rows = detector.detect_sample(sample, data_root=Path(args.data_root))
    frame = pd.DataFrame(rows)
    frame.to_csv(output_path, index=False)
    write_report(report_path, frame, sample, output_path, args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SAM3 as a text-prompt field detector without layout fallback boxes.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--train-csv", default="data/train_labels.csv")
    parser.add_argument("--split-dir", default="outputs/splits")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--rows-per-fold", type=int, default=10)
    parser.add_argument("--model-id", default="facebook/sam3")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--max-boxes-per-prompt", type=int, default=3)
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report-md", default=str(DEFAULT_REPORT))
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


class Sam3PromptDetector:
    def __init__(self, model_id: str, *, threshold: float, max_boxes_per_prompt: int, cpu: bool) -> None:
        self.device = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.threshold = threshold
        self.max_boxes_per_prompt = max_boxes_per_prompt
        print(f"- loading SAM3 prompt detector `{model_id}` on {self.device}", flush=True)
        self.processor = Sam3Processor.from_pretrained(model_id, token=True)
        self.model = Sam3Model.from_pretrained(model_id, token=True, torch_dtype=self.dtype).to(self.device).eval()

    def detect_sample(self, sample: pd.DataFrame, *, data_root: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        records = sample.to_dict(orient="records")
        total_work = len(records) * len(PROMPTS)
        completed = 0
        run_start = time.perf_counter()
        for image_index, record in enumerate(records, start=1):
            image_path = resolve_image_path(data_root, str(record["image_path"]))
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
            print(f"- SAM3 detector image {image_path.name} [{image_index}/{len(records)}] eta={eta_text(completed, total_work, run_start)}", flush=True)
            for prompt in PROMPTS:
                completed += 1
                prompt_start = time.perf_counter()
                print(f"- running SAM3 prompt `{prompt}` on {image_path.name} [{completed}/{total_work}] eta={eta_text(completed - 1, total_work, run_start)}", flush=True)
                try:
                    detections = self.detect_prompt(image, prompt)
                    for score, box in detections:
                        clipped = clip_box(box, image.width, image.height)
                        if clipped is None:
                            continue
                        area_ratio = box_area_ratio(clipped, image.width, image.height)
                        if area_ratio <= 0.0001 or area_ratio > 0.98:
                            continue
                        rows.append(
                            {
                                "id": str(record["id"]),
                                "fold": int(record["fold"]),
                                "label": int(record["label"]),
                                "image_path": str(image_path),
                                "width": int(image.width),
                                "height": int(image.height),
                                "detector_stage": "sam3_hf_text_prompt",
                                "region_type": PROMPT_REGION_TYPES[prompt],
                                "prompt": prompt,
                                "box_x1": float(clipped.x1),
                                "box_y1": float(clipped.y1),
                                "box_x2": float(clipped.x2),
                                "box_y2": float(clipped.y2),
                                "box_confidence": float(score),
                                "sam_used": True,
                                "sam_success": True,
                                "refined_x1": float(clipped.x1),
                                "refined_y1": float(clipped.y1),
                                "refined_x2": float(clipped.x2),
                                "refined_y2": float(clipped.y2),
                                "mask_area_ratio": 0.0,
                                "region_area_ratio": float(area_ratio),
                                "region_aspect_ratio": float(box_aspect_ratio(clipped)),
                                "runtime_ms": float((time.perf_counter() - prompt_start) * 1000.0),
                                "error_flag": False,
                                "error_message": "",
                            }
                        )
                    print(f"- finished prompt `{prompt}` regions={len(detections)} stage_elapsed={format_duration(time.perf_counter() - prompt_start)} eta={eta_text(completed, total_work, run_start)}", flush=True)
                except Exception as exc:
                    rows.append(error_row(record, image_path, image.width, image.height, prompt, exc, prompt_start))
                    print(f"- prompt `{prompt}` failed: {exc}", flush=True)
        return rows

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


def build_sample(*, data_root: Path, train_csv: Path, split_dir: Path, folds: list[int], rows_per_fold: int) -> pd.DataFrame:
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


def error_row(record: dict[str, Any], image_path: Path, width: int, height: int, prompt: str, exc: Exception, start: float) -> dict[str, Any]:
    return {
        "id": str(record["id"]),
        "fold": int(record["fold"]),
        "label": int(record["label"]),
        "image_path": str(image_path),
        "width": int(width),
        "height": int(height),
        "detector_stage": "sam3_hf_text_prompt",
        "region_type": PROMPT_REGION_TYPES[prompt],
        "prompt": prompt,
        "box_x1": 0.0,
        "box_y1": 0.0,
        "box_x2": 0.0,
        "box_y2": 0.0,
        "box_confidence": 0.0,
        "sam_used": True,
        "sam_success": False,
        "refined_x1": 0.0,
        "refined_y1": 0.0,
        "refined_x2": 0.0,
        "refined_y2": 0.0,
        "mask_area_ratio": 0.0,
        "region_area_ratio": 0.0,
        "region_aspect_ratio": 0.0,
        "runtime_ms": float((time.perf_counter() - start) * 1000.0),
        "error_flag": True,
        "error_message": str(exc),
    }


def write_report(path: Path, frame: pd.DataFrame, sample: pd.DataFrame, output_path: Path, args: argparse.Namespace) -> None:
    rows = len(frame)
    success = int((~frame["error_flag"].astype(bool)).sum()) if rows else 0
    by_prompt = frame.loc[~frame["error_flag"].astype(bool)].groupby(["prompt", "region_type"]).size().reset_index(name="regions") if rows else pd.DataFrame()
    by_fold = frame.loc[~frame["error_flag"].astype(bool)].groupby("fold").agg(images=("id", "nunique"), regions=("id", "size")).reset_index() if rows else pd.DataFrame()
    text = [
        "# SAM3 Text-Prompt Detector Smoke",
        "",
        "This run uses SAM3 as the detector. It does not use PaddleOCR, RetinaFace, or layout fallback proposals.",
        "",
        f"- Model: `{args.model_id}`",
        f"- Folds: `{args.folds}`",
        f"- Rows per fold: `{args.rows_per_fold}`",
        f"- Images: {sample['id'].nunique()}",
        f"- Output rows: {rows}",
        f"- Successful detection rows: {success}",
        f"- Output CSV: `{output_path}`",
        "",
        "## Prompts",
        "```text",
        "\n".join(PROMPTS),
        "```",
        "",
        "## Coverage By Fold",
        "```text",
        by_fold.to_string(index=False) if len(by_fold) else "no rows",
        "```",
        "",
        "## Coverage By Prompt",
        "```text",
        by_prompt.to_string(index=False) if len(by_prompt) else "no rows",
        "```",
    ]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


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
