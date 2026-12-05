from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.fields.field_features import Box, clip_box
from freuid.fields.sam3_feature_extraction import (
    derive_image_features,
    make_raw_box_row,
    make_timing_row,
    raw_columns,
    select_group_boxes,
    timing_columns,
)
from freuid.fields.sam3_prompt_policy import FAST_PROMPTS, group_for_prompt
from freuid.pipeline import resolve_image_path


EXPERIMENT = "E015B_selective_sam3_rescoring_probe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fast-prompt SAM3 extraction on selected E015B gated rows.")
    parser.add_argument("--manifest", default=str(Path("outputs") / "fields" / EXPERIMENT / "gated_manifest_fold0_fold4.csv"))
    parser.add_argument("--train-csv", default=str(Path("data") / "train_labels.csv"))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--gate-name", default="G6")
    parser.add_argument("--model-id", default="facebook/sam3")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--max-boxes-per-prompt", type=int, default=5)
    parser.add_argument("--min-area-ratio", type=float, default=0.0005)
    parser.add_argument("--near-full-area-ratio", type=float, default=0.95)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-total-selected", type=int, default=8)
    parser.add_argument("--prompt-batch-size", type=int, default=1)
    parser.add_argument("--output-dir", default=str(Path("outputs") / "fields" / EXPERIMENT))
    parser.add_argument("--report-dir", default=str(Path("reports") / EXPERIMENT))
    parser.add_argument("--progress-log", default="")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    progress_log = Path(args.progress_log) if args.progress_log else output_dir / "gated_sam3_progress.log"
    args.progress_log = str(progress_log)

    sample = load_selected_sample(Path(args.manifest), Path(args.train_csv), args.gate_name)
    logger = ProgressLogger(progress_log)
    try:
        detector = Sam3FastPromptDetector(
            args.model_id,
            threshold=args.threshold,
            max_boxes_per_prompt=args.max_boxes_per_prompt,
            prompt_batch_size=args.prompt_batch_size,
            cpu=args.cpu,
            logger=logger,
        )
        raw_frame, timing_frame = detector.detect_sample(sample, data_root=Path(args.data_root))
    finally:
        logger.close()
    raw_frame, selected_frame = select_group_boxes(
        raw_frame,
        min_area_ratio=args.min_area_ratio,
        near_full_area_ratio=args.near_full_area_ratio,
        nms_iou=args.nms_iou,
        max_total_selected=args.max_total_selected,
    )
    feature_frame = derive_image_features(sample, raw_frame, selected_frame, timing_frame)

    raw_path = output_dir / "gated_sam3_raw_boxes.csv"
    selected_path = output_dir / "gated_sam3_selected_boxes.csv"
    feature_path = output_dir / "gated_sam3_image_features.csv"
    timing_path = output_dir / "gated_sam3_prompt_runtime.csv"
    raw_frame.to_csv(raw_path, index=False)
    selected_frame.to_csv(selected_path, index=False)
    feature_frame.to_csv(feature_path, index=False)
    timing_frame.to_csv(timing_path, index=False)
    write_report(report_dir / "gated_sam3_feature_report.md", args, sample, raw_frame, selected_frame, feature_frame, timing_frame)
    print(f"raw_boxes={raw_path}", flush=True)
    print(f"selected_boxes={selected_path}", flush=True)
    print(f"image_features={feature_path}", flush=True)


class ProgressLogger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = path.open("a", encoding="utf-8")
        self.info(f"== SAM3 gated extraction progress log: {time.strftime('%Y-%m-%d %H:%M:%S')} ==")

    def info(self, message: str) -> None:
        print(message, flush=True)
        self.file.write(message + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def load_selected_sample(manifest_path: Path, train_csv: Path, gate_name: str) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path, dtype={"id": str})
    if manifest.empty:
        raise ValueError(f"Manifest has no rows: {manifest_path}")
    selected = manifest.loc[(manifest["selected_for_sam3"].astype(bool)) & (manifest["gate_name"].astype(str) == gate_name)].copy()
    if selected.empty:
        fallback = manifest.loc[manifest["selected_for_sam3"].astype(bool)].copy()
        if fallback.empty:
            raise ValueError(f"No rows selected for SAM3 in {manifest_path}")
        selected = fallback
    selected = selected.drop_duplicates("id").reset_index(drop=True)
    metadata = pd.read_csv(train_csv, dtype={"id": str})[["id", "image_path", "type", "is_digital"]]
    sample = selected.merge(metadata, on="id", how="left", validate="one_to_one")
    if sample["image_path"].isna().any():
        missing = sample.loc[sample["image_path"].isna(), "id"].head(5).tolist()
        raise ValueError(f"Missing image_path for ids: {missing}")
    sample["gate_name"] = sample["gate_name"].astype(str)
    return sample


class Sam3FastPromptDetector:
    def __init__(
        self,
        model_id: str,
        *,
        threshold: float,
        max_boxes_per_prompt: int,
        prompt_batch_size: int,
        cpu: bool,
        logger: ProgressLogger,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.threshold = float(threshold)
        self.max_boxes_per_prompt = int(max_boxes_per_prompt)
        self.prompt_batch_size = max(1, int(prompt_batch_size))
        self.logger = logger
        self.log(f"- loading SAM3 fast prompt detector `{model_id}` on {self.device} dtype={self.dtype} prompt_batch_size={self.prompt_batch_size}")
        self.processor = Sam3Processor.from_pretrained(model_id, token=True)
        self.model = Sam3Model.from_pretrained(model_id, token=True, torch_dtype=self.dtype).to(self.device).eval()

    def log(self, message: str) -> None:
        self.logger.info(message)

    def detect_sample(self, sample: pd.DataFrame, *, data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows: list[dict[str, Any]] = []
        timings: list[dict[str, Any]] = []
        records = sample.to_dict(orient="records")
        total_work = len(records) * len(FAST_PROMPTS)
        completed = 0
        raw_box_id = 0
        run_start = time.perf_counter()
        for image_index, record in enumerate(records, start=1):
            image_path = resolve_image_path(data_root, str(record["image_path"]))
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
            self.log(
                f"- running SAM3 fast prompts on image {image_path.name} [{image_index}/{len(records)}] eta={eta_text(completed, total_work, run_start)}",
            )
            for prompt_batch in chunks(list(FAST_PROMPTS), self.prompt_batch_size):
                batch_start_completed = completed
                prompt_start = time.perf_counter()
                self.log(
                    f"- running SAM3 prompt batch {prompt_batch} on {image_path.name} [{completed + 1}-{completed + len(prompt_batch)}/{total_work}] eta={eta_text(completed, total_work, run_start)}"
                )
                try:
                    batch_detections = self.detect_prompt_batch(image, prompt_batch)
                    runtime_ms = float((time.perf_counter() - prompt_start) * 1000.0)
                    per_prompt_runtime_ms = runtime_ms / max(1, len(prompt_batch))
                    for prompt, detections in zip(prompt_batch, batch_detections):
                        group = group_for_prompt(prompt)
                        completed += 1
                        for rank, (score, box) in enumerate(detections, start=1):
                            clipped = clip_box(box, image.width, image.height)
                            if clipped is None:
                                continue
                            rows.append(
                                make_raw_box_row(
                                    raw_box_id=raw_box_id,
                                    record=record,
                                    width=image.width,
                                    height=image.height,
                                    prompt=prompt,
                                    alias_rank=rank,
                                    score=score,
                                    box=clipped,
                                    runtime_ms=per_prompt_runtime_ms,
                                )
                            )
                            raw_box_id += 1
                        timings.append(make_timing_row(record, prompt, per_prompt_runtime_ms, len(detections)))
                        self.log(
                            f"- finished SAM3 alias `{prompt}` group={group.name} raw_regions={len(detections)} batch_elapsed={format_duration(runtime_ms / 1000.0)} eta={eta_text(completed, total_work, run_start)}"
                        )
                except Exception as exc:
                    if len(prompt_batch) == 1:
                        completed += 1
                        runtime_ms = float((time.perf_counter() - prompt_start) * 1000.0)
                        timings.append(make_timing_row(record, prompt_batch[0], runtime_ms, 0, str(exc)))
                        self.log(f"- SAM3 alias `{prompt_batch[0]}` failed: {exc}")
                    else:
                        self.log(f"- SAM3 prompt batch failed after {format_duration(time.perf_counter() - prompt_start)}; falling back to single prompts: {exc}")
                        if self.device == "cuda":
                            torch.cuda.empty_cache()
                        for prompt in prompt_batch:
                            completed += 1
                            single_start = time.perf_counter()
                            try:
                                detections = self.detect_prompt_batch(image, [prompt])[0]
                                runtime_ms = float((time.perf_counter() - single_start) * 1000.0)
                                for rank, (score, box) in enumerate(detections, start=1):
                                    clipped = clip_box(box, image.width, image.height)
                                    if clipped is None:
                                        continue
                                    rows.append(
                                        make_raw_box_row(
                                            raw_box_id=raw_box_id,
                                            record=record,
                                            width=image.width,
                                            height=image.height,
                                            prompt=prompt,
                                            alias_rank=rank,
                                            score=score,
                                            box=clipped,
                                            runtime_ms=runtime_ms,
                                        )
                                    )
                                    raw_box_id += 1
                                timings.append(make_timing_row(record, prompt, runtime_ms, len(detections)))
                                self.log(
                                    f"- finished fallback SAM3 alias `{prompt}` raw_regions={len(detections)} elapsed={format_duration(runtime_ms / 1000.0)} eta={eta_text(completed, total_work, run_start)}"
                                )
                            except Exception as fallback_exc:
                                runtime_ms = float((time.perf_counter() - single_start) * 1000.0)
                                timings.append(make_timing_row(record, prompt, runtime_ms, 0, str(fallback_exc)))
                                self.log(f"- fallback SAM3 alias `{prompt}` failed: {fallback_exc}")
                if completed == batch_start_completed:
                    completed += len(prompt_batch)
        raw_frame = pd.DataFrame(rows, columns=raw_columns()) if rows else pd.DataFrame(columns=raw_columns())
        timing_frame = pd.DataFrame(timings, columns=timing_columns()) if timings else pd.DataFrame(columns=timing_columns())
        return raw_frame, timing_frame

    def detect_prompt_batch(self, image: Image.Image, prompts: list[str]) -> list[list[tuple[float, Box]]]:
        inputs = self.processor(images=[image] * len(prompts), text=prompts, return_tensors="pt")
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
        processed_batch = self.processor.post_process_object_detection(outputs, threshold=self.threshold, target_sizes=[image.size[::-1]] * len(prompts))
        results: list[list[tuple[float, Box]]] = []
        for processed in processed_batch:
            scores = processed["scores"].detach().float().cpu().tolist()
            boxes = processed["boxes"].detach().float().cpu().tolist()
            ranked = sorted(zip(scores, boxes), key=lambda item: item[0], reverse=True)[: self.max_boxes_per_prompt]
            results.append([(float(score), Box(float(box[0]), float(box[1]), float(box[2]), float(box[3]))) for score, box in ranked])
        return results


def write_report(
    path: Path,
    args: argparse.Namespace,
    sample: pd.DataFrame,
    raw_frame: pd.DataFrame,
    selected_frame: pd.DataFrame,
    feature_frame: pd.DataFrame,
    timing_frame: pd.DataFrame,
) -> None:
    error_count = int(timing_frame["error_flag"].astype(bool).sum()) if len(timing_frame) else 0
    runtime_minutes = float(timing_frame["runtime_ms"].astype(float).sum() / 60000.0) if len(timing_frame) else 0.0
    lines = [
        "# E015B Gated SAM3 Feature Report",
        "",
        "Fast-prompt SAM3 ran only on selected gated fold0/fold4 validation rows. This phase exports numeric boxes/features only; no crops, masks, heatmaps, visualizations, public-test inference, submissions, or neural training were run.",
        "",
        f"- Model: `{args.model_id}`",
        f"- Gate requested: `{args.gate_name}`",
        f"- Images: `{len(sample)}`",
        f"- Fast prompts per image: `{len(FAST_PROMPTS)}`",
        f"- Prompt batch size: `{args.prompt_batch_size}`",
        f"- Raw boxes: `{len(raw_frame)}`",
        f"- Selected boxes: `{len(selected_frame)}`",
        f"- Feature rows: `{len(feature_frame)}`",
        f"- Runtime minutes after model load: `{runtime_minutes:.2f}`",
        f"- Prompt errors: `{error_count}`",
        f"- Progress log: `{args.progress_log}`",
        "",
        "## Fast Prompts",
        "",
        ", ".join(f"`{prompt}`" for prompt in FAST_PROMPTS),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def chunks(values: list[str], size: int) -> list[list[str]]:
    size = max(1, int(size))
    return [values[index : index + size] for index in range(0, len(values), size)]


if __name__ == "__main__":
    main()
