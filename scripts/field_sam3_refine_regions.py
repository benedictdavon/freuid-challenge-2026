from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from PIL import Image

from freuid.fields.detectors import RegionProposal
from freuid.fields.field_features import Box, box_area_ratio, box_aspect_ratio
from freuid.fields.sam_refinement import Sam3HFBoxRefiner


EXPERIMENT = "E015_field_aware_detector_sam_crop_embedding_probe"
DEFAULT_INPUT = Path("outputs") / "fields" / EXPERIMENT / "smoke_regions.csv"
DEFAULT_OUTPUT = Path("outputs") / "fields" / EXPERIMENT / "smoke_regions_sam3.csv"


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input_csv, dtype={"id": str})
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    refiner = Sam3HFBoxRefiner(args.model_id, device=args.device, fp16=not args.no_fp16)
    rows: list[dict[str, object]] = []
    groups = list(frame.groupby("image_path", sort=False))
    run_start = time.perf_counter()
    total_regions = len(frame)
    completed_regions = 0
    for image_index, (image_path_text, image_rows) in enumerate(groups, start=1):
        image_path = Path(str(image_path_text))
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        print(f"- SAM3 refining image {image_path.name} [{image_index}/{len(groups)}] eta={eta_text(completed_regions, total_regions, run_start)}", flush=True)
        for row in image_rows.to_dict(orient="records"):
            completed_regions += 1
            proposal = RegionProposal(
                detector_stage=str(row["detector_stage"]),
                region_type=str(row["region_type"]),
                box=Box(float(row["box_x1"]), float(row["box_y1"]), float(row["box_x2"]), float(row["box_y2"])),
                confidence=float(row["box_confidence"]),
                error_flag=bool(row.get("error_flag", False)),
                error_message=str(row.get("error_message", "")),
            )
            print(
                f"- running SAM3 HF on {proposal.detector_stage}/{proposal.region_type} "
                f"{image_path.name} [{completed_regions}/{total_regions}] eta={eta_text(completed_regions - 1, total_regions, run_start)}",
                flush=True,
            )
            start = time.perf_counter()
            refinement = refiner.refine(image, proposal)
            out = dict(row)
            out["sam_used"] = bool(refinement.sam_used)
            out["sam_success"] = bool(refinement.sam_success)
            out["refined_x1"] = float(refinement.refined_box.x1)
            out["refined_y1"] = float(refinement.refined_box.y1)
            out["refined_x2"] = float(refinement.refined_box.x2)
            out["refined_y2"] = float(refinement.refined_box.y2)
            out["mask_area_ratio"] = float(refinement.mask_area_ratio)
            out["region_area_ratio"] = float(box_area_ratio(refinement.refined_box, image.width, image.height))
            out["region_aspect_ratio"] = float(box_aspect_ratio(refinement.refined_box))
            out["runtime_ms"] = float((time.perf_counter() - start) * 1000.0)
            out["error_flag"] = bool(row.get("error_flag", False)) or not refinement.sam_success
            out["error_message"] = str(row.get("error_message", "") or refinement.error_message)
            rows.append(out)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"- wrote SAM3-refined regions to {output_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Second-pass SAM3 HF refinement for existing field region CSVs.")
    parser.add_argument("--input-csv", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--model-id", default="facebook/sam3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-fp16", action="store_true")
    return parser.parse_args()


def eta_text(completed: int, total: int, run_start: float) -> str:
    if completed <= 0 or total <= completed:
        return "estimating"
    elapsed = time.perf_counter() - run_start
    seconds = elapsed / completed * (total - completed)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60)
    return f"{int(minutes)}m{int(rem):02d}s"


if __name__ == "__main__":
    main()
