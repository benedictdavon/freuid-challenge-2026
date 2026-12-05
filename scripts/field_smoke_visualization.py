from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont


EXPERIMENT = "E015_field_aware_detector_sam_crop_embedding_probe"
DEFAULT_REGIONS = Path("outputs") / "fields" / EXPERIMENT / "smoke_regions.csv"
DEFAULT_OUTPUT_DIR = Path("reports") / EXPERIMENT / "visualizations"
DEFAULT_SAM_CHECKPOINT = Path("model_weights") / "sam" / "sam_vit_l_0b3195.pth"


COLORS = {
    "face_box": (255, 70, 70),
    "sam3_face_box": (255, 70, 70),
    "photo_fallback_box": (70, 145, 255),
    "sam3_portrait_photo_box": (70, 145, 255),
    "document_panel_box": (255, 185, 70),
    "sam3_title_box": (255, 185, 70),
    "stamp_candidate_box": (170, 90, 255),
    "sam3_stamp_or_seal_box": (170, 90, 255),
    "border_candidate_box": (80, 220, 140),
    "sam3_document_border_box": (80, 220, 140),
    "text_box": (255, 235, 80),
    "text_group_box": (255, 235, 80),
    "sam3_text_field_box": (255, 235, 80),
    "sam3_signature_box": (245, 120, 35),
    "sam3_flag_box": (60, 190, 220),
    "sam3_logo_or_emblem_box": (190, 120, 255),
    "sam3_machine_code_box": (120, 220, 120),
    "sam3_security_feature_box": (255, 120, 190),
    "sam3_portrait_identity_box": (255, 70, 70),
    "sam3_signature_region_box": (245, 120, 35),
    "sam3_text_header_box": (255, 185, 70),
    "sam3_official_symbol_box": (190, 120, 255),
    "sam3_security_background_box": (255, 120, 190),
}


def main() -> None:
    args = parse_args()
    regions = pd.read_csv(args.regions_csv, dtype={"id": str})
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictor = build_mask_predictor(args) if args.with_sam_masks else None

    image_paths: list[Path] = []
    run_start = time.perf_counter()
    grouped = list(regions.groupby(["fold", "id"], sort=True))
    for index, ((_fold, image_id), frame) in enumerate(grouped, start=1):
        image_path = Path(str(frame.iloc[0]["image_path"]))
        print(f"- visualizing {image_path.name} [{index}/{len(grouped)}] eta={eta_text(index - 1, len(grouped), run_start)}", flush=True)
        output_path = output_dir / f"fold{int(frame.iloc[0]['fold'])}_{image_id}.jpg"
        visualize_image(
            image_path=image_path,
            frame=frame,
            output_path=output_path,
            predictor=predictor,
            max_side=args.max_side,
        )
        image_paths.append(output_path)

    for fold, fold_frame in regions.groupby("fold", sort=True):
        paths = [output_dir / f"fold{int(fold)}_{image_id}.jpg" for image_id in fold_frame["id"].drop_duplicates()]
        make_contact_sheet(paths, output_dir / f"fold{int(fold)}_contact_sheet.jpg", thumb_width=args.contact_thumb_width)
    make_contact_sheet(image_paths, output_dir / "fold0_fold4_contact_sheet.jpg", thumb_width=args.contact_thumb_width)
    write_index(output_dir, image_paths)
    print(f"- wrote {len(image_paths)} visualizations to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize E015 smoke detector and SAM results.")
    parser.add_argument("--regions-csv", default=str(DEFAULT_REGIONS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--sam-checkpoint", default=str(DEFAULT_SAM_CHECKPOINT))
    parser.add_argument("--sam-model-type", default="vit_l")
    parser.add_argument("--sam-backend", choices=["vit_l", "sam3_hf", "none"], default="vit_l")
    parser.add_argument("--sam3-model-id", default="facebook/sam3")
    parser.add_argument("--with-sam-masks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-side", type=int, default=1400)
    parser.add_argument("--contact-thumb-width", type=int, default=420)
    return parser.parse_args()


def build_mask_predictor(args: argparse.Namespace):
    if args.sam_backend == "none":
        return None
    if args.sam_backend == "sam3_hf":
        return Sam3HFMaskPredictor(args.sam3_model_id)
    return SamVitMaskPredictor(Path(args.sam_checkpoint), args.sam_model_type)


def build_sam_predictor(checkpoint_path: Path, model_type: str):
    if not checkpoint_path.exists():
        print(f"- SAM checkpoint missing; mask overlay disabled: {checkpoint_path}", flush=True)
        return None
    from segment_anything import SamPredictor, sam_model_registry

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
    sam.to(device=device)
    return SamPredictor(sam)


class SamVitMaskPredictor:
    def __init__(self, checkpoint_path: Path, model_type: str) -> None:
        self.predictor = build_sam_predictor(checkpoint_path, model_type)

    def set_image(self, image: Image.Image) -> None:
        if self.predictor is not None:
            self.predictor.set_image(np.asarray(image.convert("RGB")))

    def predict_mask(self, row: dict[str, object]) -> np.ndarray | None:
        if self.predictor is None:
            return None
        box = np.asarray([float(row["box_x1"]), float(row["box_y1"]), float(row["box_x2"]), float(row["box_y2"])], dtype=np.float32)
        try:
            masks, scores, _logits = self.predictor.predict(box=box, multimask_output=True)
        except Exception as exc:
            print(f"- SAM mask visualization failed for {row.get('id')}: {exc}", flush=True)
            return None
        if len(masks) == 0:
            return None
        return masks[int(np.argmax(scores))].astype(bool)


class Sam3HFMaskPredictor:
    def __init__(self, model_id: str) -> None:
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"- loading SAM3 HF visualization model `{model_id}` on {self.device}", flush=True)
        self.processor = Sam3Processor.from_pretrained(model_id, token=True)
        self.model = Sam3Model.from_pretrained(model_id, token=True, torch_dtype=self.dtype).to(self.device).eval()
        self.image: Image.Image | None = None

    def set_image(self, image: Image.Image) -> None:
        self.image = image.convert("RGB")

    def predict_mask(self, row: dict[str, object]) -> np.ndarray | None:
        if self.image is None:
            return None
        box = [float(row["box_x1"]), float(row["box_y1"]), float(row["box_x2"]), float(row["box_y2"])]
        try:
            inputs = self.processor(images=self.image, input_boxes=[[box]], input_boxes_labels=[[1]], return_tensors="pt")
            inputs = {
                key: value.to(device=self.device, dtype=self.dtype)
                if self.torch.is_tensor(value) and value.is_floating_point()
                else value.to(self.device)
                if hasattr(value, "to")
                else value
                for key, value in inputs.items()
            }
            with self.torch.inference_mode():
                outputs = self.model(**inputs)
            masks = outputs.pred_masks.detach().float().cpu()
            if masks.numel() == 0:
                return None
            mask_index = 0
            if outputs.pred_logits is not None:
                logits = outputs.pred_logits.detach().float().cpu().reshape(-1)
                mask_index = int(self.torch.argmax(logits).item())
            mask = masks.reshape(-1, masks.shape[-2], masks.shape[-1])[mask_index].numpy()
            mask_image = Image.fromarray((mask > 0.0).astype(np.uint8) * 255, mode="L").resize(self.image.size, Image.Resampling.NEAREST)
            return np.asarray(mask_image, dtype=np.uint8) > 0
        except Exception as exc:
            print(f"- SAM3 mask visualization failed for {row.get('id')}: {exc}", flush=True)
            return None


def visualize_image(*, image_path: Path, frame: pd.DataFrame, output_path: Path, predictor: object | None, max_side: int) -> None:
    with Image.open(image_path) as image:
        original = image.convert("RGB")
    scale = min(1.0, float(max_side) / max(original.size))
    review_size = (max(1, int(round(original.width * scale))), max(1, int(round(original.height * scale))))
    left = original.resize(review_size, Image.Resampling.BILINEAR)
    right = left.copy()

    masks = []
    if predictor is not None:
        predictor.set_image(original)
        for row in frame.to_dict(orient="records"):
            if not should_overlay_mask(row):
                continue
            mask = predictor.predict_mask(row)
            if mask is not None:
                masks.append((mask, row))
    right = overlay_masks(right, masks, scale)
    draw = ImageDraw.Draw(right)
    for row in frame.to_dict(orient="records"):
        draw_region(draw, row, scale)

    title_height = 34
    canvas = Image.new("RGB", (left.width + right.width, left.height + title_height), (245, 245, 245))
    canvas.paste(left, (0, title_height))
    canvas.paste(right, (left.width, title_height))
    title_draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    title_draw.text((10, 10), "Original", fill=(20, 20, 20), font=font)
    title_draw.text((left.width + 10, 10), "Detector boxes + SAM face mask overlay", fill=(20, 20, 20), font=font)
    canvas.save(output_path, quality=92)


def overlay_masks(image: Image.Image, masks: list[tuple[np.ndarray, dict[str, object]]], scale: float) -> Image.Image:
    if not masks:
        return image
    rgba = image.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    for mask, row in masks:
        color = COLORS.get(str(row.get("region_type")), (255, 70, 70))
        mask_image = Image.fromarray((mask.astype(np.uint8) * 150), mode="L")
        if scale != 1.0:
            mask_image = mask_image.resize(rgba.size, Image.Resampling.NEAREST)
        color_layer = Image.new("RGBA", rgba.size, (*color, 0))
        color_layer.putalpha(mask_image)
        overlay = Image.alpha_composite(overlay, color_layer)
    return Image.alpha_composite(rgba, overlay).convert("RGB")


def should_overlay_mask(row: dict[str, object]) -> bool:
    region_type = str(row.get("region_type", ""))
    if region_type in {"face_box", "sam3_face_box"}:
        return True
    if region_type == "sam3_portrait_identity_box" and str(row.get("prompt", "")) == "face":
        return True
    return False


def draw_region(draw: ImageDraw.ImageDraw, row: dict[str, object], scale: float) -> None:
    region_type = str(row["region_type"])
    color = COLORS.get(region_type, (255, 255, 255))
    x1 = float(row["box_x1"]) * scale
    y1 = float(row["box_y1"]) * scale
    x2 = float(row["box_x2"]) * scale
    y2 = float(row["box_y2"]) * scale
    width = 4 if should_overlay_mask(row) else 2
    for offset in range(width):
        draw.rectangle((x1 - offset, y1 - offset, x2 + offset, y2 + offset), outline=color)
    label = format_region_label(row, region_type)
    label_y = max(0.0, y1 - 12)
    draw.rectangle((x1, label_y, x1 + min(360, 7 * len(label)), label_y + 12), fill=(0, 0, 0))
    draw.text((x1 + 2, label_y + 1), label, fill=color, font=ImageFont.load_default())


def format_region_label(row: dict[str, object], region_type: str) -> str:
    concept = str(row.get("concept_group", "") or row.get("detector_stage", "") or "detector")
    prompt = str(row.get("prompt", "") or "")
    rank = row.get("selected_rank", "")
    rank_text = ""
    if rank != "" and not pd.isna(rank):
        rank_text = f"#{int(float(rank))}"
    if prompt:
        return f"{concept}:{prompt}{rank_text}"
    return f"{concept}:{region_type}{rank_text}"


def make_contact_sheet(paths: list[Path], output_path: Path, *, thumb_width: int) -> None:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return
    thumbs: list[Image.Image] = []
    for path in existing:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        scale = thumb_width / rgb.width
        thumbs.append(rgb.resize((thumb_width, max(1, int(round(rgb.height * scale)))), Image.Resampling.BILINEAR))
    cols = 2
    rows = int(np.ceil(len(thumbs) / cols))
    cell_height = max(thumb.height for thumb in thumbs)
    sheet = Image.new("RGB", (cols * thumb_width, rows * cell_height), (245, 245, 245))
    for idx, thumb in enumerate(thumbs):
        x = (idx % cols) * thumb_width
        y = (idx // cols) * cell_height
        sheet.paste(thumb, (x, y))
    sheet.save(output_path, quality=90)


def write_index(output_dir: Path, image_paths: list[Path]) -> None:
    lines = [
        f"# {EXPERIMENT} Smoke Visualizations",
        "",
        "These are local visual review artifacts generated from train smoke images.",
        "They contain downscaled original images next to annotated overlays; no raw crops or raw masks are exported.",
        "",
        "- `fold0_contact_sheet.jpg`",
        "- `fold1_contact_sheet.jpg`",
        "- `fold2_contact_sheet.jpg`",
        "- `fold3_contact_sheet.jpg`",
        "- `fold4_contact_sheet.jpg`",
        "- `fold0_fold4_contact_sheet.jpg`",
        "",
        "## Per-Image Files",
    ]
    lines.extend(f"- `{path.name}`" for path in image_paths)
    (output_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
