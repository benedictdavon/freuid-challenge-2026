from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor


DEFAULT_IMAGE = Path("data/train/00083e9c305b467b9a414eb96c05e877.jpeg")


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    with Image.open(image_path) as image_file:
        image = image_file.convert("RGB")

    box = parse_box(args.box, image.width, image.height)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.float16 if device == "cuda" and args.fp16 else torch.float32
    print(f"- loading processor `{args.model_id}`", flush=True)
    processor = Sam3Processor.from_pretrained(args.model_id, token=True)
    print(f"- loading model `{args.model_id}` on {device} dtype={dtype}", flush=True)
    model = Sam3Model.from_pretrained(args.model_id, token=True, torch_dtype=dtype).to(device).eval()
    inputs = processor(images=image, input_boxes=[[box]], input_boxes_labels=[[1]], return_tensors="pt")
    inputs = {
        key: value.to(device=device, dtype=dtype) if torch.is_tensor(value) and value.is_floating_point() else value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }
    print(f"- running SAM3 box prompt on {image_path} box={box}", flush=True)
    with torch.inference_mode():
        outputs = model(**inputs)
    masks = outputs.pred_masks.detach().float().cpu()
    logits = outputs.pred_logits.detach().float().cpu() if outputs.pred_logits is not None else None
    presence = outputs.presence_logits.detach().float().cpu() if outputs.presence_logits is not None else None
    mask_stats = {
        "shape": tuple(masks.shape),
        "min": float(masks.min()),
        "max": float(masks.max()),
        "mean": float(masks.mean()),
        "area_gt_0": float((masks > 0).float().mean()),
        "area_gt_0p5": float((masks > 0.5).float().mean()),
    }
    print(f"- pred_masks: {mask_stats}")
    if logits is not None:
        print(f"- pred_logits shape={tuple(logits.shape)} min={float(logits.min()):.6f} max={float(logits.max()):.6f}")
    if presence is not None:
        print(f"- presence_logits shape={tuple(presence.shape)} values={presence.flatten().tolist()[:8]}")
    print("- SAM3 HF verification completed without exporting raw masks/images/crops.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify gated Hugging Face SAM3 box-prompt loading/inference.")
    parser.add_argument("--model-id", default="facebook/sam3")
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--box", default=None, help="Pixel box x1,y1,x2,y2. Defaults to a center box.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def parse_box(value: str | None, width: int, height: int) -> list[float]:
    if value:
        parts = [float(part.strip()) for part in value.split(",")]
        if len(parts) != 4:
            raise ValueError("--box must contain exactly four comma-separated values: x1,y1,x2,y2")
        return parts
    return [0.25 * width, 0.25 * height, 0.75 * width, 0.75 * height]


if __name__ == "__main__":
    main()
