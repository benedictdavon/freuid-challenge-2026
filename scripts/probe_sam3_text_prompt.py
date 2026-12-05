from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor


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


def main() -> None:
    image_path = Path("data/train/00083e9c305b467b9a414eb96c05e877.jpeg")
    with Image.open(image_path) as file:
        image = file.convert("RGB")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = Sam3Processor.from_pretrained("facebook/sam3", token=True)
    model = Sam3Model.from_pretrained("facebook/sam3", token=True, torch_dtype=dtype).to(device).eval()
    for prompt in PROMPTS:
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        inputs = {
            key: value.to(device=device, dtype=dtype)
            if torch.is_tensor(value) and value.is_floating_point()
            else value.to(device)
            if hasattr(value, "to")
            else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            outputs = model(**inputs)
        processed = processor.post_process_object_detection(outputs, threshold=0.2, target_sizes=[image.size[::-1]])
        print("PROMPT", prompt)
        print(processed)


if __name__ == "__main__":
    main()
