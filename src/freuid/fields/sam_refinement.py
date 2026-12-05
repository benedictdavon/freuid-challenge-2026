from __future__ import annotations

from dataclasses import dataclass
from importlib import util as importlib_util
from pathlib import Path

import numpy as np
from PIL import Image

from freuid.fields.detectors import RegionProposal
from freuid.fields.field_features import Box


@dataclass(frozen=True)
class SamRefinementResult:
    sam_used: bool
    sam_success: bool
    refined_box: Box
    mask_area_ratio: float
    error_message: str = ""


def sam_available() -> bool:
    return importlib_util.find_spec("segment_anything") is not None or importlib_util.find_spec("mobile_sam") is not None


class NoOpSamRefiner:
    """Detector-only fallback that preserves boxes and records SAM as skipped."""

    def refine(self, image: Image.Image, proposal: RegionProposal) -> SamRefinementResult:
        del image
        return SamRefinementResult(
            sam_used=False,
            sam_success=False,
            refined_box=proposal.box,
            mask_area_ratio=0.0,
            error_message="SAM unavailable; used detector box unchanged.",
        )


class SamBoxRefiner:
    def __init__(self, checkpoint_path: Path, *, model_type: str = "vit_l", device: str = "cpu") -> None:
        from segment_anything import SamPredictor, sam_model_registry

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_path}")
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
        sam.to(device=device)
        self.predictor = SamPredictor(sam)
        self._image_key: tuple[int, int, int] | None = None

    def refine(self, image: Image.Image, proposal: RegionProposal) -> SamRefinementResult:
        rgb = np.asarray(image.convert("RGB"))
        key = (id(image), rgb.shape[0], rgb.shape[1])
        if self._image_key != key:
            self.predictor.set_image(rgb)
            self._image_key = key
        input_box = np.asarray([proposal.box.x1, proposal.box.y1, proposal.box.x2, proposal.box.y2], dtype=np.float32)
        try:
            masks, scores, _logits = self.predictor.predict(box=input_box, multimask_output=True)
            if len(masks) == 0:
                return SamRefinementResult(True, False, proposal.box, 0.0, "SAM returned no masks.")
            mask = masks[int(np.argmax(scores))].astype(bool)
            ys, xs = np.where(mask)
            if len(xs) == 0 or len(ys) == 0:
                return SamRefinementResult(True, False, proposal.box, 0.0, "SAM mask was empty.")
            refined = Box(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            return SamRefinementResult(True, True, refined, float(mask.mean()), "")
        except Exception as exc:
            return SamRefinementResult(True, False, proposal.box, 0.0, f"SAM failed: {exc}")


class Sam3HFBoxRefiner:
    def __init__(self, model_id: str = "facebook/sam3", *, device: str = "cpu", fp16: bool = True) -> None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device == "cuda" and fp16 else torch.float32
        self.processor = Sam3Processor.from_pretrained(model_id, token=True)
        self.model = Sam3Model.from_pretrained(model_id, token=True, torch_dtype=self.dtype).to(device).eval()

    def refine(self, image: Image.Image, proposal: RegionProposal) -> SamRefinementResult:
        box = [float(proposal.box.x1), float(proposal.box.y1), float(proposal.box.x2), float(proposal.box.y2)]
        try:
            inputs = self.processor(images=image.convert("RGB"), input_boxes=[[box]], input_boxes_labels=[[1]], return_tensors="pt")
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
                return SamRefinementResult(True, False, proposal.box, 0.0, "SAM3 returned no masks.")
            mask_index = 0
            if outputs.pred_logits is not None:
                logits = outputs.pred_logits.detach().float().cpu().reshape(-1)
                mask_index = int(self.torch.argmax(logits).item())
            mask = masks.reshape(-1, masks.shape[-2], masks.shape[-1])[mask_index].numpy()
            mask_image = Image.fromarray((mask > 0.0).astype(np.uint8) * 255, mode="L").resize(image.size, Image.Resampling.NEAREST)
            mask_bool = np.asarray(mask_image, dtype=np.uint8) > 0
            ys, xs = np.where(mask_bool)
            if len(xs) == 0 or len(ys) == 0:
                return SamRefinementResult(True, False, proposal.box, 0.0, "SAM3 mask was empty.")
            refined = Box(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            return SamRefinementResult(True, True, refined, float(mask_bool.mean()), "")
        except Exception as exc:
            return SamRefinementResult(True, False, proposal.box, 0.0, f"SAM3 failed: {exc}")
