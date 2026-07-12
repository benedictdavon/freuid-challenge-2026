"""Exact frozen E002/E005d evaluation preprocessing."""

from __future__ import annotations

from collections.abc import Callable

from PIL import Image
from torchvision import transforms

from .constants import CENTER_CROP_FRACTION, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def center_crop_fraction(
    image: Image.Image, fraction: float = CENTER_CROP_FRACTION
) -> Image.Image:
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"center crop fraction must be in (0, 1], got {fraction}.")
    width, height = image.size
    crop_width = max(1, int(round(width * fraction)))
    crop_height = max(1, int(round(height * fraction)))
    left = max(0, (width - crop_width) // 2)
    top = max(0, (height - crop_height) // 2)
    return image.crop((left, top, left + crop_width, top + crop_height))


class CenterCropFraction:
    def __init__(self, fraction: float = CENTER_CROP_FRACTION) -> None:
        self.fraction = float(fraction)

    def __call__(self, image: Image.Image) -> Image.Image:
        return center_crop_fraction(image, self.fraction)


def build_transform(*, center_crop: bool = False) -> Callable[[Image.Image], object]:
    operations: list[Callable[..., object]] = []
    if center_crop:
        operations.append(CenterCropFraction())
    operations.extend(
        [
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)
