from __future__ import annotations

from PIL import Image

from freuid.fields.field_features import Box


def crop_region_in_memory(image: Image.Image, box: Box) -> Image.Image:
    """Return an in-memory crop without writing raw crop pixels to disk."""

    return image.crop((int(round(box.x1)), int(round(box.y1)), int(round(box.x2)), int(round(box.y2))))
