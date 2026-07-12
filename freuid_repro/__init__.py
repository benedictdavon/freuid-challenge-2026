"""Offline inference package for the frozen FREUID 2026 E024C solution."""

from .constants import METHOD_NAME
from .image_io import ImageInput, discover_images

__all__ = ["METHOD_NAME", "ImageInput", "discover_images"]
__version__ = "1.0.0"
