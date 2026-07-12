"""Flat-directory image discovery and fail-closed RGB loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, UnidentifiedImageError

from .constants import SUPPORTED_IMAGE_EXTENSIONS


@dataclass(frozen=True, slots=True)
class ImageInput:
    id: str
    path: Path


def _validated_inputs(items: Iterable[ImageInput]) -> list[ImageInput]:
    ordered = sorted(items, key=lambda item: (item.id, item.path.name))
    if not ordered:
        raise ValueError("No supported image files were found in the input directory.")
    seen: dict[str, Path] = {}
    for item in ordered:
        if not item.id:
            raise ValueError(f"Image filename has an empty prediction ID: {item.path}")
        previous = seen.get(item.id)
        if previous is not None:
            raise ValueError(
                f"Duplicate prediction ID {item.id!r} from supported files "
                f"{previous.name!r} and {item.path.name!r}."
            )
        seen[item.id] = item.path
    return ordered


def discover_images(data_dir: str | Path) -> list[ImageInput]:
    """Discover supported regular files directly under *data_dir*."""

    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {root}")
    return _validated_inputs(
        ImageInput(path.stem, path)
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def inputs_from_paths(image_paths: Sequence[str | Path]) -> list[ImageInput]:
    items: list[ImageInput] = []
    for value in image_paths:
        path = Path(value)
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension for explicit input: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Image file does not exist: {path}")
        items.append(ImageInput(path.stem, path))
    return _validated_inputs(items)


def read_rgb_image(path: str | Path) -> Image.Image:
    image_path = Path(path)
    try:
        with Image.open(image_path) as opened:
            opened.load()
            return opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Supported image is unreadable or corrupt: {image_path}") from exc


def validate_readable_images(inputs: Sequence[ImageInput]) -> None:
    for item in inputs:
        image = read_rgb_image(item.path)
        image.close()
