"""Generic FREUID image dataset wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd


class FreuidImageDataset:
    """Dataset for train, validation, and inference metadata.

    Required columns:
        id, image_path

    Optional columns:
        label, type, is_digital

    Test/inference metadata does not need ``type`` or ``is_digital``.
    """

    def __init__(
        self,
        metadata: pd.DataFrame,
        root: str | Path | None = None,
        transform: Callable[[Any], Any] | None = None,
        *,
        image_path_col: str = "image_path",
        id_col: str = "id",
        label_col: str = "label",
        image_mode: str = "RGB",
        load_image: bool = True,
        require_label: bool = False,
    ) -> None:
        self.metadata = metadata.reset_index(drop=True).copy()
        self.root = Path(root) if root is not None else None
        self.transform = transform
        self.image_path_col = image_path_col
        self.id_col = id_col
        self.label_col = label_col
        self.image_mode = image_mode
        self.load_image = load_image

        self._validate_columns(require_label=require_label)

    @classmethod
    def from_csv(cls, csv_path: str | Path, **kwargs: Any) -> "FreuidImageDataset":
        return cls(pd.read_csv(csv_path), **kwargs)

    def _validate_columns(self, *, require_label: bool) -> None:
        missing = [col for col in (self.id_col, self.image_path_col) if col not in self.metadata.columns]
        if missing:
            raise ValueError(f"Metadata is missing required column(s): {missing}.")
        if require_label and self.label_col not in self.metadata.columns:
            raise ValueError(f"Metadata is missing required label column '{self.label_col}'.")

    def __len__(self) -> int:
        return len(self.metadata)

    def resolve_image_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute() or self.root is None:
            return path
        return self.root / path

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.metadata.iloc[index]
        image_path = self.resolve_image_path(row[self.image_path_col])
        item: dict[str, Any] = {
            "id": row[self.id_col],
            "image_path": image_path,
        }

        for optional_col in (self.label_col, "type", "is_digital"):
            if optional_col in self.metadata.columns and not pd.isna(row[optional_col]):
                item[optional_col] = row[optional_col]

        if self.load_image:
            try:
                from PIL import Image
            except ImportError as exc:
                raise ImportError("Pillow is required when load_image=True.") from exc

            with Image.open(image_path) as image:
                image = image.convert(self.image_mode) if self.image_mode else image.copy()
            item["image"] = self.transform(image) if self.transform is not None else image

        return item

