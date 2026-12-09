"""Ready-made image datasets: a folder per class, or a CSV of image paths and labels."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from deepkeel.core.interfaces import Augmentation, Preprocessor
from deepkeel.core.registry import DATASETS
from deepkeel.data.datasets import BaseDataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@DATASETS.register("image_folder")
class ImageFolderDataset(BaseDataset):
    """``<root>/<split>/<class_name>/*.jpg``. Class order is sorted unless ``classes`` is given."""

    def __init__(self, root: Path, split: str, preprocessor: Preprocessor, augment: Augmentation | None = None,
                 classes: list[str] | None = None):
        super().__init__(root, split, preprocessor, augment)
        split_dir = Path(root) / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"No folder for split '{split}': {split_dir}")
        self.classes = classes or sorted(p.name for p in split_dir.iterdir() if p.is_dir())
        self.items = [(p, i) for i, c in enumerate(self.classes) for p in sorted((split_dir / c).rglob("*"))
                      if p.suffix.lower() in IMAGE_EXTENSIONS]
        if not self.items:
            raise FileNotFoundError(f"No images found under {split_dir}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        path, label = self.items[i]
        sample = self.make_sample(path, label)
        sample["path"] = str(path)
        return sample


@DATASETS.register("image_csv")
class ImageCSVDataset(BaseDataset):
    """``<root>/<split>.csv`` with an image column (relative to ``<root>/<images_dir>``) and a label column."""

    def __init__(self, root: Path, split: str, preprocessor: Preprocessor, augment: Augmentation | None = None,
                 classes: list[str] | None = None, image_column: str = "image", label_column: str = "label",
                 images_dir: str = "images"):
        super().__init__(root, split, preprocessor, augment)
        table = Path(root) / f"{split}.csv"
        if not table.exists():
            raise FileNotFoundError(table)
        with open(table, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.classes = classes or sorted({r[label_column] for r in rows})
        index = {c: i for i, c in enumerate(self.classes)}
        unknown = {r[label_column] for r in rows} - set(index)
        if unknown:
            raise ValueError(f"{table} has labels not in classes: {sorted(unknown)}")
        base = Path(root) / images_dir
        self.items = [(base / r[image_column], index[r[label_column]]) for r in rows]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        path, label = self.items[i]
        sample = self.make_sample(path, label)
        sample["path"] = str(path)
        return sample
