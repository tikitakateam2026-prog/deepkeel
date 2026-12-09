"""Built-in datasets. Projects register their own with ``@DATASETS.register``.

Dataset contract (checked by ``validate_dataset`` before training):

* constructor accepts ``root`` (the folder the data source prepared), ``split``, ``preprocessor``,
  ``augment``, plus any arguments from the config;
* ``__len__`` and ``__getitem__``; each sample is a dict with at least ``inputs`` (and ``labels``
  for training);
* deterministic preprocessing goes through the given preprocessor; augmentation only in training;
* the object is picklable (no lambdas), so data loading works with workers and on Windows.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Literal

import torch

from deepkeel.core.interfaces import Augmentation, Preprocessor
from deepkeel.core.registry import DATASETS
from deepkeel.core.types import LABELS


class BaseDataset(torch.utils.data.Dataset):
    """Optional convenience base: stores the standard arguments and applies preprocessing."""

    def __init__(self, root: Path | None, split: str, preprocessor: Preprocessor, augment: Augmentation | None = None):
        self.root = Path(root) if root is not None else None
        self.split, self.pre, self.augment = split, preprocessor, augment

    def make_sample(self, raw: Any, label: Any = None) -> dict[str, Any]:
        sample = self.pre.preprocess(raw)
        if self.augment is not None:
            sample = self.augment.augment(sample)
        if label is not None:
            sample[LABELS] = label
        return sample


@DATASETS.register("synthetic_classification")
class SyntheticClassification(BaseDataset):
    """Random features with a learnable rule. For tests, smoke runs, and benchmarking the loop."""

    def __init__(self, root: Path | None = None, split: str = "train", preprocessor: Preprocessor | None = None,
                 augment: Augmentation | None = None, num_samples: int = 512, in_features: int = 16,
                 num_classes: int = 3, seed: int = 0):
        from deepkeel.data.preprocessing import IdentityPreprocessor

        super().__init__(root, split, preprocessor or IdentityPreprocessor(), augment)
        g = torch.Generator().manual_seed(seed + {"train": 0, "val": 1, "test": 2}.get(split, 3))
        weight = torch.randn(in_features, num_classes, generator=torch.Generator().manual_seed(seed))
        self.x = torch.randn(num_samples, in_features, generator=g)
        self.y = (self.x @ weight).argmax(dim=1)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.make_sample(self.x[i], int(self.y[i]))


@DATASETS.register("csv_table")
class CSVTable(BaseDataset):
    """A table per split (``<root>/<split>.csv``): numeric feature columns and one label column."""

    def __init__(self, root: Path, split: str, preprocessor: Preprocessor, augment: Augmentation | None = None,
                 label_column: str = "label", feature_columns: list[str] | None = None,
                 label_dtype: Literal["long", "float"] = "long"):
        super().__init__(root, split, preprocessor, augment)
        with open(Path(root) / f"{split}.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"{root}/{split}.csv is empty")
        columns = feature_columns or [c for c in rows[0] if c != label_column]
        self.x = torch.tensor([[float(r[c]) for c in columns] for r in rows], dtype=torch.float32)
        cast = int if label_dtype == "long" else float
        self.y = [cast(r[label_column]) for r in rows]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.make_sample(self.x[i], self.y[i])
