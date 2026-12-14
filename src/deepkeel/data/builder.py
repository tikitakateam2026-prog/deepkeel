"""Builds datasets for each split from the ``data`` section of a config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deepkeel.config.schema import DataConfig
from deepkeel.core.interfaces import Augmentation, DataSource, DataSourceInfo, Preprocessor
from deepkeel.core.registry import AUGMENTATIONS, DATASETS, PREPROCESSORS
from deepkeel.core.validation import checked
from deepkeel.data.sources import build_source


def build_preprocessor(spec: dict[str, Any], **defaults: Any) -> Preprocessor:
    spec = dict(spec)
    spec.pop("from_pretrained", None)
    for key, value in defaults.items():
        spec.setdefault(key, value)
    return PREPROCESSORS.build(spec)


@checked
def build_augment(spec: dict[str, Any] | None, **defaults: Any) -> Augmentation | None:
    if not spec:
        return None
    spec = dict(spec)
    for key, value in defaults.items():
        spec.setdefault(key, value)
    return AUGMENTATIONS.build(spec)


@checked
def build_datasets(cfg: DataConfig, preprocessor: Preprocessor, augment: Augmentation | None = None,
                   splits: tuple[str, ...] = ("train", "val"), source: DataSource | None = None,
                   prepare: bool = True) -> tuple[dict[str, Any], DataSourceInfo | None]:
    """Return ``({split: dataset}, source_info)``. Missing optional splits are skipped.

    ``source`` defaults to the one ``cfg.source`` describes. Pass ``prepare=False`` when the data
    was fetched already, as the data module does after Lightning's ``prepare_data``.
    """
    source = source if source is not None else build_source(cfg.source)
    if source is not None and prepare:
        source.prepare()
    root: Path | None = source.root() if source is not None else None
    datasets: dict[str, Any] = {}
    for split in splits:
        split_name = cfg.splits.get(split, split)
        try:
            datasets[split] = DATASETS.build(
                cfg.dataset, root=root, split=split_name, preprocessor=preprocessor,
                augment=augment if split == "train" else None,
            )
        except FileNotFoundError:
            if split == "train":
                raise
    return datasets, (source.describe() if source is not None else None)
