"""Checks a dataset against the data contract before any GPU time is spent."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from deepkeel.core.types import INPUTS, LABELS


class DataContractError(ValueError):
    pass


def validate_dataset(dataset: Any, num_samples: int = 4, require_labels: bool = True,
                     num_classes: int | None = None, name: str = "dataset") -> None:
    if not hasattr(dataset, "__getitem__") or not hasattr(dataset, "__len__"):
        return  # iterable datasets are checked by the first batch instead
    n = len(dataset)
    if n == 0:
        raise DataContractError(f"{name} is empty")
    shapes = set()
    for i in range(min(num_samples, n)):
        sample = dataset[i]
        if not isinstance(sample, Mapping):
            raise DataContractError(
                f"{name}[{i}] returned {type(sample).__name__}; samples must be dicts like "
                "{'inputs': ..., 'labels': ...}"
            )
        if INPUTS not in sample and not any(k.endswith("inputs") for k in sample):
            raise DataContractError(f"{name}[{i}] has no key 'inputs'; got {sorted(sample)}")
        if require_labels and LABELS not in sample:
            raise DataContractError(f"{name}[{i}] has no key 'labels'; got {sorted(sample)}")
        if require_labels and num_classes is not None:
            label = torch.as_tensor(sample[LABELS])
            if label.dtype in (torch.int32, torch.int64) and (label.min() < 0 or label.max() >= num_classes):
                raise DataContractError(f"{name}[{i}] label {label.tolist()} is outside [0, {num_classes - 1}]")
        x = sample.get(INPUTS)
        if isinstance(x, torch.Tensor):
            shapes.add(tuple(x.shape))
    if len(shapes) > 1:
        # Variable shapes are fine only if the preprocessor's collate pads them.
        from deepkeel.utils.logging import get_logger

        get_logger(__name__).info("%s has variable input shapes %s; collate must handle them", name, shapes)
