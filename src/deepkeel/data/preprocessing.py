"""Domain-independent preprocessors. Domain plugins add image, text, and audio ones."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch.utils.data import default_collate

from deepkeel.core.registry import PREPROCESSORS
from deepkeel.core.types import INPUTS, Batch, Sample


def _to_tensor(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


@PREPROCESSORS.register("identity")
class IdentityPreprocessor:
    """Passes tensors through. Raw arrays become float tensors under ``inputs``."""

    def preprocess(self, raw: Any) -> Sample:
        if isinstance(raw, Mapping):
            return dict(raw)
        return {INPUTS: _to_tensor(raw)}

    def collate(self, samples: list[Sample]) -> Batch:
        return default_collate(samples)

    def state_dict(self) -> dict[str, Any]:
        return {}


@PREPROCESSORS.register("standardize")
class StandardizePreprocessor(IdentityPreprocessor):
    """Feature-wise standardization for tabular or sensor data, with statistics stored for serving."""

    def __init__(self, mean: list[float] | float = 0.0, std: list[float] | float = 1.0):
        self.mean, self.std = mean, std
        self._mean = torch.as_tensor(mean, dtype=torch.float32)
        self._std = torch.as_tensor(std, dtype=torch.float32)

    def preprocess(self, raw: Any) -> Sample:
        sample = super().preprocess(raw)
        sample[INPUTS] = (sample[INPUTS].float() - self._mean) / self._std
        return sample

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "std": self.std}
