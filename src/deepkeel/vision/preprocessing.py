"""Deterministic image preprocessing, shared by training and inference.

With ``preprocessor: {name: image, from_pretrained: true}`` the size, normalization, crop ratio and
interpolation are taken from the pretrained backbone, which is what the weights expect. Using the
wrong normalization with pretrained weights is a common cause of poor fine-tuning results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import default_collate
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2 as T

from deepkeel.core.registry import PREPROCESSORS
from deepkeel.core.types import INPUTS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(raw: Any, mode: str = "RGB") -> Image.Image | torch.Tensor:
    """Accepts a path, bytes, a PIL image, a numpy array (H, W, C) or a tensor (C, H, W)."""
    if isinstance(raw, (str, Path)):
        with Image.open(raw) as img:
            return img.convert(mode)
    if isinstance(raw, (bytes, bytearray)):
        import io

        with Image.open(io.BytesIO(raw)) as img:
            return img.convert(mode)
    if isinstance(raw, Image.Image):
        return raw.convert(mode)
    if isinstance(raw, np.ndarray):
        return Image.fromarray(raw).convert(mode)
    if isinstance(raw, torch.Tensor):
        return raw
    raise TypeError(f"Cannot read an image from {type(raw).__name__}")


@PREPROCESSORS.register("image")
class ImagePreprocessor:
    def __init__(self, size: int = 224, mean: list[float] = IMAGENET_MEAN, std: list[float] = IMAGENET_STD,
                 crop_pct: float = 0.875, interpolation: str = "bicubic", mode: str = "RGB"):
        self.size, self.mean, self.std = int(size), [float(m) for m in mean], [float(s) for s in std]
        self.crop_pct, self.interpolation, self.mode = float(crop_pct), interpolation, mode
        self.transform = T.Compose([
            T.Resize(int(round(self.size / self.crop_pct)), interpolation=InterpolationMode(interpolation), antialias=True),
            T.CenterCrop(self.size),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(self.mean, self.std),
        ])

    def preprocess(self, raw: Any) -> dict[str, torch.Tensor]:
        return {INPUTS: self.transform(load_image(raw, self.mode))}

    def collate(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        return default_collate(samples)

    def state_dict(self) -> dict[str, Any]:
        return {"size": self.size, "mean": self.mean, "std": self.std, "crop_pct": self.crop_pct,
                "interpolation": self.interpolation, "mode": self.mode}
