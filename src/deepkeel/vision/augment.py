"""Training-only augmentations applied to the preprocessed tensor (geometry and erasing).

They act on ``sample["inputs"]`` after normalization, so only geometric and erasing operations are
used here. Projects can register their own (for example colour augmentation on the raw image).
"""

from __future__ import annotations

from typing import Any

from torchvision.transforms import v2 as T

from deepkeel.core.interfaces import Augmentation
from deepkeel.core.registry import AUGMENTATIONS
from deepkeel.core.types import INPUTS, Sample


class _TensorAugment(Augmentation):
    def __init__(self, transform: Any):
        self.transform = transform

    def augment(self, sample: Sample) -> Sample:
        sample[INPUTS] = self.transform(sample[INPUTS])
        return sample


@AUGMENTATIONS.register("image_light_aug")
class ImageLightAugment(_TensorAugment):
    def __init__(self, size: int = 224, scale: tuple[float, float] = (0.7, 1.0), hflip: float = 0.5):
        super().__init__(T.Compose([
            T.RandomResizedCrop(size, scale=tuple(scale), antialias=True),
            T.RandomHorizontalFlip(hflip),
        ]))


@AUGMENTATIONS.register("image_strong_aug")
class ImageStrongAugment(_TensorAugment):
    def __init__(self, size: int = 224, scale: tuple[float, float] = (0.35, 1.0), hflip: float = 0.5,
                 vflip: float = 0.0, rotation: float = 15.0, erasing: float = 0.25):
        super().__init__(T.Compose([
            T.RandomResizedCrop(size, scale=tuple(scale), antialias=True),
            T.RandomHorizontalFlip(hflip),
            T.RandomVerticalFlip(vflip),
            T.RandomRotation(rotation),
            T.RandomErasing(erasing),
        ]))
