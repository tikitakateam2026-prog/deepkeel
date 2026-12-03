"""Vision plugin: image preprocessing, augmentations, timm backbones, and image datasets.

Installed with ``pip install "deepkeel[vision]"`` and discovered automatically through the
``deepkeel.plugins`` entry point. Importing it registers its components.
"""

from deepkeel.vision import augment, backbones, datasets, preprocessing  # noqa: F401
from deepkeel.vision.preprocessing import ImagePreprocessor, load_image


def register() -> None:
    """Entry point hook. Importing this package already registered everything."""


__all__ = ["ImagePreprocessor", "load_image", "register"]
