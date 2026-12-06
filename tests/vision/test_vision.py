import numpy as np
import pytest
import torch

pytest.importorskip("torchvision")
pytest.importorskip("timm")
from PIL import Image  # noqa: E402

from deepkeel.data.validation import validate_dataset  # noqa: E402
from deepkeel.models import build_model  # noqa: E402
from deepkeel.vision.augment import ImageLightAugment  # noqa: E402
from deepkeel.vision.datasets import ImageFolderDataset  # noqa: E402
from deepkeel.vision.preprocessing import ImagePreprocessor  # noqa: E402

pytestmark = pytest.mark.vision


def _make_folder(root, classes=("ok", "scratch"), n=3):
    for split in ("train", "val"):
        for c in classes:
            d = root / split / c
            d.mkdir(parents=True)
            for i in range(n):
                Image.fromarray(np.random.randint(0, 255, (40, 50, 3), dtype=np.uint8)).save(d / f"{i}.png")


def test_preprocessor_is_deterministic_and_rebuildable():
    pre = ImagePreprocessor(size=32)
    img = Image.fromarray(np.random.randint(0, 255, (40, 50, 3), dtype=np.uint8))
    a, b = pre.preprocess(img)["inputs"], ImagePreprocessor(**pre.state_dict()).preprocess(img)["inputs"]
    assert a.shape == (3, 32, 32) and torch.equal(a, b)


def test_image_folder_dataset(tmp_path):
    _make_folder(tmp_path)
    ds = ImageFolderDataset(tmp_path, "train", ImagePreprocessor(size=32), ImageLightAugment(size=32))
    validate_dataset(ds, num_classes=2)
    assert ds.classes == ["ok", "scratch"] and len(ds) == 6
    assert ds[0]["inputs"].shape == (3, 32, 32)


def test_timm_backbone_with_head():
    model = build_model({"backbone": {"name": "timm", "model_name": "resnet18", "pretrained": False},
                         "head": {"name": "linear", "num_classes": 4}})
    assert model({"inputs": torch.randn(2, 3, 64, 64)})["logits"].shape == (2, 4)
    defaults = model.backbone.preprocessor_defaults()
    assert defaults["size"] == 224 and len(defaults["mean"]) == 3
    assert len(model.fsdp_blocks()) > 0
