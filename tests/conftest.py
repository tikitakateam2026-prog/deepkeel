import os

import pytest

os.environ.setdefault("DEEPKEEL_LOG_LEVEL", "WARNING")


@pytest.fixture(autouse=True)
def _seed():
    import torch

    torch.manual_seed(0)
