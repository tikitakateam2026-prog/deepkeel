"""Distributed correctness on CPU with 2 processes (Lightning's DDP). Catches hangs and rank-0 mistakes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import lightning as L
import pytest
import torch

from deepkeel.data import DataModule
from deepkeel.data.datasets import SyntheticClassification
from deepkeel.models import build_model
from deepkeel.pipeline import Pipeline  # noqa: F401
from deepkeel.tasks import ClassificationTask
from deepkeel.training import TaskModule

pytestmark = [pytest.mark.distributed, pytest.mark.timeout(240)]
WORKER = Path(__file__).with_name("_ddp_worker.py")


def test_ddp_trains_and_agrees_with_one_process(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("LOCAL_RANK", "RANK", "WORLD_SIZE")}
    result = subprocess.run([sys.executable, str(WORKER), str(tmp_path)], capture_output=True, text=True,
                            timeout=200, env=env)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    ddp = json.loads((tmp_path / "metrics.json").read_text())
    assert ddp["world_size"] == 2

    # Both processes hold the same weights, also for the backbone that was unfrozen during training:
    # its gradients are only averaged across processes if the model is wrapped again after unfreezing.
    rank0 = torch.load(tmp_path / "weights_rank0.pt", weights_only=True)
    rank1 = torch.load(tmp_path / "weights_rank1.pt", weights_only=True)
    for name, value in rank0.items():
        assert torch.allclose(value, rank1[name], atol=1e-6), name

    # Evaluate the DDP-trained weights on one process. Metrics combine counts, not per-process
    # averages; Lightning pads the validation data to split it evenly (101 samples -> 102), so the
    # two can differ by that one repeated sample.
    model = build_model({"backbone": {"name": "mlp", "in_features": 8, "hidden": 32},
                         "head": {"name": "linear", "num_classes": 3}})
    model.load_state_dict(rank0)
    val = SyntheticClassification(split="val", num_samples=101, in_features=8, num_classes=3)
    one_process = L.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
                            enable_progress_bar=False, default_root_dir=tmp_path)
    single = one_process.validate(TaskModule(model, ClassificationTask(3)), verbose=False,
                                  datamodule=DataModule(val=val, num_workers=0))[0]
    assert ddp["val/accuracy"] == pytest.approx(single["val/accuracy"], abs=1.5 / 101)
    assert ddp["val/loss"] == pytest.approx(single["val/loss"], rel=0.05)
