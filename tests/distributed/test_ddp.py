"""Distributed correctness on CPU with 2 processes (gloo). Catches hangs and rank-0 mistakes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from deepkeel.data.datasets import SyntheticClassification
from deepkeel.models import build_model
from deepkeel.pipeline import Pipeline  # noqa: F401
from deepkeel.tasks import ClassificationTask
from deepkeel.training import Trainer

pytestmark = [pytest.mark.distributed, pytest.mark.timeout(240)]
WORKER = Path(__file__).with_name("_ddp_worker.py")


def test_ddp_metrics_exact_and_training_runs(tmp_path):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", str(WORKER), str(tmp_path)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=200)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    # Evaluate the DDP-trained weights on one process: distributed metrics must be identical,
    # because evaluation uses an unpadded sampler and metrics combine counts, not averages.
    model = build_model({"backbone": {"name": "mlp", "in_features": 8, "hidden": 32},
                         "head": {"name": "linear", "num_classes": 3}})
    model.load_state_dict(torch.load(tmp_path / "ddp_weights.pt", weights_only=True))
    val = SyntheticClassification(split="val", num_samples=101, in_features=8, num_classes=3)
    single = Trainer(ClassificationTask(3), accelerator="cpu", precision="32", num_workers=0,
                     output_dir=tmp_path / "single", resume_from=None).validate(model, val)
    ddp = json.loads((tmp_path / "metrics.json").read_text())
    assert ddp["val/accuracy"] == pytest.approx(single["val/accuracy"], abs=1e-9)
    assert ddp["val/loss"] == pytest.approx(single["val/loss"], rel=1e-5)
