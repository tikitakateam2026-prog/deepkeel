"""Run under torchrun with 2 processes (gloo, CPU). Writes results for the test to compare."""

import json
import os
import sys

import torch

from deepkeel.data.datasets import SyntheticClassification
from deepkeel.models import build_model
from deepkeel.tasks import ClassificationTask
from deepkeel.training import Trainer

out_dir = sys.argv[1]
MODEL = {"backbone": {"name": "mlp", "in_features": 8, "hidden": 32}, "head": {"name": "linear", "num_classes": 3}}
kw = {"num_samples": 256, "in_features": 8, "num_classes": 3}
train, val = SyntheticClassification(split="train", **kw), SyntheticClassification(split="val", num_samples=101,
                                                                                    in_features=8, num_classes=3)
torch.manual_seed(0)
trainer = Trainer(ClassificationTask(3), strategy="ddp", accelerator="cpu", precision="32", batch_size=16,
                  max_epochs=2, num_workers=0, output_dir=os.path.join(out_dir, "run"), resume_from=None,
                  log_every_n_steps=1000, grad_clip=None, optim={"lr": 1e-3, "schedule": "constant"})
model = trainer.fit(build_model(MODEL), train, val)
metrics = trainer.validate()
if trainer.strategy.is_main_process:
    torch.save(model.state_dict(), os.path.join(out_dir, "ddp_weights.pt"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f)
trainer.strategy.teardown()
