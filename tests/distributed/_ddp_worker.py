"""Trains on 2 CPU processes. Lightning starts the second one by running this script again."""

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
if __name__ == "__main__":
    trainer = Trainer(ClassificationTask(3), strategy="ddp", devices=2, accelerator="cpu", precision="32-true",
                      batch_size=16, max_epochs=2, num_workers=0, output_dir=os.path.join(out_dir, "run"),
                      resume_from=None, log_every_n_steps=1000, grad_clip=None,
                      optim={"lr": 1e-3, "schedule": "constant"},
                      finetune={"freeze": ["backbone"], "unfreeze_at_epoch": {"backbone": 1}},
                      lightning={"enable_progress_bar": False, "enable_model_summary": False})
    model = trainer.fit(build_model(MODEL), train, val)
    # Saved before validating: wrapping the model for validation copies rank 0's weights to every process.
    state = {k: v.clone() for k, v in model.state_dict().items()}
    torch.save(state, os.path.join(out_dir, f"weights_rank{trainer.lightning.global_rank}.pt"))
    metrics = trainer.validate()
    if trainer.lightning.is_global_zero:
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump({**metrics, "world_size": trainer.lightning.world_size}, f)
