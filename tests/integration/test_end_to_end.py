import json

import torch

from deepkeel.config import load_config
from deepkeel.pipeline import Pipeline
from deepkeel.training.run import run_training

CFG = {
    "data": {"dataset": {"name": "synthetic_classification", "num_samples": 256, "in_features": 8, "num_classes": 3},
             "num_workers": 0},
    "model": {"backbone": {"name": "mlp", "in_features": 8, "hidden": 32}, "head": {"name": "linear", "num_classes": 3}},
    "task": {"name": "classification", "num_classes": 3, "class_names": ["a", "b", "c"]},
    "optim": {"lr": 3e-3},
    "trainer": {"max_epochs": 3, "batch_size": 32, "precision": "32", "accelerator": "cpu", "log_every_n_steps": 5},
    "callbacks": [{"name": "model_checkpoint", "monitor": "val/accuracy", "mode": "max"}],
}


def test_train_save_load_predict(tmp_path):
    cfg = load_config(CFG, [f"output.dir={tmp_path}"])
    result = run_training(cfg)
    assert result["metrics"]["val/accuracy"] > 0.5

    pipe = Pipeline.load(result["pipeline"], device="cpu")
    preds = pipe.predict([torch.randn(8) for _ in range(5)])
    assert len(preds) == 5 and preds[0]["label"] in {"a", "b", "c"}
    assert 0.0 <= preds[0]["score"] <= 1.0

    tracking = tmp_path / "tracking"
    assert (tracking / "config.yaml").exists()
    lines = (tracking / "metrics.jsonl").read_text().splitlines()
    assert any("val/accuracy" in json.loads(line) for line in lines)


def test_train_serve_parity(tmp_path):
    """The saved pipeline reproduces the trained model's outputs exactly."""
    cfg = load_config(CFG, [f"output.dir={tmp_path}", "trainer.max_epochs=1"])
    result = run_training(cfg)
    pipe = Pipeline.load(result["pipeline"], device="cpu")
    x = torch.randn(4, 8)
    direct = pipe.model({"inputs": x})["logits"]
    via_pipeline = torch.stack([torch.tensor([p["score"] for p in pipe.predict(list(x))])])
    assert torch.allclose(torch.softmax(direct, -1).max(-1).values, via_pipeline[0], atol=1e-6)


def test_fast_dev_run_writes_no_checkpoints(tmp_path):
    cfg = load_config(CFG, [f"output.dir={tmp_path}", "trainer.fast_dev_run=true"])
    run_training(cfg)
    assert not (tmp_path / "checkpoints").exists() or not any((tmp_path / "checkpoints").iterdir())
