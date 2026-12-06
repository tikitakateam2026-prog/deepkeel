import pytest
import torch

from deepkeel.config.schema import OptimConfig
from deepkeel.core.registry import POSTPROCESSORS
from deepkeel.metrics import Accuracy, PerClassMetrics
from deepkeel.optim import lr_factor
from deepkeel.postprocessing import ClassificationPostprocessor
from deepkeel.tasks import ClassificationTask


def test_accuracy_and_topk():
    out = {"logits": torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [0.0, 2.0, 1.0]])}
    batch = {"labels": torch.tensor([0, 1, 2])}
    top1, top2 = Accuracy(1), Accuracy(2)
    top1.update(out, batch)
    top2.update(out, batch)
    assert top1.compute()["accuracy"] == pytest.approx(1 / 3)
    assert top2.compute()["top2_accuracy"] == pytest.approx(1.0)


def test_per_class_metrics():
    m = PerClassMetrics(2, ["ok", "bad"])
    m.update({"logits": torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])}, {"labels": torch.tensor([0, 1, 1])})
    r = m.compute()
    assert r["recall/ok"] == pytest.approx(1.0)
    assert r["recall/bad"] == pytest.approx(0.5)


def test_task_step_and_postprocessor():
    task = ClassificationTask(3, class_names=["a", "b", "c"])
    model = torch.nn.Sequential()
    model.forward = lambda batch: {"logits": torch.tensor([[0.0, 5.0, 0.0]])}
    loss = task.training_step(model, {"labels": torch.tensor([1])})["loss"]
    assert loss.item() < 0.1
    post = POSTPROCESSORS.build(task.default_postprocessor(), top_k=2)
    assert isinstance(post, ClassificationPostprocessor)
    result = post.postprocess({"logits": torch.tensor([[0.0, 5.0, 0.0]])})[0]
    assert result["label"] == "b" and len(result["top_k"]) == 2


def test_schedule_warmup_then_cosine():
    cfg = OptimConfig(warmup_steps=10, schedule="cosine")
    assert lr_factor(0, 100, 10, "cosine", 0.0) == pytest.approx(0.1)
    assert lr_factor(10, 100, 10, cfg.schedule, 0.0) == pytest.approx(1.0)
    assert lr_factor(100, 100, 10, cfg.schedule, 0.0) == pytest.approx(0.0)
