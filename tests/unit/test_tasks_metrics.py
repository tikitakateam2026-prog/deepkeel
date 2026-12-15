import pytest
import torch

from deepkeel.config.schema import OptimConfig
from deepkeel.core.registry import POSTPROCESSORS
from deepkeel.optim import lr_factor
from deepkeel.postprocessing import ClassificationPostprocessor
from deepkeel.tasks import ClassificationTask, MultiLabelTask, RegressionTask


def test_classification_metrics():
    task = ClassificationTask(3, top_k=[2], class_names=["a", "b", "c"])
    out = {"logits": torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [0.0, 2.0, 1.0]])}
    task.update_metrics(out, {"labels": torch.tensor([0, 1, 2])})
    m = task.compute_metrics()
    assert m["accuracy"] == pytest.approx(1 / 3)
    assert m["top2_accuracy"] == pytest.approx(1.0)
    assert (m["recall/a"], m["recall/b"], m["recall/c"]) == (1.0, 0.0, 0.0)
    assert m["macro_f1"] == pytest.approx(1 / 3)  # F1 is 1 for a, 0 for b and c
    task.reset_metrics()
    task.update_metrics({"logits": torch.tensor([[0.0, 0.0, 9.0]])}, {"labels": torch.tensor([2])})
    assert task.compute_metrics()["accuracy"] == 1.0


def test_metrics_accumulate_counts_over_batches():
    task = ClassificationTask(2, per_class_metrics=False)
    task.update_metrics({"logits": torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])}, {"labels": torch.tensor([0, 1, 1])})
    task.update_metrics({"logits": torch.tensor([[1.0, 0.0]])}, {"labels": torch.tensor([0])})
    m = task.compute_metrics()
    assert m["accuracy"] == pytest.approx(3 / 4)  # 3 of 4 samples, not the mean of 2/3 and 1/1
    assert not any(key.startswith("recall/") for key in m)


def test_multilabel_metrics():
    task = MultiLabelTask(num_labels=2)
    logits = torch.tensor([[3.0, -3.0], [3.0, 3.0]])  # predicts [1, 0] and [1, 1]
    labels = torch.tensor([[1.0, 0.0], [1.0, 0.0]])  # float, as the loss needs them
    assert task.validation_step(lambda batch: {"logits": logits}, {"labels": labels})["loss"] > 0
    m = task.compute_metrics()
    assert m["label_accuracy"] == pytest.approx(3 / 4) and m["exact_match"] == pytest.approx(1 / 2)


def test_regression_metrics():
    task = RegressionTask()
    out = {"logits": torch.tensor([[1.0], [5.0]])}  # (batch, 1) against labels of shape (batch,)
    task.validation_step(lambda batch: out, {"labels": torch.tensor([2.0, 2.0])})
    m = task.compute_metrics()
    assert m["mae"] == pytest.approx(2.0) and m["rmse"] == pytest.approx(5.0**0.5)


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
