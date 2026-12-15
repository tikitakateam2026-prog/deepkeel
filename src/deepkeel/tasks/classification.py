from __future__ import annotations

from typing import Any

from torchmetrics import MeanAbsoluteError, MeanSquaredError
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassRecall,
    MultilabelAccuracy,
    MultilabelExactMatch,
)

from deepkeel import losses  # noqa: F401  (registers the losses LOSSES.build looks up)
from deepkeel.core.registry import LOSSES, TASKS
from deepkeel.core.types import LABELS, Batch, ModelOutput, output_logits
from deepkeel.tasks.base import BaseTask


@TASKS.register("classification")
class ClassificationTask(BaseTask):
    def __init__(self, num_classes: int, label_smoothing: float = 0.0, class_weights: list[float] | None = None,
                 loss: dict[str, Any] | None = None, class_names: list[str] | None = None,
                 top_k: list[int] | None = None, per_class_metrics: bool = True):
        self.num_classes, self.class_names = num_classes, class_names
        if class_names is not None and len(class_names) != num_classes:
            raise ValueError(f"class_names has {len(class_names)} entries but num_classes is {num_classes}")
        loss = loss or {"name": "cross_entropy", "label_smoothing": label_smoothing, "class_weights": class_weights}
        self.loss_fn = LOSSES.build(loss)
        self.metrics = {"accuracy": MulticlassAccuracy(num_classes, average="micro")}
        for k in top_k or []:
            if k > 1:
                self.metrics[f"top{k}_accuracy"] = MulticlassAccuracy(num_classes, top_k=k, average="micro")
        self.metrics["macro_f1"] = MulticlassF1Score(num_classes, average="macro")
        if per_class_metrics:
            self.metrics["recall"] = MulticlassRecall(num_classes, average=None)  # recall/<class>

    def default_postprocessor(self) -> dict[str, Any]:
        return {"name": "classification", "class_names": self.class_names, "top_k": 1}


@TASKS.register("multilabel")
class MultiLabelTask(BaseTask):
    def __init__(self, num_labels: int, pos_weight: list[float] | None = None, threshold: float = 0.5,
                 label_names: list[str] | None = None):
        self.loss_fn = LOSSES.build({"name": "bce", "pos_weight": pos_weight})
        self.threshold, self.label_names = threshold, label_names
        self.metrics = {
            # the fraction of individual label decisions that are correct
            "label_accuracy": MultilabelAccuracy(num_labels, threshold=threshold, average="micro"),
            "exact_match": MultilabelExactMatch(num_labels, threshold=threshold),
        }

    def update_metrics(self, outputs: ModelOutput, batch: Batch) -> None:
        for metric in self.metrics.values():
            metric.update(output_logits(outputs), batch[LABELS].long())

    def default_postprocessor(self) -> dict[str, Any]:
        return {"name": "multilabel", "label_names": self.label_names, "threshold": self.threshold}


@TASKS.register("regression")
class RegressionTask(BaseTask):
    def __init__(self, loss: str | dict[str, Any] = "mse"):
        self.loss_fn = LOSSES.build(loss)
        self.metrics = {"mae": MeanAbsoluteError(), "rmse": MeanSquaredError(squared=False)}

    def update_metrics(self, outputs: ModelOutput, batch: Batch) -> None:
        target = batch[LABELS].float()
        prediction = output_logits(outputs).float().reshape(target.shape)
        for metric in self.metrics.values():
            metric.update(prediction, target)

    def default_postprocessor(self) -> dict[str, Any]:
        return {"name": "regression"}
