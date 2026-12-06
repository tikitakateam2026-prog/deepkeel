from __future__ import annotations

from typing import Any

from deepkeel import losses  # noqa: F401  (registers the losses LOSSES.build looks up)
from deepkeel.core.registry import LOSSES, TASKS
from deepkeel.metrics import Accuracy, PerClassMetrics, RegressionErrors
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
        self.metrics = [Accuracy(1)] + [Accuracy(k) for k in (top_k or []) if k > 1]
        self.metrics.append(PerClassMetrics(num_classes, class_names, per_class=per_class_metrics))

    def default_postprocessor(self) -> dict[str, Any]:
        return {"name": "classification", "class_names": self.class_names, "top_k": 1}


@TASKS.register("multilabel")
class MultiLabelTask(BaseTask):
    def __init__(self, num_labels: int, pos_weight: list[float] | None = None, threshold: float = 0.5,
                 label_names: list[str] | None = None):
        from deepkeel.metrics.multilabel import MultiLabelAccuracy

        self.loss_fn = LOSSES.build({"name": "bce", "pos_weight": pos_weight})
        self.threshold, self.label_names = threshold, label_names
        self.metrics = [MultiLabelAccuracy(threshold)]

    def default_postprocessor(self) -> dict[str, Any]:
        return {"name": "multilabel", "label_names": self.label_names, "threshold": self.threshold}


@TASKS.register("regression")
class RegressionTask(BaseTask):
    def __init__(self, loss: str | dict[str, Any] = "mse"):
        self.loss_fn = LOSSES.build(loss)
        self.metrics = [RegressionErrors()]

    def default_postprocessor(self) -> dict[str, Any]:
        return {"name": "regression"}
