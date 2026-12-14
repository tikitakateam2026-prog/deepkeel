"""Distributed-aware metrics, built on torchmetrics.

Each GPU sees only its slice of the validation data. Averaging per-GPU accuracies is subtly wrong,
so metrics accumulate *counts* locally and torchmetrics sums the counts across GPUs before
``compute``.
"""

from __future__ import annotations

from typing import Any

import torch
import torchmetrics

from deepkeel.core.interfaces import Metric
from deepkeel.core.types import LABELS, Batch, ModelOutput
from deepkeel.models.composite import output_logits


class CountMetric(Metric):
    """Base for metrics that are a function of summed integer counters. Subclasses define ``_names``."""

    _names: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__()
        for name in self._names:
            self.add_state(name, default=torch.zeros((), dtype=torch.long), dist_reduce_fx="sum")

    def _add(self, **values: Any) -> None:
        for name, value in values.items():
            total = getattr(self, name)
            setattr(self, name, total + torch.as_tensor(value, device=total.device).to(total.dtype))

    @staticmethod
    def _ratio(part: torch.Tensor, whole: torch.Tensor) -> float:
        return float(part) / max(float(whole), 1.0)


class TorchMetric(Metric):
    """Any ``torchmetrics`` metric under a name, fed with the model's logits and the batch's labels.

        TorchMetric(torchmetrics.classification.MulticlassAUROC(num_classes=5), "auroc")
    """

    def __init__(self, metric: torchmetrics.Metric, name: str):
        super().__init__()
        self.metric, self.key = metric, name

    def update(self, outputs: ModelOutput, batch: Batch) -> None:
        self.metric.update(output_logits(outputs), batch[LABELS])

    def compute(self) -> dict[str, float]:
        return {self.key: float(self.metric.compute())}

    def reset(self) -> None:
        super().reset()
        self.metric.reset()
