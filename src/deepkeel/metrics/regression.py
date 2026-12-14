from __future__ import annotations

import math

import torch

from deepkeel.core.interfaces import Metric
from deepkeel.core.registry import METRICS
from deepkeel.core.types import LABELS
from deepkeel.models.composite import output_logits


@METRICS.register("regression_errors")
class RegressionErrors(Metric):
    def __init__(self, prefix: str = ""):
        super().__init__()
        self.prefix = prefix
        self.add_state("abs_err", default=torch.zeros(()), dist_reduce_fx="sum")
        self.add_state("sq_err", default=torch.zeros(()), dist_reduce_fx="sum")
        self.add_state("count", default=torch.zeros((), dtype=torch.long), dist_reduce_fx="sum")

    def update(self, outputs, batch) -> None:
        pred = output_logits(outputs).float().reshape(batch[LABELS].shape)
        diff = pred - batch[LABELS].float()
        self.abs_err += diff.abs().sum()
        self.sq_err += (diff**2).sum()
        self.count += diff.numel()

    def compute(self) -> dict[str, float]:
        n = max(float(self.count), 1.0)
        return {f"{self.prefix}mae": float(self.abs_err) / n, f"{self.prefix}rmse": math.sqrt(float(self.sq_err) / n)}
