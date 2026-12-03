from __future__ import annotations

import math

from deepkeel.core.registry import METRICS
from deepkeel.core.types import LABELS
from deepkeel.metrics.base import CountMetric
from deepkeel.models.composite import output_logits


@METRICS.register("regression_errors")
class RegressionErrors(CountMetric):
    _names = ("abs_err", "sq_err", "count")

    def __init__(self, prefix: str = ""):
        self.prefix = prefix
        super().__init__()

    def update(self, outputs, batch) -> None:
        pred = output_logits(outputs).float().reshape(batch[LABELS].shape)
        diff = pred - batch[LABELS].float()
        self._add(abs_err=diff.abs().sum(), sq_err=(diff**2).sum(), count=diff.numel())

    def compute(self) -> dict[str, float]:
        s = self._synced()
        n = float(s["count"].clamp(min=1))
        return {f"{self.prefix}mae": float(s["abs_err"]) / n, f"{self.prefix}rmse": math.sqrt(float(s["sq_err"]) / n)}
