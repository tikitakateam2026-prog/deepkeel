from __future__ import annotations

from deepkeel.core.registry import METRICS
from deepkeel.core.types import LABELS
from deepkeel.metrics.base import CountMetric
from deepkeel.models.composite import output_logits


@METRICS.register("multilabel_accuracy")
class MultiLabelAccuracy(CountMetric):
    """Fraction of individual label decisions that are correct, plus exact-match ratio."""

    _names = ("correct", "total", "exact", "samples")

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        super().__init__()

    def update(self, outputs, batch) -> None:
        pred = output_logits(outputs).sigmoid() >= self.threshold
        target = batch[LABELS].bool()
        self._add(correct=(pred == target).sum(), total=target.numel(),
                  exact=(pred == target).all(dim=-1).sum(), samples=target.shape[0])

    def compute(self) -> dict[str, float]:
        s = self._synced()
        return {"label_accuracy": float(s["correct"] / s["total"].clamp(min=1)),
                "exact_match": float(s["exact"] / s["samples"].clamp(min=1))}
