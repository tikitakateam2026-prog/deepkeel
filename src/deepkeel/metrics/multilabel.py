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
        super().__init__()
        self.threshold = threshold

    def update(self, outputs, batch) -> None:
        pred = output_logits(outputs).sigmoid() >= self.threshold
        target = batch[LABELS].bool()
        self._add(correct=(pred == target).sum(), total=target.numel(),
                  exact=(pred == target).all(dim=-1).sum(), samples=target.shape[0])

    def compute(self) -> dict[str, float]:
        return {"label_accuracy": self._ratio(self.correct, self.total),
                "exact_match": self._ratio(self.exact, self.samples)}
