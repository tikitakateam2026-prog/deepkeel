from __future__ import annotations

import torch

from deepkeel.core.interfaces import Metric
from deepkeel.core.registry import METRICS
from deepkeel.core.types import LABELS
from deepkeel.metrics.base import CountMetric
from deepkeel.models.composite import output_logits


@METRICS.register("accuracy")
class Accuracy(CountMetric):
    _names = ("correct", "total")

    def __init__(self, top_k: int = 1, prefix: str = ""):
        super().__init__()
        self.top_k = top_k
        self.key = f"{prefix}accuracy" if top_k == 1 else f"{prefix}top{top_k}_accuracy"

    def update(self, outputs, batch) -> None:
        logits, target = output_logits(outputs), batch[LABELS]
        k = min(self.top_k, logits.shape[-1])
        hits = (logits.topk(k, dim=-1).indices == target.unsqueeze(-1)).any(dim=-1)
        self._add(correct=hits.sum(), total=target.numel())

    def compute(self) -> dict[str, float]:
        return {self.key: self._ratio(self.correct, self.total)}


@METRICS.register("per_class")
class PerClassMetrics(Metric):
    """Confusion-matrix based precision, recall and F1 (per class and macro averaged)."""

    def __init__(self, num_classes: int, class_names: list[str] | None = None, per_class: bool = True, prefix: str = ""):
        super().__init__()
        self.num_classes, self.class_names = num_classes, class_names
        self.per_class, self.prefix = per_class, prefix
        self.add_state("confusion", default=torch.zeros(num_classes, num_classes, dtype=torch.long),
                       dist_reduce_fx="sum")

    def update(self, outputs, batch) -> None:
        preds = output_logits(outputs).argmax(dim=-1).flatten()
        target = batch[LABELS].flatten()
        idx = target * self.num_classes + preds
        self.confusion += torch.bincount(idx, minlength=self.num_classes**2).reshape(self.num_classes, -1)

    def compute(self) -> dict[str, float]:
        cm = self.confusion.double().cpu()
        tp = cm.diag()
        precision = tp / cm.sum(dim=0).clamp(min=1)
        recall = tp / cm.sum(dim=1).clamp(min=1)
        f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
        present = cm.sum(dim=1) > 0
        out = {f"{self.prefix}macro_f1": float(f1[present].mean()) if present.any() else 0.0}
        if self.per_class:
            names = self.class_names or [str(i) for i in range(self.num_classes)]
            for i, name in enumerate(names):
                out[f"{self.prefix}recall/{name}"] = float(recall[i])
        return out
