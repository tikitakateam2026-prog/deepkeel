"""Turn raw outputs into final answers. Their arguments are saved with the pipeline, so a threshold
can be changed without retraining, and evaluation uses exactly what serving uses."""

from __future__ import annotations

from typing import Any

import torch

from deepkeel.core.interfaces import Postprocessor
from deepkeel.core.registry import POSTPROCESSORS
from deepkeel.core.types import Batch
from deepkeel.models.composite import output_logits


@POSTPROCESSORS.register("classification")
class ClassificationPostprocessor(Postprocessor):
    def __init__(self, class_names: list[str] | None = None, top_k: int = 1, temperature: float = 1.0):
        self.class_names, self.top_k, self.temperature = class_names, top_k, temperature

    def _name(self, i: int) -> Any:
        return self.class_names[i] if self.class_names else i

    def postprocess(self, outputs: dict[str, torch.Tensor], batch: Batch | None = None) -> list[dict[str, Any]]:
        probs = torch.softmax(output_logits(outputs).float() / self.temperature, dim=-1)
        scores, idx = probs.topk(min(self.top_k, probs.shape[-1]), dim=-1)
        results = []
        for s_row, i_row in zip(scores.tolist(), idx.tolist(), strict=True):
            item: dict[str, Any] = {"label": self._name(i_row[0]), "score": s_row[0]}
            if self.top_k > 1:
                item["top_k"] = [{"label": self._name(i), "score": s} for i, s in zip(i_row, s_row, strict=True)]
            results.append(item)
        return results

    def state_dict(self) -> dict[str, Any]:
        return {"class_names": self.class_names, "top_k": self.top_k, "temperature": self.temperature}


@POSTPROCESSORS.register("multilabel")
class MultiLabelPostprocessor(Postprocessor):
    def __init__(self, label_names: list[str] | None = None, threshold: float = 0.5):
        self.label_names, self.threshold = label_names, threshold

    def postprocess(self, outputs: dict[str, torch.Tensor], batch: Batch | None = None) -> list[dict[str, Any]]:
        probs = output_logits(outputs).float().sigmoid()
        names = self.label_names or list(range(probs.shape[-1]))
        return [{"labels": [n for n, p in zip(names, row, strict=True) if p >= self.threshold],
                 "scores": dict(zip(map(str, names), row, strict=True))} for row in probs.tolist()]

    def state_dict(self) -> dict[str, Any]:
        return {"label_names": self.label_names, "threshold": self.threshold}


@POSTPROCESSORS.register("regression")
class RegressionPostprocessor(Postprocessor):
    def postprocess(self, outputs: dict[str, torch.Tensor], batch: Batch | None = None) -> list[dict[str, Any]]:
        values = output_logits(outputs).float()
        return [{"value": v} for v in values.reshape(values.shape[0], -1).squeeze(-1).tolist()]

    def state_dict(self) -> dict[str, Any]:
        return {}


@POSTPROCESSORS.register("raw")
class RawPostprocessor(Postprocessor):
    """Returns model outputs as Python lists. Useful for embeddings or custom consumers."""

    def postprocess(self, outputs: dict[str, torch.Tensor], batch: Batch | None = None) -> list[dict[str, Any]]:
        n = next(iter(outputs.values())).shape[0]
        return [{k: v[i].float().tolist() for k, v in outputs.items()} for i in range(n)]

    def state_dict(self) -> dict[str, Any]:
        return {}
