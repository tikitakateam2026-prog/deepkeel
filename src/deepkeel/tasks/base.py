"""A task connects model outputs, the loss, and metrics. The trainer only calls these methods,
so it never needs to know whether it trains a classifier, a regressor, or a language model."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from deepkeel.core.types import LABELS, Batch
from deepkeel.models.composite import output_logits


class BaseTask:
    loss_fn: nn.Module
    metrics: list[Any]

    def forward(self, model: nn.Module, batch: Batch) -> dict[str, torch.Tensor]:
        return model(batch)

    def compute_loss(self, outputs: dict[str, torch.Tensor], batch: Batch) -> torch.Tensor:
        return self.loss_fn(output_logits(outputs), batch[LABELS])

    def training_step(self, model: nn.Module, batch: Batch) -> dict[str, torch.Tensor]:
        outputs = self.forward(model, batch)
        return {"loss": self.compute_loss(outputs, batch)}

    def validation_step(self, model: nn.Module, batch: Batch) -> dict[str, torch.Tensor]:
        outputs = self.forward(model, batch)
        for metric in self.metrics:
            metric.update(outputs, batch)
        return {"loss": self.compute_loss(outputs, batch)}

    def compute_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for metric in self.metrics:
            out.update(metric.compute())
        return out

    def reset_metrics(self) -> None:
        for metric in self.metrics:
            metric.reset()

    def default_postprocessor(self) -> dict[str, Any] | None:
        """The postprocessor saved with the pipeline unless the config names another one."""
        return None
