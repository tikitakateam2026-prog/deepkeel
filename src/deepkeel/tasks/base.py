"""A task connects model outputs, the loss, and metrics. The trainer only calls ``Task`` methods,
so it never needs to know whether it trains a classifier, a regressor, or a language model."""

from __future__ import annotations

import torch
from torch import nn

from deepkeel.core.interfaces import Task
from deepkeel.core.types import LABELS, Batch, ModelOutput
from deepkeel.models.composite import output_logits


class BaseTask(Task):
    """A task whose loss is ``loss_fn(logits, labels)``. Subclasses set ``loss_fn`` and ``metrics``."""

    loss_fn: nn.Module

    def compute_loss(self, outputs: ModelOutput, batch: Batch) -> torch.Tensor:
        return self.loss_fn(output_logits(outputs), batch[LABELS])
