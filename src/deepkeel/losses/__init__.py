"""Losses selectable from config. Tasks build them through the LOSSES registry."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from deepkeel.core.registry import LOSSES


@LOSSES.register("cross_entropy")
class CrossEntropy(nn.Module):
    def __init__(self, label_smoothing: float = 0.0, class_weights: list[float] | None = None, ignore_index: int = -100):
        super().__init__()
        self.label_smoothing, self.ignore_index = label_smoothing, ignore_index
        self.register_buffer("weight", torch.tensor(class_weights, dtype=torch.float32) if class_weights else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(logits.device) if self.weight is not None else None
        return F.cross_entropy(logits.float(), target, weight=weight, label_smoothing=self.label_smoothing,
                               ignore_index=self.ignore_index)


@LOSSES.register("focal")
class FocalLoss(nn.Module):
    """Down-weights easy examples; useful for strong class imbalance."""

    def __init__(self, gamma: float = 2.0, class_weights: list[float] | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", torch.tensor(class_weights, dtype=torch.float32) if class_weights else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(logits.device) if self.weight is not None else None
        ce = F.cross_entropy(logits.float(), target, weight=weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits.float(), target, reduction="none"))
        return ((1 - pt) ** self.gamma * ce).mean()


@LOSSES.register("bce")
class BCEWithLogits(nn.Module):
    def __init__(self, pos_weight: list[float] | None = None):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(pos_weight, dtype=torch.float32) if pos_weight else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        return F.binary_cross_entropy_with_logits(logits.float(), target.float(), pos_weight=pw)


@LOSSES.register("mse")
class MSE(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pred.float().reshape(target.shape), target.float())


@LOSSES.register("l1")
class L1(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(pred.float().reshape(target.shape), target.float())


@LOSSES.register("huber")
class Huber(nn.Module):
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.huber_loss(pred.float().reshape(target.shape), target.float(), delta=self.delta)
