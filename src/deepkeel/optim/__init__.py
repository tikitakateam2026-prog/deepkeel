"""Optimizer and learning-rate schedule from config, on top of fine-tuning parameter groups."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from deepkeel.config.schema import FinetuneConfig, OptimConfig
from deepkeel.models.finetune import param_groups


def build_optimizer(model: nn.Module, cfg: OptimConfig, finetune: FinetuneConfig | None = None) -> torch.optim.Optimizer:
    finetune = finetune or FinetuneConfig()
    pending = {name: finetune.unfreeze_lr_multiplier for name in finetune.unfreeze_at_epoch}
    groups = param_groups(model, cfg.lr, cfg.weight_decay, finetune.lr_multipliers,
                          finetune.no_decay_on_norm_and_bias, pending_unfreeze=pending)
    if cfg.name == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas)
    if cfg.name == "adam":
        return torch.optim.Adam(groups, lr=cfg.lr, betas=cfg.betas)
    if cfg.name == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.momentum > 0)
    raise ValueError(f"Unknown optimizer '{cfg.name}'")


def lr_factor(step: int, total_steps: int, warmup_steps: int, schedule: str, min_ratio: float) -> float:
    """Multiplier of each group's base learning rate at ``step``."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if schedule == "constant":
        return 1.0
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    if schedule == "linear":
        return min_ratio + (1 - min_ratio) * (1 - progress)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))  # cosine


class _Factor:
    """Picklable schedule function, so the scheduler state can be checkpointed."""

    def __init__(self, total_steps: int, cfg: OptimConfig):
        self.total, self.warmup, self.schedule, self.min_ratio = total_steps, cfg.warmup_steps, cfg.schedule, cfg.min_lr_ratio

    def __call__(self, step: int) -> float:
        return lr_factor(step, self.total, self.warmup, self.schedule, self.min_ratio)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: OptimConfig, total_steps: int) -> LambdaLR:
    """Warmup then cosine/linear/constant. Multipliers per group are preserved (LambdaLR scales each group)."""
    return LambdaLR(optimizer, _Factor(total_steps, cfg))
