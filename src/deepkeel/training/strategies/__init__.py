from __future__ import annotations

import os
from typing import Any

from deepkeel.core.registry import STRATEGIES
from deepkeel.training.strategies.base import EpochSeededSampler, Strategy, atomic_save, pick_device
from deepkeel.training.strategies.ddp import DDPStrategy, UnpaddedDistributedSampler
from deepkeel.training.strategies.fsdp import FSDPStrategy, HSDPStrategy

STRATEGIES.register("single")(Strategy)


def resolve_strategy_name(name: str) -> str:
    """``auto`` is ddp when several processes were launched, single otherwise."""
    if name != "auto":
        return name
    return "ddp" if int(os.environ.get("WORLD_SIZE", "1")) > 1 else "single"


def build_strategy(name: str = "auto", **kwargs: Any) -> Strategy:
    return STRATEGIES.build(resolve_strategy_name(name), **kwargs)


__all__ = ["Strategy", "DDPStrategy", "FSDPStrategy", "HSDPStrategy", "EpochSeededSampler",
           "UnpaddedDistributedSampler", "atomic_save", "pick_device", "build_strategy", "resolve_strategy_name"]
