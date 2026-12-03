"""The standard shape of most models: backbone -> (optional neck) -> head.

Named parts matter: freezing, learning-rate multipliers, and FSDP sharding refer to them by name.
Any model the library trains follows one rule: ``forward`` takes a batch dict and returns a dict.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from deepkeel.core.types import INPUTS


class BackboneHeadModel(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module, neck: nn.Module | None = None):
        super().__init__()
        self.backbone = backbone
        self.neck = neck if neck is not None else nn.Identity()
        self.head = head

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        features = self.backbone(batch[INPUTS])
        out = self.head(self.neck(features))
        return out if isinstance(out, dict) else {"logits": out}

    def fsdp_blocks(self) -> list[nn.Module]:
        """Submodules FSDP shards one by one (and activation checkpointing wraps)."""
        blocks = getattr(self.backbone, "blocks", None)
        return list(blocks) if blocks is not None else []


def model_blocks(model: nn.Module) -> list[nn.Module]:
    """Repeated blocks of any model: ``fsdp_blocks()`` if defined, else a ``blocks``/``layers`` list."""
    if hasattr(model, "fsdp_blocks"):
        return list(model.fsdp_blocks())
    for attr in ("blocks", "layers"):
        found = getattr(model, attr, None)
        if isinstance(found, (nn.ModuleList, nn.Sequential, list)):
            return list(found)
    return []


def output_logits(out: dict[str, torch.Tensor]) -> torch.Tensor:
    for key in ("logits", "predictions"):
        if key in out:
            return out[key]
    raise KeyError(f"Model output has no 'logits' or 'predictions'; got {sorted(out)}")
