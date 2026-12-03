"""Image backbones. Any timm model becomes a backbone by name, with its pretrained weights."""

from __future__ import annotations

from typing import Any

import timm
import torch
from torch import nn

from deepkeel.core.registry import BACKBONES


@BACKBONES.register("timm")
class TimmBackbone(nn.Module):
    """A timm model without its classifier. ``out_features`` feeds the head; ``blocks`` feeds FSDP."""

    def __init__(self, model_name: str, pretrained: bool = False, drop_path_rate: float = 0.0,
                 in_chans: int = 3, **kwargs: Any):
        super().__init__()
        self.net = timm.create_model(model_name, pretrained=pretrained, num_classes=0,
                                     drop_path_rate=drop_path_rate, in_chans=in_chans, **kwargs)
        self.out_features = self.net.num_features
        self.data_config = timm.data.resolve_model_data_config(self.net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @property
    def blocks(self) -> list[nn.Module]:
        for attr in ("blocks", "stages", "layers"):
            found = getattr(self.net, attr, None)
            if found is not None:
                return list(found)
        # ResNet-style models name their stages layer1 ... layer4.
        return [m for i in range(1, 6) if (m := getattr(self.net, f"layer{i}", None)) is not None]

    def preprocessor_defaults(self) -> dict[str, Any]:
        cfg = self.data_config
        return {"size": int(cfg["input_size"][-1]), "mean": list(cfg["mean"]), "std": list(cfg["std"]),
                "crop_pct": float(cfg.get("crop_pct", 0.875)), "interpolation": cfg.get("interpolation", "bicubic")}
