"""Generic heads and a generic MLP backbone (domain plugins add image, text and audio backbones)."""

from __future__ import annotations

import torch
from torch import nn

from deepkeel.core.registry import BACKBONES, HEADS


@HEADS.register("linear")
class LinearHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.0, output_key: str = "logits"):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, num_classes)
        self.output_key = output_key

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        return {self.output_key: self.fc(self.dropout(features))}


@HEADS.register("mlp")
class MLPHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden: int = 512, dropout: float = 0.1,
                 output_key: str = "logits"):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_features, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, num_classes))
        self.output_key = output_key

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        return {self.output_key: self.net(features)}


class _MLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x)))))


@BACKBONES.register("mlp")
class MLPBackbone(nn.Module):
    """A residual MLP for vectors (tabular rows, embeddings, sensor features)."""

    def __init__(self, in_features: int, hidden: int = 128, depth: int = 2, dropout: float = 0.0,
                 pretrained: bool = False):
        super().__init__()
        if pretrained:
            raise ValueError("The mlp backbone has no pretrained weights; use init_from to load your own.")
        self.stem = nn.Linear(in_features, hidden)
        self.blocks = nn.ModuleList(_MLPBlock(hidden, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(hidden)
        self.out_features = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x.flatten(1))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
