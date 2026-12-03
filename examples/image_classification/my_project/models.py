"""Optional: custom heads or whole networks, registered by name for use in configs."""

import torch.nn as nn

from deepkeel import HEADS, MODELS


@HEADS.register("defect_head")
class DefectHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_features, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, num_classes))

    def forward(self, features):
        return {"logits": self.mlp(features)}


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


@MODELS.register("tiny_defect_cnn")
class TinyDefectCNN(nn.Module):
    """A small network to train from scratch. Rules: dict in, dict out; name the parts."""

    def __init__(self, num_classes: int, width: int = 32):
        super().__init__()
        self.blocks = nn.ModuleList([_block(3, width), _block(width, width * 2), _block(width * 2, width * 4)])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(width * 4, num_classes)

    def forward(self, batch):
        x = batch["inputs"]
        for block in self.blocks:
            x = block(x)
        return {"logits": self.head(self.pool(x))}
