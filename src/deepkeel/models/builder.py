"""Turns the ``model`` config into a network. Training, evaluation, export, and ``Pipeline.load``
all build models through this one function, so they always agree."""

from __future__ import annotations

import copy
from typing import Any

from torch import nn

from deepkeel.core.registry import BACKBONES, HEADS, MODELS, NECKS
from deepkeel.models.composite import BackboneHeadModel
from deepkeel.models.pretrained import load_weights

_BUILD_ONLY_KEYS = ("init_from", "strict")


def _no_download(spec: dict[str, Any]) -> dict[str, Any]:
    spec = dict(spec)
    if "pretrained" in spec:
        spec["pretrained"] = False
    return spec


def build_model(cfg: dict[str, Any], for_inference: bool = False) -> nn.Module:
    """Build from ``{backbone, [neck], head}`` or ``{name, ...}`` (a registered model).

    ``init_from`` loads weights of an earlier model after building. With ``for_inference=True``
    no pretrained weights are downloaded, because the saved weights are loaded right after.
    """
    cfg = copy.deepcopy(cfg)
    init_from = cfg.pop("init_from", None)
    strict = cfg.pop("strict", True)

    if "backbone" in cfg:
        backbone_cfg = _no_download(cfg["backbone"]) if for_inference else cfg["backbone"]
        backbone = BACKBONES.build(backbone_cfg)
        features = getattr(backbone, "out_features", None)
        neck = None
        if cfg.get("neck"):
            neck = NECKS.build(cfg["neck"], in_features=features)
            features = getattr(neck, "out_features", features)
        if features is None:
            raise AttributeError(f"Backbone {type(backbone).__name__} must expose `out_features` for the head")
        head = HEADS.build(cfg["head"], in_features=features)
        model: nn.Module = BackboneHeadModel(backbone, head, neck)
    else:
        model = MODELS.build(_no_download(cfg) if for_inference else cfg)

    if init_from and not for_inference:
        load_weights(model, init_from, strict=strict)
    return model


def describe_model(model: nn.Module, depth: int = 2) -> str:
    """Module names with parameter counts: the names used by freeze and lr_multipliers."""
    lines = []
    for name, module in model.named_modules():
        if not name or name.count(".") >= depth:
            continue
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        lines.append(f"{'  ' * name.count('.')}{name:<40} {total:>14,}  trainable {trainable:>14,}")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lines.append(f"{'total':<40} {total:>14,}  trainable {trainable:>14,}")
    return "\n".join(lines)
