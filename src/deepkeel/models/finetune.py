"""Fine-tuning rules: freezing, progressive unfreezing, LoRA, and parameter groups.

Every project fine-tunes, so this is done in one place, the same way for every model:

* frozen parameters get no gradients and are never given to the optimizer;
* frozen normalization layers stay in eval mode, so their statistics do not drift;
* each module prefix can have its own learning-rate multiplier (e.g. backbone x0.1);
* biases and normalization weights get no weight decay.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from deepkeel.config.schema import FinetuneConfig
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)
_FROZEN = "_deepkeel_frozen"


def unwrap(model: nn.Module) -> nn.Module:
    """The user's model inside DDP / torch.compile wrappers."""
    while True:
        if hasattr(model, "module") and isinstance(model.module, nn.Module):  # DDP
            model = model.module
        elif hasattr(model, "_orig_mod"):  # torch.compile
            model = model._orig_mod
        else:
            return model


def freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False
    for m in module.modules():
        setattr(m, _FROZEN, True)


def unfreeze(module: nn.Module) -> list[nn.Parameter]:
    params = [p for p in module.parameters() if not p.requires_grad]
    for p in module.parameters():
        p.requires_grad = True
    for m in module.modules():
        if hasattr(m, _FROZEN):
            delattr(m, _FROZEN)
    return params


def set_frozen_norm_eval(model: nn.Module) -> None:
    """Call after ``model.train()``: keeps BatchNorm statistics of frozen modules fixed."""
    for m in model.modules():
        if getattr(m, _FROZEN, False) and isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def get_submodule(model: nn.Module, name: str) -> nn.Module:
    try:
        return unwrap(model).get_submodule(name)
    except AttributeError as err:
        names = [n for n, _ in unwrap(model).named_children()]
        raise AttributeError(
            f"Model has no module '{name}'. Top-level modules: {names}. Run `deepkeel describe-model` to list all."
        ) from err


def apply_finetune(model: nn.Module, cfg: FinetuneConfig) -> nn.Module:
    for name in cfg.freeze:
        freeze(get_submodule(model, name))
        log.info("Froze %s", name)
    if cfg.method == "lora":
        model = _apply_lora(model, cfg.lora)
    return model


def _apply_lora(model: nn.Module, lora_cfg: dict[str, Any]) -> nn.Module:
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as err:
        raise ImportError('LoRA needs the peft extra: pip install "deepkeel[peft]"') from err
    peft_model = get_peft_model(model, LoraConfig(**lora_cfg))
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    log.info("LoRA: training %s of %s parameters (%.2f%%)", f"{trainable:,}", f"{total:,}", 100 * trainable / total)
    return peft_model


def _match_prefix(name: str, prefixes: list[str]) -> str | None:
    matches = [p for p in prefixes if name == p or name.startswith(p + ".")]
    return max(matches, key=len) if matches else None


def param_groups(model: nn.Module, base_lr: float, weight_decay: float,
                 lr_multipliers: dict[str, float] | None = None,
                 no_decay_on_norm_and_bias: bool = True,
                 pending_unfreeze: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """Optimizer parameter groups from trainable parameters only.

    ``pending_unfreeze`` maps module prefixes that are frozen now but will be unfrozen later to
    their learning-rate multiplier. Their parameters are added already: they receive no gradients
    while frozen, so the optimizer leaves them alone, and the optimizer layout stays identical
    before and after unfreezing (which keeps checkpoints resumable).
    """
    lr_multipliers = dict(lr_multipliers or {})
    pending = pending_unfreeze or {}
    for prefix, mult in pending.items():
        lr_multipliers.setdefault(prefix, mult)
    prefixes = list(lr_multipliers)
    groups: dict[tuple[str | None, bool], dict[str, Any]] = {}
    for name, p in unwrap(model).named_parameters():
        if not p.requires_grad and _match_prefix(name, list(pending)) is None:
            continue
        prefix = _match_prefix(name, prefixes)
        no_decay = no_decay_on_norm_and_bias and p.ndim <= 1
        key = (prefix, no_decay)
        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": base_lr * lr_multipliers.get(prefix, 1.0) if prefix else base_lr,
                "weight_decay": 0.0 if no_decay else weight_decay,
                "name": f"{prefix or 'default'}{'/no_decay' if no_decay else ''}",
            }
        groups[key]["params"].append(p)
    if not groups:
        raise ValueError("No trainable parameters: everything is frozen.")
    return list(groups.values())
