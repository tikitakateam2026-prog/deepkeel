"""Loading weights from files, S3, Comet, or saved pipelines, with loud reporting of mismatches.

Silently half-loaded weights are one of the most common fine-tuning bugs, so every load reports
which tensors were loaded, which were missing, which were unexpected, and which had a different shape.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from deepkeel.storage.uri import resolve
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)
_WRAPPER_PREFIXES = ("module.", "_orig_mod.", "_fsdp_wrapped_module.")


@dataclass
class LoadReport:
    loaded: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (self.missing or self.unexpected or self.mismatched)


def _strip_wrappers(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key, changed = key[len(prefix):], True
    return key.replace("._orig_mod.", ".")


def _find_weights_file(folder: Path) -> Path:
    for name in ("model.safetensors", "pytorch_model.bin", "model.pt"):
        if (folder / name).exists():
            return folder / name
    candidates = sorted(folder.glob("*.safetensors")) + sorted(folder.glob("*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No weights file found in {folder}")
    return candidates[0]


def read_state_dict(uri: str | Path) -> dict[str, torch.Tensor]:
    path = resolve(uri)
    if path.is_dir():
        path = _find_weights_file(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]  # a deepkeel training checkpoint
    return {_strip_wrappers(k): v for k, v in state.items()}


def load_weights(model: nn.Module, uri: str | Path, strict: bool = True,
                 remap: Callable[[str], str | None] | None = None, prefix: str = "") -> LoadReport:
    """Load ``uri`` into ``model``. ``remap`` may rename keys (return None to drop a key).

    ``prefix`` loads into a submodule, e.g. ``prefix="backbone."`` for backbone-only weights.
    With ``strict=False``, layers whose shapes differ (a new head) are reported and left as initialized.
    """
    state = read_state_dict(uri)
    if remap is not None:
        state = {nk: v for k, v in state.items() if (nk := remap(k)) is not None}
    if prefix:
        state = {prefix + k: v for k, v in state.items()}

    own = model.state_dict()
    report = LoadReport()
    filtered = {}
    for key, value in state.items():
        if key not in own:
            report.unexpected.append(key)
        elif own[key].shape != value.shape:
            report.mismatched.append(f"{key}: checkpoint {tuple(value.shape)} vs model {tuple(own[key].shape)}")
        else:
            filtered[key] = value
    scope = [k for k in own if k.startswith(prefix)] if prefix else list(own)
    mismatched_keys = {m.split(":", 1)[0] for m in report.mismatched}
    report.missing = [k for k in scope if k not in filtered and k not in mismatched_keys]
    model.load_state_dict(filtered, strict=False)
    report.loaded = list(filtered)

    log.info("Loaded %d/%d tensors from %s", len(report.loaded), len(own), uri)
    if report.mismatched:
        log.warning("Shape mismatch, left as initialized: %s", report.mismatched)
    if report.missing:
        log.warning("Not in checkpoint, left as initialized: %s", _short(report.missing))
    if report.unexpected:
        log.warning("In checkpoint but not used by the model: %s", _short(report.unexpected))
    if strict and not report.clean:
        raise RuntimeError(
            f"Weights from {uri} do not match the model (missing={len(report.missing)}, "
            f"unexpected={len(report.unexpected)}, mismatched={len(report.mismatched)}). "
            "Set strict: false if this is expected, e.g. a head with a different number of classes."
        )
    return report


def _short(keys: list[str], n: int = 8) -> str:
    return ", ".join(keys[:n]) + (f" ... (+{len(keys) - n})" if len(keys) > n else "")
