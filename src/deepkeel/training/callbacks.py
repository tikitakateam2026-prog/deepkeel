"""Callbacks are Lightning's. This module adds only what Lightning has no callback for.

A config names a callback in one of three ways:

* ``early_stopping`` and ``ema`` are Lightning's ``EarlyStopping`` and ``EMAWeightAveraging``;
* ``model_checkpoint`` and ``progressive_unfreeze`` are the two defined here, and a project can
  register its own with ``@CALLBACKS.register``;
* any other Lightning callback by its class path:
  ``{name: lightning.pytorch.callbacks.StochasticWeightAveraging, swa_lrs: 0.01}``.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Literal

import lightning.pytorch.callbacks as lightning_callbacks
from lightning.pytorch import Callback, LightningModule
from lightning.pytorch import Trainer as LightningTrainer
from torch.nn.parallel import DistributedDataParallel

from deepkeel.core.registry import CALLBACKS
from deepkeel.models.finetune import get_submodule, unfreeze
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)

LIGHTNING_CALLBACKS: dict[str, type[Callback]] = {
    "early_stopping": lightning_callbacks.EarlyStopping,
    "ema": lightning_callbacks.EMAWeightAveraging,
}


@CALLBACKS.register("model_checkpoint")
class ModelCheckpoint(lightning_callbacks.ModelCheckpoint):
    """Lightning's ``ModelCheckpoint`` that keeps the best checkpoint by ``monitor`` as ``best.ckpt``.

    The trainer points it at ``<run>/checkpoints``. With ``restore_best`` the best weights are
    loaded when training ends, so the exported pipeline is the best model rather than the last one.
    Checkpoints for resuming are kept by the trainer itself (``output.keep_last``).
    """

    def __init__(self, monitor: str | None = "val/loss", mode: Literal["min", "max"] = "min",
                 every_n_epochs: int | None = 1, save_top_k: int = 1, restore_best: bool = True,
                 filename: str | None = None, dirpath: str | Path | None = None, **kwargs: Any):
        if filename is None:
            filename = "best" if monitor is not None and save_top_k == 1 else "epoch{epoch:03d}-step{step:08d}"
        kwargs.setdefault("auto_insert_metric_name", False)
        super().__init__(dirpath=dirpath, filename=filename, monitor=monitor, mode=mode,
                         every_n_epochs=every_n_epochs, save_top_k=save_top_k, **kwargs)
        self.restore_best = restore_best


@CALLBACKS.register("progressive_unfreeze")
class ProgressiveUnfreeze(Callback):
    """Unfreezes modules at the start of given epochs, e.g. ``{"backbone": 3}``.

    The optimizer already holds their parameters (see ``param_groups(pending_unfreeze=...)``),
    so unfreezing only turns gradients on. The trainer adds this callback by itself when
    ``finetune.unfreeze_at_epoch`` is set.
    """

    def __init__(self, schedule: dict[str, int]):
        self.schedule = dict(schedule)
        self.done: set[str] = set()

    def on_train_epoch_start(self, trainer: LightningTrainer, pl_module: LightningModule) -> None:
        changed = False
        for name, at_epoch in sorted(self.schedule.items(), key=lambda kv: kv[1]):
            if name in self.done or trainer.current_epoch < at_epoch:
                continue
            unfreeze(get_submodule(getattr(pl_module, "model", pl_module), name))
            self.done.add(name)
            changed = True
            log.info("Unfroze %s at epoch %d", name, trainer.current_epoch)
        # DDP fixes the set of synchronized parameters when it wraps the model, so newly unfrozen
        # ones would train without being averaged across GPUs. Wrap the model again.
        strategy = trainer.strategy
        if changed and isinstance(strategy.model, DistributedDataParallel) and hasattr(strategy, "_setup_model"):
            strategy.model = strategy._setup_model(strategy.lightning_module)


def build_callbacks(specs: list[dict[str, Any]]) -> list[Callback]:
    callbacks = []
    for spec in specs:
        name = str(spec.get("name", ""))
        if name in LIGHTNING_CALLBACKS or ("." in name and name not in CALLBACKS):
            module, _, cls_name = name.rpartition(".")
            cls: Any = LIGHTNING_CALLBACKS.get(name) or getattr(importlib.import_module(module), cls_name)
            callback = cls(**{k: v for k, v in spec.items() if k != "name"})
            if not isinstance(callback, Callback):
                raise TypeError(f"callback '{name}' is not a lightning.pytorch.Callback")
        else:
            callback = CALLBACKS.build(spec)
        callbacks.append(callback)
    return callbacks
