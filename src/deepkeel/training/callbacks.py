"""Callbacks: Lightning's own, with deepkeel's defaults and short config names.

A callback is a ``lightning.pytorch.Callback``. The ones below are registered so a config can name
them (``{name: early_stopping, patience: 5}``); every other Lightning callback can be named by its
class path (``{name: lightning.pytorch.callbacks.StochasticWeightAveraging, swa_lrs: 0.01}``).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Literal

import lightning.pytorch.callbacks as lightning_callbacks
from lightning.pytorch import Callback, LightningModule
from lightning.pytorch import Trainer as LightningTrainer
from lightning.pytorch.trainer.states import TrainerFn
from torch.nn.parallel import DistributedDataParallel

from deepkeel.core.registry import CALLBACKS
from deepkeel.models.finetune import get_submodule, unfreeze
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)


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


@CALLBACKS.register("early_stopping")
class EarlyStopping(lightning_callbacks.EarlyStopping):
    """Lightning's ``EarlyStopping``, monitoring ``val/loss`` unless told otherwise."""

    def __init__(self, monitor: str = "val/loss", mode: Literal["min", "max"] = "min", patience: int = 5,
                 min_delta: float = 0.0, **kwargs: Any):
        super().__init__(monitor=monitor, mode=mode, patience=patience, min_delta=min_delta, **kwargs)


@CALLBACKS.register("ema")
class EMA(lightning_callbacks.EMAWeightAveraging):
    """Exponential moving average of the weights; often a free accuracy gain.

    Lightning's ``EMAWeightAveraging``: validation, checkpoints and the final model use the
    averaged weights; training continues on the raw ones.
    """

    def __init__(self, decay: float = 0.999, every_n_steps: int = 1, **kwargs: Any):
        super().__init__(decay=decay, update_every_n_steps=every_n_steps, **kwargs)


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
        if changed:
            _rewrap_ddp(trainer)


def _rewrap_ddp(trainer: LightningTrainer) -> None:
    """DDP fixes the set of synchronized parameters when it wraps the model, so newly unfrozen
    ones would train without being averaged across GPUs. Wrap the model again."""
    strategy = trainer.strategy
    if isinstance(strategy.model, DistributedDataParallel) and hasattr(strategy, "_setup_model"):
        strategy.model = strategy._setup_model(strategy.lightning_module)


@CALLBACKS.register("print_metrics")
class PrintMetrics(Callback):
    """Writes the validation metrics to the log after every validation. Handy where a progress
    bar is not: log files and batch jobs."""

    def on_validation_end(self, trainer: LightningTrainer, pl_module: LightningModule) -> None:
        if trainer.is_global_zero and not trainer.sanity_checking:
            shown = {k: round(float(v), 5) for k, v in trainer.callback_metrics.items()
                     if k.startswith("val/") and "/" not in k[4:]}
            when = f"epoch {trainer.current_epoch}" if trainer.state.fn == TrainerFn.FITTING else "validation"
            log.info("%s | %s", when, shown)


# Lightning callbacks that need no deepkeel defaults, under short names.
LIGHTNING_CALLBACKS: dict[str, type[Callback]] = {
    "lr_monitor": lightning_callbacks.LearningRateMonitor,
    "device_stats": lightning_callbacks.DeviceStatsMonitor,
    "swa": lightning_callbacks.StochasticWeightAveraging,
    "rich_progress_bar": lightning_callbacks.RichProgressBar,
    "timer": lightning_callbacks.Timer,
    "accumulation_schedule": lightning_callbacks.GradientAccumulationScheduler,
}


def build_callback(spec: dict[str, Any]) -> Callback:
    """A deepkeel callback by name, a Lightning one by its short name, or any
    ``lightning.pytorch.Callback`` by its class path."""
    name = str(spec.get("name", ""))
    if name in LIGHTNING_CALLBACKS:
        cls: Any = LIGHTNING_CALLBACKS[name]
    elif "." in name and name not in CALLBACKS:
        module, _, cls_name = name.rpartition(".")
        cls = getattr(importlib.import_module(module), cls_name)
    else:
        return CALLBACKS.build(spec)
    callback = cls(**{k: v for k, v in spec.items() if k != "name"})
    if not isinstance(callback, Callback):
        raise TypeError(f"callback '{name}' is not a lightning.pytorch.Callback")
    return callback


def build_callbacks(specs: list[dict[str, Any]]) -> list[Callback]:
    return [build_callback(spec) for spec in specs]
