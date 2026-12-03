"""Built-in callbacks: checkpointing, early stopping, EMA, and progressive unfreezing."""

from __future__ import annotations

import math
from typing import Any

import torch

from deepkeel.core.registry import CALLBACKS
from deepkeel.models.finetune import get_submodule, unfreeze, unwrap
from deepkeel.training.callbacks.base import Callback
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)


def _better(value: float, best: float | None, mode: str, min_delta: float = 0.0) -> bool:
    if best is None or math.isnan(best):
        return True
    return value < best - min_delta if mode == "min" else value > best + min_delta


@CALLBACKS.register("model_checkpoint")
class ModelCheckpoint(Callback):
    """Saves the last checkpoint every ``every_n_epochs`` and the best one by ``monitor``.

    With ``restore_best`` the best weights are loaded at the end of training, so the exported
    pipeline is the best model rather than the last one.
    """

    order = 0

    def __init__(self, monitor: str = "val/loss", mode: str = "min", every_n_epochs: int = 1,
                 save_best: bool = True, restore_best: bool = True):
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.monitor, self.mode, self.every = monitor, mode, every_n_epochs
        self.save_best, self.restore_best = save_best, restore_best
        self.best: float | None = None
        self.best_epoch: int | None = None

    def on_validation_end(self, trainer, model, metrics):
        epoch = trainer.epoch
        value = metrics.get(self.monitor)
        if self.save_best and value is not None and _better(value, self.best, self.mode):
            self.best, self.best_epoch = float(value), epoch
            trainer.save_checkpoint(best=True)
            log.info("New best %s = %.5f at epoch %d", self.monitor, value, epoch)
        if (epoch + 1) % self.every == 0 or trainer.should_stop or epoch + 1 == trainer.max_epochs:
            trainer.save_checkpoint()

    def on_fit_end(self, trainer, model):
        if self.restore_best and self.best is not None and trainer.checkpoints.best_path.exists():
            trainer.load_checkpoint(trainer.checkpoints.best_path, weights_only=True)
            log.info("Restored best weights (%s = %.5f, epoch %d)", self.monitor, self.best, self.best_epoch)

    def state_dict(self):
        return {"best": self.best, "best_epoch": self.best_epoch}

    def load_state_dict(self, state):
        self.best, self.best_epoch = state.get("best"), state.get("best_epoch")


@CALLBACKS.register("early_stopping")
class EarlyStopping(Callback):
    def __init__(self, monitor: str = "val/loss", mode: str = "min", patience: int = 5, min_delta: float = 0.0):
        self.monitor, self.mode, self.patience, self.min_delta = monitor, mode, patience, min_delta
        self.best: float | None = None
        self.bad_epochs = 0

    def on_validation_end(self, trainer, model, metrics):
        value = metrics.get(self.monitor)
        if value is None:
            return
        if _better(value, self.best, self.mode, self.min_delta):
            self.best, self.bad_epochs = float(value), 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                trainer.should_stop = True
                log.info("Early stopping: %s did not improve for %d validations", self.monitor, self.patience)

    def state_dict(self):
        return {"best": self.best, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, state):
        self.best, self.bad_epochs = state.get("best"), state.get("bad_epochs", 0)


@CALLBACKS.register("ema")
class EMA(Callback):
    """Exponential moving average of the weights; often a free accuracy gain.

    Validation and the final model use the averaged weights; training continues on the raw ones.
    """

    order = 5

    def __init__(self, decay: float = 0.999, every_n_steps: int = 1, validate_with_ema: bool = True):
        self.decay, self.every, self.validate_with_ema = decay, every_n_steps, validate_with_ema
        self.shadow: list[torch.Tensor] | None = None
        self._backup: list[torch.Tensor] | None = None

    def _params(self, model) -> list[torch.nn.Parameter]:
        return [p for p in unwrap(model).parameters() if p.dtype.is_floating_point]

    def on_fit_start(self, trainer, model):
        if trainer.strategy.sharded:
            raise NotImplementedError("EMA is not supported with fsdp/hsdp yet.")
        if self.shadow is None:
            self.shadow = [p.detach().clone() for p in self._params(model)]
        else:  # restored from a checkpoint
            self.shadow = [s.to(p.device) for s, p in zip(self.shadow, self._params(model), strict=True)]

    @torch.no_grad()
    def on_train_step_end(self, trainer, model, loss):
        if trainer.global_step % self.every:
            return
        decay = min(self.decay, (1 + trainer.global_step) / (10 + trainer.global_step))  # warm start
        for s, p in zip(self.shadow, self._params(model), strict=True):
            s.lerp_(p.detach().to(s.dtype), 1 - decay)

    @torch.no_grad()
    def _swap_in(self, model) -> None:
        params = self._params(model)
        self._backup = [p.detach().clone() for p in params]
        for s, p in zip(self.shadow, params, strict=True):
            p.copy_(s)

    @torch.no_grad()
    def _swap_out(self, model) -> None:
        if self._backup is None:
            return
        for b, p in zip(self._backup, self._params(model), strict=True):
            p.copy_(b)
        self._backup = None

    def on_validation_start(self, trainer, model):
        if self.validate_with_ema:
            self._swap_in(model)

    def on_after_validation(self, trainer, model):
        self._swap_out(model)

    @torch.no_grad()
    def on_fit_end(self, trainer, model):
        for s, p in zip(self.shadow, self._params(trainer.model), strict=True):
            p.copy_(s)
        log.info("Applied EMA weights to the final model")

    def state_dict(self):
        return {"shadow": [s.detach().cpu() for s in self.shadow] if self.shadow is not None else None}

    def load_state_dict(self, state):
        if state.get("shadow") is not None:
            self.shadow = list(state["shadow"])


@CALLBACKS.register("progressive_unfreeze")
class ProgressiveUnfreeze(Callback):
    """Unfreezes modules at the start of given epochs, e.g. ``{"backbone": 3}``.

    The optimizer already holds their parameters (see ``param_groups(pending_unfreeze=...)``),
    so unfreezing only turns gradients on and lets the strategy re-wrap the model.
    """

    order = 1

    def __init__(self, schedule: dict[str, int]):
        self.schedule = dict(schedule)
        self.done: set[str] = set()

    def on_train_epoch_start(self, trainer, model, epoch):
        changed = False
        for name, at_epoch in sorted(self.schedule.items(), key=lambda kv: kv[1]):
            if name in self.done or epoch < at_epoch:
                continue
            unfreeze(get_submodule(trainer.model, name))
            self.done.add(name)
            changed = True
            log.info("Unfroze %s at epoch %d", name, epoch)
        if changed:
            trainer.model = trainer.strategy.on_trainable_params_changed(trainer.model)

    def state_dict(self):
        return {"done": sorted(self.done)}

    def load_state_dict(self, state):
        # Modules are unfrozen again by on_train_epoch_start because epoch >= at_epoch.
        self.done = set()


@CALLBACKS.register("print_metrics")
class PrintMetrics(Callback):
    def on_validation_end(self, trainer, model, metrics):
        if trainer.strategy.is_main_process:
            shown = {k: round(v, 5) for k, v in metrics.items() if "/" not in k[4:]}
            log.info("epoch %d | %s", trainer.epoch, shown)


def build_callbacks(specs: list[dict[str, Any]]) -> list[Callback]:
    return [CALLBACKS.build(spec) for spec in specs]
