"""The training loop.

It contains no distributed and no domain-specific code: strategies handle GPUs, tasks handle the
problem, precision handles number formats, and callbacks add features around the loop. One loop
for every project means every fix and speed-up reaches everyone.

Python usage::

    trainer = Trainer(task=ClassificationTask(num_classes=5), precision="bf16-mixed", max_epochs=10)
    model = trainer.fit(model, train_dataset, val_dataset)
"""

from __future__ import annotations

import contextlib
import math
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn
from torch.utils.data import DataLoader

from deepkeel.__about__ import __version__
from deepkeel.config.schema import FinetuneConfig, OptimConfig, TrainerConfig
from deepkeel.config.schema import Precision as PrecisionName
from deepkeel.core.interfaces import ExperimentLogger, Task
from deepkeel.core.types import Batch, Sample
from deepkeel.core.validation import checked_init
from deepkeel.data.loaders import build_dataloader
from deepkeel.models.composite import model_blocks
from deepkeel.models.finetune import apply_finetune, set_frozen_norm_eval, unwrap
from deepkeel.optim import build_optimizer, build_scheduler
from deepkeel.tracking.base import NoOpLogger
from deepkeel.training.callbacks import Callback, CallbackList, ModelCheckpoint, ProgressiveUnfreeze
from deepkeel.training.checkpointing import CheckpointManager
from deepkeel.training.precision import Precision
from deepkeel.training.strategies import Strategy, build_strategy
from deepkeel.utils.logging import get_logger
from deepkeel.utils.repro import capture_rng_state, restore_rng_state

log = get_logger(__name__)


def apply_activation_checkpointing(model: nn.Module) -> int:
    """Recompute each block's activations in backward instead of storing them. Returns #blocks wrapped."""
    from torch.utils.checkpoint import checkpoint

    blocks = model_blocks(unwrap(model))
    for block in blocks:
        original = block.forward

        def forward(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
            return checkpoint(_original, *args, use_reentrant=False, **kwargs)

        block.forward = forward  # type: ignore[method-assign]
    if not blocks:
        log.warning("activation_checkpointing is on, but the model exposes no blocks; nothing was wrapped.")
    return len(blocks)


class _CachedBatches:
    """The first N batches of a loader, replayed every epoch (overfit_batches)."""

    def __init__(self, loader: Iterable[Any], n: int):
        self.batches = []
        for i, batch in enumerate(loader):
            if i >= n:
                break
            self.batches.append(batch)

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


class Trainer:
    @checked_init
    def __init__(
        self,
        task: Task,
        *,
        strategy: str | Strategy = "auto",
        devices: int = 1,
        nodes: int = 1,
        accelerator: Literal["auto", "cuda", "cpu", "mps"] = "auto",
        precision: PrecisionName = "bf16-mixed",
        batch_size: int = 32,
        eval_batch_size: int | None = None,
        max_epochs: int = 10,
        max_steps: int | None = None,
        grad_accumulation: int = 1,
        grad_clip: float | None = 1.0,
        val_every_n_epochs: int = 1,
        log_every_n_steps: int = 50,
        optim: OptimConfig | dict[str, Any] | None = None,
        finetune: FinetuneConfig | dict[str, Any] | None = None,
        callbacks: list[Callback] | None = None,
        logger: ExperimentLogger | None = None,
        output_dir: str | Path = "runs/default",
        keep_last: int = 3,
        resume_from: str | None = "auto",
        seed: int = 42,
        deterministic: bool = False,
        compile: bool = False,
        activation_checkpointing: bool = False,
        sync_batchnorm: bool = False,
        fast_dev_run: bool = False,
        overfit_batches: int = 0,
        num_workers: int = 4,
        pin_memory: bool = True,
        collate_fn: Callable[[list[Sample]], Batch] | None = None,
        config: dict[str, Any] | None = None,
    ):
        self.task = task
        self.strategy = strategy if isinstance(strategy, Strategy) else build_strategy(
            strategy, accelerator=accelerator, seed=seed, deterministic=deterministic,
            sync_batchnorm=sync_batchnorm, nodes=nodes, devices=devices)
        self.precision_name = precision
        self.batch_size, self.eval_batch_size = batch_size, eval_batch_size or batch_size
        self.max_epochs = 1 if fast_dev_run else max_epochs
        self.max_steps = max_steps
        self.accumulation = grad_accumulation
        self.grad_clip = grad_clip
        self.val_every = val_every_n_epochs
        self.log_every = log_every_n_steps
        self.optim_cfg = optim if isinstance(optim, OptimConfig) else OptimConfig(**(optim or {}))
        self.finetune = finetune if isinstance(finetune, FinetuneConfig) else FinetuneConfig(**(finetune or {}))
        self.callbacks = CallbackList(callbacks)
        self.logger = logger
        self.output_dir = Path(output_dir)
        self.checkpoints = CheckpointManager(self.output_dir, self.strategy, keep_last)
        self.resume_from = None if fast_dev_run else resume_from
        self.compile = compile
        self.activation_checkpointing = activation_checkpointing
        self.fast_dev_run = fast_dev_run
        self.limit_batches = 2 if fast_dev_run else None
        self.overfit_batches = overfit_batches
        self.num_workers, self.pin_memory, self.collate_fn = num_workers, pin_memory, collate_fn
        self.config = config or {}

        self.model: nn.Module | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: Any = None
        self.precision: Precision | None = None
        self.epoch = 0
        self.global_step = 0
        self.batches_done = 0  # in the current epoch, for exact mid-epoch resume
        self.should_stop = False
        self._epoch_complete = False  # checkpoints taken after an epoch resume at the next one
        self.resumed_from: Path | None = None
        self.resumed_tracking_key: str | None = None
        self._preempted = threading.Event()
        self._val_loader: Any = None

    @classmethod
    def from_config(cls, cfg: TrainerConfig, task: Task, **kwargs: Any) -> Trainer:
        """Build from the ``trainer`` config section. Keyword arguments override it
        (for example an already set-up ``strategy`` object)."""
        values = cfg.model_dump()
        values.update(kwargs)
        return cls(task, **values)

    # ------------------------------------------------------------------------------------ data
    def _loader(self, data: Any, train: bool) -> Any:
        if data is None or isinstance(data, (DataLoader, _CachedBatches)):
            return data
        sampler = self.strategy.build_sampler(data, shuffle=train, train=train)
        collate = self.collate_fn or getattr(data, "collate_fn", None)
        if collate is None and hasattr(data, "pre") and hasattr(data.pre, "collate"):
            collate = data.pre.collate
        return build_dataloader(data, self.batch_size if train else self.eval_batch_size, sampler=sampler,
                                collate_fn=collate, num_workers=self.num_workers,
                                pin_memory=self.pin_memory and self.strategy.device.type == "cuda", train=train)

    @staticmethod
    def _set_epoch(loader: Any, epoch: int) -> None:
        sampler = getattr(loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

    # ------------------------------------------------------------------------------------ fit
    def _effective_logger(self) -> ExperimentLogger:
        if self.logger is None or not self.strategy.is_main_process:
            return NoOpLogger()
        return self.logger

    def _install_preemption_handler(self) -> None:
        if sys.platform == "win32" or threading.current_thread() is not threading.main_thread():
            return

        def handler(signum: int, frame: Any) -> None:
            log.warning("Received signal %d: saving a checkpoint and stopping", signum)
            self._preempted.set()

        signal.signal(signal.SIGTERM, handler)
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, handler)  # SLURM --signal=USR1@<seconds>

    def setup(self, model: nn.Module) -> nn.Module:
        """Prepare the model: fine-tuning rules, precision, wrapping. Called by ``fit``."""
        s = self.strategy
        s.setup_environment()
        self.precision = Precision(self.precision_name, s.device, sharded=s.sharded)

        model = apply_finetune(model, self.finetune)
        model = self.precision.convert_model(model)
        if self.activation_checkpointing:
            n = apply_activation_checkpointing(model)
            log.info("Activation checkpointing on %d blocks", n)
        if self.finetune.unfreeze_at_epoch and not self.callbacks.has(ProgressiveUnfreeze):
            self.callbacks.add(ProgressiveUnfreeze(self.finetune.unfreeze_at_epoch))
        if not self.callbacks.has(ModelCheckpoint) and not self.fast_dev_run:
            self.callbacks.add(ModelCheckpoint(save_best=False))
        self.model = s.wrap_model(model, self.precision)
        if self.compile:
            self.model = torch.compile(self.model)
        return self.model

    def fit(self, model: nn.Module, train_data: Any, val_data: Any = None) -> nn.Module:
        """Train ``model``. Returns the trained (unwrapped) model."""
        self.setup(model)
        s, logger = self.strategy, self._effective_logger()
        train_loader = self._loader(train_data, train=True)
        val_loader = self._loader(val_data, train=False)
        if self.overfit_batches:
            train_loader = _CachedBatches(train_loader, self.overfit_batches)
            val_loader = train_loader
            log.info("Overfitting %d batch(es): train loss should approach zero", self.overfit_batches)
        self._val_loader = val_loader

        batches_per_epoch = len(train_loader) if hasattr(train_loader, "__len__") else None
        if self.limit_batches and batches_per_epoch:
            batches_per_epoch = min(batches_per_epoch, self.limit_batches)
        steps_per_epoch = math.ceil(batches_per_epoch / self.accumulation) if batches_per_epoch else None
        total_steps = self.max_steps or (steps_per_epoch * self.max_epochs if steps_per_epoch else None)
        if total_steps is None:
            raise ValueError("The training data has no length; set trainer.max_steps")

        self.optimizer = build_optimizer(self.model, self.optim_cfg, self.finetune)
        self.scheduler = build_scheduler(self.optimizer, self.optim_cfg, total_steps)

        resume = self.checkpoints.resolve_resume(self.resume_from)
        if resume is not None:
            self.load_checkpoint(resume)
            self.resumed_from = resume
            log.info("Resumed from %s (epoch %d, step %d)", resume, self.epoch, self.global_step)

        self._install_preemption_handler()
        self.callbacks.call("on_fit_start", self, self.model)
        start_epoch = self.epoch
        log.info("Training: %d epochs, %s steps/epoch, %d process(es), precision %s, strategy %s",
                 self.max_epochs, steps_per_epoch, s.world_size, self.precision.name, s.name)

        window_loss, window_samples, window_start = 0.0, 0, time.perf_counter()
        for epoch in range(start_epoch, self.max_epochs):
            self.epoch = epoch
            self._epoch_complete = False
            self._set_epoch(train_loader, epoch)
            self.model.train()
            set_frozen_norm_eval(self.model)
            self.callbacks.call("on_train_epoch_start", self, self.model, epoch)
            skip = self.batches_done
            n_batches = batches_per_epoch or 0

            for i, batch in enumerate(train_loader):
                if self.limit_batches and i >= self.limit_batches:
                    break
                if i < skip:
                    continue  # already trained on before the interruption
                batch = s.to_device(batch)
                boundary = (i + 1) % self.accumulation == 0 or (n_batches and i + 1 == n_batches)
                sync = contextlib.nullcontext() if boundary else s.no_sync(self.model)
                with sync:
                    with self.precision.forward_context():
                        loss = self.task.training_step(self.model, batch)["loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Loss is {loss.item()} at epoch {epoch}, batch {i}, step {self.global_step}. "
                            "Try a lower learning rate, grad_clip, or precision=32 to debug."
                        )
                    self.precision.backward(loss / self.accumulation)
                window_loss += float(loss.detach())
                window_samples += _batch_size(batch)
                self.batches_done = i + 1

                if boundary:
                    grad_norm = self.precision.clip_and_step(self.optimizer, self.grad_clip)
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    self.callbacks.call("on_train_step_end", self, self.model, float(loss.detach()))
                    if self.global_step % self.log_every == 0:
                        elapsed = max(time.perf_counter() - window_start, 1e-9)
                        metrics = {
                            "train/loss": window_loss / max(1, self.log_every * self.accumulation),
                            "train/lr": self.optimizer.param_groups[0]["lr"],
                            "train/samples_per_sec": window_samples * s.world_size / elapsed,
                        }
                        if grad_norm is not None:
                            metrics["train/grad_norm"] = grad_norm
                        if s.device.type == "cuda":
                            metrics["system/max_memory_gb"] = torch.cuda.max_memory_allocated(s.device) / 1e9
                        logger.log_metrics(metrics, step=self.global_step, epoch=epoch)
                        log.info("epoch %d step %d | loss %.4f | lr %.2e | %.0f samples/s", epoch, self.global_step,
                                 metrics["train/loss"], metrics["train/lr"], metrics["train/samples_per_sec"])
                        window_loss, window_samples, window_start = 0.0, 0, time.perf_counter()
                    if self.max_steps and self.global_step >= self.max_steps:
                        self.should_stop = True
                        break

                if self._preempted.is_set():
                    self.save_checkpoint()
                    log.warning("Checkpoint saved after preemption; exiting. Run the same command to resume.")
                    logger.finish()
                    return unwrap(self.model)

            self.batches_done = 0
            self._epoch_complete = True
            self.callbacks.call("on_train_epoch_end", self, self.model, epoch)
            metrics: dict[str, float] = {}
            if val_loader is not None and ((epoch + 1) % self.val_every == 0 or epoch + 1 == self.max_epochs):
                metrics = self.validate()
                logger.log_metrics(metrics, step=self.global_step, epoch=epoch)
            self.callbacks.call("on_validation_end", self, self.model, metrics)
            if self.should_stop:
                break

        self.callbacks.call("on_fit_end", self, self.model)
        return unwrap(self.model)

    # ------------------------------------------------------------------------------- validate
    @torch.inference_mode()
    def validate(self, model: nn.Module | None = None, val_data: Any = None) -> dict[str, float]:
        self.strategy.setup_environment()
        model = model or self.model
        loader = self._loader(val_data, train=False) if val_data is not None else self._val_loader
        if loader is None or model is None:
            return {}
        if self.precision is None:
            self.precision = Precision(self.precision_name, self.strategy.device, sharded=self.strategy.sharded)
        model.eval()
        self.task.reset_metrics()
        self.callbacks.call("on_validation_start", self, model)
        loss_sum = torch.zeros((), dtype=torch.float64)
        count = torch.zeros((), dtype=torch.float64)
        for i, batch in enumerate(loader):
            if self.limit_batches and i >= self.limit_batches:
                break
            batch = self.strategy.to_device(batch)
            with self.precision.forward_context():
                loss = self.task.validation_step(model, batch)["loss"]
            n = _batch_size(batch)
            loss_sum += float(loss) * n
            count += n
        totals = self.strategy.all_reduce(torch.stack([loss_sum, count]), "sum")
        metrics = {"val/loss": float(totals[0] / totals[1].clamp(min=1))}
        metrics.update({f"val/{k}": v for k, v in self.task.compute_metrics().items()})
        self.callbacks.call("on_after_validation", self, model)
        model.train()
        set_frozen_norm_eval(model)
        return metrics

    # ----------------------------------------------------------------------------- checkpoints
    def _extra_state(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch + 1 if self._epoch_complete else self.epoch,  # the epoch to run next
            "global_step": self.global_step,
            "batches_done": self.batches_done,
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "precision": self.precision.state_dict() if self.precision is not None else {},
            "rng": capture_rng_state(),
            "callbacks": self.callbacks.state_dict(),
            "tracking_key": getattr(self.logger, "experiment_key", None),
            "deepkeel_version": __version__,
            "config": self.config,
        }

    def save_checkpoint(self, best: bool = False) -> Path | None:
        """Collective: call on every rank. Rank 0 (or every rank, for FSDP) writes."""
        if self.fast_dev_run or self.model is None:
            return None
        path = self.checkpoints.best_path if best else self.checkpoints.step_path(self.global_step)
        self.strategy.save_checkpoint(path, self.model, None if best else self.optimizer, self._extra_state())
        if not best:
            self.checkpoints.prune()
        return path

    def load_checkpoint(self, path: str | Path, weights_only: bool = False) -> None:
        """Restore a checkpoint. ``weights_only`` restores weights and callback state but not progress."""
        extra = self.strategy.load_checkpoint(Path(path), self.model, None if weights_only else self.optimizer)
        self.callbacks.load_state_dict(extra.get("callbacks", {}))
        if weights_only:
            return
        self.epoch = int(extra.get("epoch", 0))
        self.global_step = int(extra.get("global_step", 0))
        self.batches_done = int(extra.get("batches_done", 0))
        if extra.get("scheduler") and self.scheduler is not None:
            self.scheduler.load_state_dict(extra["scheduler"])
        if self.precision is not None:
            self.precision.load_state_dict(extra.get("precision", {}))
        if extra.get("rng"):
            restore_rng_state(extra["rng"])
        self.resumed_tracking_key = extra.get("tracking_key")

    def final_state_dict(self) -> dict[str, torch.Tensor]:
        """Full unsharded weights of the trained model (collective under FSDP)."""
        return self.strategy.model_state_dict(self.model)


def _batch_size(batch: Any) -> int:
    if isinstance(batch, dict):
        for value in batch.values():
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                return int(value.shape[0])
    return 1


def peek_tracking_key(path: str | Path | None) -> str | None:
    """Read the experiment key stored in a checkpoint without loading weights (to resume tracking)."""
    if path is None:
        return None
    path = Path(path)
    extra_file = path / "extra.pt" if path.is_dir() else path
    try:
        state = torch.load(extra_file, map_location="cpu", weights_only=True, mmap=True)
    except Exception:  # noqa: BLE001 - a missing key only means a new experiment
        return None
    return state.get("tracking_key")
