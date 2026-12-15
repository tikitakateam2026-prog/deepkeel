"""deepkeel's front door to ``lightning.Trainer``.

PyTorch Lightning does the training: the loop, devices and strategies, precision, gradient
accumulation and clipping, checkpoints, and callbacks. This class builds the Lightning trainer
from deepkeel's validated settings, wraps your network and task in a ``TaskModule`` and your
datasets in a ``DataModule``, and adds what a run needs around them: one folder per run, resuming
by running the same command again, and the best weights restored at the end.

    trainer = Trainer(task=ClassificationTask(num_classes=5), precision="bf16-mixed", max_epochs=10)
    model = trainer.fit(model, train_dataset, val_dataset)

The Lightning trainer is ``trainer.lightning`` (``trainer.lightning.current_epoch``, ...); anything
it accepts can be passed through ``lightning={...}``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import lightning as L
import torch
from lightning.pytorch import Callback, LightningDataModule
from lightning.pytorch import Trainer as LightningTrainer
from lightning.pytorch.callbacks import ModelCheckpoint as LightningModelCheckpoint
from lightning.pytorch.loggers import Logger
from lightning.pytorch.strategies import ModelParallelStrategy
from lightning.pytorch.strategies import Strategy as LightningStrategy
from torch import nn

from deepkeel.config.schema import FinetuneConfig, OptimConfig, TrainerConfig
from deepkeel.core.interfaces import Task
from deepkeel.core.types import Batch, Sample
from deepkeel.core.validation import checked_init
from deepkeel.data.datamodule import DataModule
from deepkeel.models.finetune import unwrap
from deepkeel.tracking import NoOpLogger
from deepkeel.training.callbacks import ModelCheckpoint, ProgressiveUnfreeze
from deepkeel.training.module import ShardedTaskModule, TaskModule
from deepkeel.utils.distributed import is_main_process
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)

# Running the same command again resumes in the same folder, which is the intended way to continue.
warnings.filterwarnings("ignore", message="Checkpoint directory .* exists and is not empty")


def latest_checkpoint(run_dir: str | Path) -> Path | None:
    """The checkpoint a run in ``run_dir`` resumes from: ``checkpoints/last.ckpt``, or a newer one
    Lightning wrote when SLURM preempted the job."""
    run_dir = Path(run_dir)
    found = [p for p in (run_dir / "checkpoints" / "last.ckpt", *run_dir.glob("hpc_ckpt_*.ckpt")) if p.exists()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


class Trainer:
    @checked_init
    def __init__(
        self,
        task: Task,
        *,
        strategy: str | LightningStrategy = "auto",
        devices: int = 1,
        nodes: int = 1,
        accelerator: Literal["auto", "cuda", "gpu", "cpu", "mps"] = "auto",
        precision: str = "bf16-mixed",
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
        logger: Logger | None = None,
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
        lightning: dict[str, Any] | None = None,
    ):
        self.task = task
        self.batch_size, self.eval_batch_size = batch_size, eval_batch_size
        self.optim_cfg = optim if isinstance(optim, OptimConfig) else OptimConfig(**(optim or {}))
        self.finetune = finetune if isinstance(finetune, FinetuneConfig) else FinetuneConfig(**(finetune or {}))
        self.output_dir = Path(output_dir)
        self.resume_from = None if fast_dev_run else resume_from
        self.seed, self.compile, self.activation_checkpointing = seed, compile, activation_checkpointing
        self.num_workers, self.pin_memory, self.collate_fn = num_workers, pin_memory, collate_fn

        callbacks = list(callbacks or [])
        for callback in callbacks:
            if isinstance(callback, LightningModelCheckpoint) and callback.dirpath is None:
                callback.dirpath = str(self.output_dir / "checkpoints")
        if self.finetune.unfreeze_at_epoch and not any(isinstance(c, ProgressiveUnfreeze) for c in callbacks):
            callbacks.append(ProgressiveUnfreeze(self.finetune.unfreeze_at_epoch))
        if not fast_dev_run:
            # Always on: the last ``keep_last`` epochs plus ``last.ckpt``, which is what a rerun resumes from.
            callbacks.append(ModelCheckpoint(
                dirpath=self.output_dir / "checkpoints", filename="step{step:08d}", monitor="step", mode="max",
                save_top_k=keep_last, save_last="link", save_on_train_epoch_end=True, restore_best=False,
            ))

        if strategy == "single":
            strategy, devices = "auto", 1
        elif strategy == "fsdp":  # FSDP2: shard over every process of the run
            strategy = ModelParallelStrategy(data_parallel_size=devices * nodes, tensor_parallel_size=1)
        elif strategy == "hsdp":  # shard inside each node, replicate across nodes
            strategy = ModelParallelStrategy(data_parallel_size=nodes, tensor_parallel_size=devices)
        self.sharded = isinstance(strategy, ModelParallelStrategy)

        on_cuda = accelerator in ("auto", "cuda", "gpu") and torch.cuda.is_available()
        if precision == "bf16-mixed" and on_cuda and not torch.cuda.is_bf16_supported():
            log.warning("This GPU does not support bf16; falling back to 16-mixed.")
            precision = "16-mixed"

        # Only the main process logs, as with Lightning's own loggers.
        logging_here = logger is not None and is_main_process() and not isinstance(logger, NoOpLogger)
        settings: dict[str, Any] = {
            "accelerator": accelerator,
            "strategy": strategy,
            "devices": devices,
            "num_nodes": nodes,
            "precision": precision,
            "logger": logger if logging_here else False,
            "callbacks": callbacks,
            "max_epochs": max_epochs,
            "max_steps": max_steps or -1,
            "accumulate_grad_batches": grad_accumulation,
            "gradient_clip_val": grad_clip,
            "check_val_every_n_epoch": val_every_n_epochs,
            "log_every_n_steps": log_every_n_steps,
            "deterministic": "warn" if deterministic else False,
            "sync_batchnorm": sync_batchnorm,
            "fast_dev_run": fast_dev_run,
            "overfit_batches": overfit_batches,
            "default_root_dir": str(self.output_dir),
        }
        settings.update(lightning or {})
        self.lightning = LightningTrainer(**settings)

        self.module: TaskModule | None = None
        self.datamodule: LightningDataModule | None = None
        self.resumed_from: Path | None = None

    @classmethod
    def from_config(cls, cfg: TrainerConfig, task: Task, **kwargs: Any) -> Trainer:
        """Build from the ``trainer`` config section. Keyword arguments override it."""
        values = cfg.model_dump()
        values.update(kwargs)
        return cls(task, **values)

    def fit(self, model: nn.Module, train_data: Any = None, val_data: Any = None, *,
            datamodule: LightningDataModule | None = None) -> nn.Module:
        """Train ``model`` on datasets (or DataLoaders), or on a ``datamodule``. Returns the trained model."""
        L.seed_everything(self.seed, workers=True, verbose=False)
        module_cls = ShardedTaskModule if self.sharded else TaskModule
        self.module = module_cls(model, self.task, self.optim_cfg, self.finetune, compile=self.compile,
                                 activation_checkpointing=self.activation_checkpointing)
        self.datamodule = datamodule if datamodule is not None else DataModule(
            train_data, val_data, batch_size=self.batch_size, eval_batch_size=self.eval_batch_size,
            num_workers=self.num_workers, pin_memory=self.pin_memory, collate_fn=self.collate_fn, seed=self.seed)

        self.resumed_from = self._resume_path()
        if self.resumed_from is not None:
            log.info("Resuming from %s", self.resumed_from)
        # weights_only=False: the checkpoint is this run's own, and it also holds optimizer and callback state.
        self.lightning.fit(self.module, datamodule=self.datamodule, weights_only=False,
                           ckpt_path=str(self.resumed_from) if self.resumed_from else None)
        self._restore_best()
        return unwrap(self.module.model)

    def validate(self) -> dict[str, float]:
        """Metrics of the trained model on the validation data (``{}`` when there is none)."""
        if self.module is None or self.datamodule is None:
            return {}
        if getattr(self.datamodule, "val_dataset", True) is None and not self.lightning.overfit_batches:
            return {}
        results = self.lightning.validate(self.module, datamodule=self.datamodule, verbose=False)
        return dict(results[0]) if results else {}

    def _resume_path(self) -> Path | None:
        if not self.resume_from:
            return None
        if self.resume_from == "auto":
            return latest_checkpoint(self.output_dir)
        path = Path(self.resume_from)
        if not path.exists():
            raise FileNotFoundError(f"resume_from checkpoint not found: {path}")
        return path

    def _restore_best(self) -> None:
        """Load the best checkpoint's weights, if a ``ModelCheckpoint`` asks for it."""
        if self.module is None or self.lightning.fast_dev_run or self.lightning.interrupted:
            return
        for callback in self.lightning.checkpoint_callbacks:
            best = getattr(callback, "best_model_path", "")
            if not getattr(callback, "restore_best", False) or not best or not Path(best).exists():
                continue
            if self.sharded:
                log.warning("restore_best is not supported with fsdp/hsdp yet; keeping the final weights.")
                return
            self.module.load_state_dict(torch.load(best, map_location="cpu", weights_only=False)["state_dict"])
            log.info("Restored best weights (%s = %.5f)", callback.monitor, float(callback.best_model_score))
            return
