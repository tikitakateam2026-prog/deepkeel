"""The ``LightningModule`` deepkeel trains: a network, a task, and the optimizer rules.

Lightning runs the loop around it (devices, precision, accumulation, clipping, checkpoints).
This module only says what one step is, and it does so through the ``Task``, so the same module
trains a classifier, a regressor, or anything else a task describes.

    module = TaskModule(model, ClassificationTask(num_classes=5), optim={"lr": 1e-4})
    lightning.Trainer(max_epochs=10).fit(module, datamodule=DataModule(train, val))
"""

from __future__ import annotations

import math
from typing import Any

import lightning as L
import torch
from lightning.pytorch.utilities import grad_norm
from torch import nn
from torchmetrics import MeanMetric

from deepkeel.__about__ import __version__
from deepkeel.config.schema import FinetuneConfig, OptimConfig
from deepkeel.core.interfaces import Task
from deepkeel.core.types import Batch, ModelOutput
from deepkeel.core.validation import checked_init
from deepkeel.models.composite import model_blocks
from deepkeel.models.finetune import apply_finetune, set_frozen_norm_eval, unwrap
from deepkeel.optim import build_optimizer, build_scheduler
from deepkeel.utils.logging import get_logger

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


class TaskModule(L.LightningModule):
    """``model`` trained on ``task`` with the ``optim`` and ``finetune`` rules.

    Logs ``train/loss``, ``train/lr`` and ``train/grad_norm`` every ``log_every_n_steps``, and
    ``val/loss`` plus the task's metrics (``val/<name>``) after every validation.
    """

    @checked_init
    def __init__(self, model: nn.Module, task: Task, optim: OptimConfig | dict[str, Any] | None = None,
                 finetune: FinetuneConfig | dict[str, Any] | None = None, *,
                 activation_checkpointing: bool = False, compile: bool = False,
                 config: dict[str, Any] | None = None):
        super().__init__()
        self.task = task
        self.optim_cfg = optim if isinstance(optim, OptimConfig) else OptimConfig(**(optim or {}))
        self.finetune_cfg = finetune if isinstance(finetune, FinetuneConfig) else FinetuneConfig(**(finetune or {}))
        self.config = config or {}
        self.model = apply_finetune(model, self.finetune_cfg)
        if activation_checkpointing:
            log.info("Activation checkpointing on %d blocks", apply_activation_checkpointing(self.model))
        if compile:
            self.model = torch.compile(self.model)
        # The task's loss and metrics are modules too: registered here, Lightning moves them with the model.
        parts = [getattr(task, "loss_fn", None), *task.metrics]
        self.task_modules = nn.ModuleList([m for m in parts if isinstance(m, nn.Module)])
        self.val_loss = MeanMetric()

    def forward(self, batch: Batch) -> ModelOutput:
        return self.task.forward(self.model, batch)

    # ----------------------------------------------------------------------------------- train
    def on_train_epoch_start(self) -> None:
        set_frozen_norm_eval(self.model)  # Lightning put the model in train mode; frozen norms stay fixed

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        loss = self.task.training_step(self.model, batch)["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Loss is {loss.item()} at epoch {self.current_epoch}, batch {batch_idx}, step {self.global_step}. "
                "Try a lower learning rate, grad_clip, or precision=32-true to debug."
            )
        self.log("train/loss", loss, prog_bar=True, batch_size=_batch_size(batch))
        self.log("train/lr", self.trainer.optimizers[0].param_groups[0]["lr"])
        return loss

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        if self.trainer.loggers and self.global_step % self.trainer.log_every_n_steps == 0:
            total = grad_norm(self.model, norm_type=2).get("grad_2.0_norm_total")
            if total is not None:
                self.log("train/grad_norm", total)

    # -------------------------------------------------------------------------------- validate
    def on_validation_epoch_start(self) -> None:
        self.task.reset_metrics()
        self.val_loss.reset()

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        loss = self.task.validation_step(self.model, batch)["loss"]
        self.val_loss.update(loss, weight=_batch_size(batch))

    def on_validation_epoch_end(self) -> None:
        # torchmetrics has summed the counts over all GPUs, so every process holds the same values
        # already; sync_dist only tells Lightning so.
        metrics = {"val/loss": self.val_loss.compute()}
        metrics.update({f"val/{k}": v for k, v in self.task.compute_metrics().items()})
        self.log_dict(metrics, sync_dist=True)

    # ------------------------------------------------------------------------------- optimizer
    def configure_optimizers(self) -> dict[str, Any]:
        total_steps = self.trainer.estimated_stepping_batches
        if not math.isfinite(total_steps):
            raise ValueError("The training data has no length; set trainer.max_steps")
        optimizer = build_optimizer(self.model, self.optim_cfg, self.finetune_cfg)
        scheduler = build_scheduler(optimizer, self.optim_cfg, int(total_steps))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["deepkeel"] = {"version": __version__, "config": self.config}


class ShardedTaskModule(TaskModule):
    """A ``TaskModule`` for Lightning's ``ModelParallelStrategy``: FSDP2 shards each block of the
    network across the GPUs. On a mesh of several nodes it shards inside each node and replicates
    across nodes (HSDP), so only gradients cross the slower link between servers."""

    _is_sharded = False

    def configure_model(self) -> None:
        if self._is_sharded:  # Lightning calls this hook before every fit and validation
            return
        from torch.distributed.fsdp import fully_shard

        mesh = self.device_mesh
        if mesh["tensor_parallel"].size() == 1:
            mesh = mesh["data_parallel"]
        network = unwrap(self.model)
        blocks = model_blocks(network)
        if not blocks:
            log.warning("Model exposes no blocks (fsdp_blocks()); sharding it as one unit saves little memory.")
        for block in blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(network, mesh=mesh)
        self._is_sharded = True

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        pass  # gradients are sharded; their norm is not logged


def _batch_size(batch: Any) -> int:
    if isinstance(batch, dict):
        for value in batch.values():
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                return int(value.shape[0])
    return 1
