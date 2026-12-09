"""Distributed data parallel: one process per GPU, a full model copy on each, gradients averaged."""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler, Sampler

from deepkeel.core.registry import STRATEGIES
from deepkeel.training.precision import Precision
from deepkeel.training.strategies.base import Strategy, pick_device
from deepkeel.utils.distributed import reduction_device
from deepkeel.utils.logging import get_logger
from deepkeel.utils.repro import seed_everything

log = get_logger(__name__)


class UnpaddedDistributedSampler(Sampler[int]):
    """Evaluation sampler: every sample exactly once across all ranks, no padding duplicates,
    so distributed metrics equal single-GPU metrics."""

    def __init__(self, dataset: Any, rank: int, world_size: int):
        self.indices = list(range(rank, len(dataset), world_size))

    def set_epoch(self, epoch: int) -> None:
        pass

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


@STRATEGIES.register("ddp")
class DDPStrategy(Strategy):
    name = "ddp"

    def __init__(self, find_unused_parameters: bool = False, timeout_minutes: int = 30, **kwargs: Any):
        super().__init__(**kwargs)
        self.find_unused_parameters = find_unused_parameters
        self.timeout = timedelta(minutes=timeout_minutes)

    def setup_environment(self) -> None:
        if self._ready:
            return
        if "WORLD_SIZE" not in os.environ:
            raise RuntimeError(
                f"strategy '{self.name}' needs one process per GPU. Launch with `deepkeel train ...` "
                "(which starts them for you) or with torchrun."
            )
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = pick_device(self.accelerator, self.local_rank)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        if not dist.is_initialized():
            backend = "nccl" if self.device.type == "cuda" and sys.platform != "win32" else "gloo"
            dist.init_process_group(backend=backend, timeout=self.timeout)
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        seed_everything(self.seed + self.rank, self.deterministic)
        log.info("Process group ready: %d processes, backend %s", self.world_size, dist.get_backend())
        self._ready = True

    def teardown(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()

    def wrap_model(self, model: nn.Module, precision: Precision | None = None) -> nn.Module:
        model = model.to(self.device)
        if self.sync_batchnorm:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        device_ids = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=device_ids, find_unused_parameters=self.find_unused_parameters)

    def on_trainable_params_changed(self, model: nn.Module) -> nn.Module:
        # DDP fixes the set of synchronized parameters at construction, so wrap again.
        inner = model.module if isinstance(model, DistributedDataParallel) else model
        return self.wrap_model(inner)

    def no_sync(self, model: nn.Module) -> contextlib.AbstractContextManager[None]:
        return model.no_sync() if isinstance(model, DistributedDataParallel) else contextlib.nullcontext()

    def build_sampler(self, dataset: Any, shuffle: bool, train: bool = True) -> Sampler[int] | None:
        if not hasattr(dataset, "__len__"):
            return None
        if not train:
            return UnpaddedDistributedSampler(dataset, self.rank, self.world_size)
        return DistributedSampler(dataset, num_replicas=self.world_size, rank=self.rank, shuffle=shuffle,
                                  seed=self.seed, drop_last=True)

    def barrier(self) -> None:
        if dist.is_initialized():
            if dist.get_backend() == "nccl":
                dist.barrier(device_ids=[self.device.index])
            else:
                dist.barrier()

    def all_reduce(self, tensor: torch.Tensor, op: str = "sum") -> torch.Tensor:
        from deepkeel.utils.distributed import all_reduce

        original = tensor.device
        reduced = all_reduce(tensor.to(reduction_device()), op)
        return reduced.to(original)

    def broadcast_object(self, obj: Any) -> Any:
        holder = [obj]
        dist.broadcast_object_list(holder, src=0)
        return holder[0]
