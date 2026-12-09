"""A strategy is the only place that knows about multiple GPUs.

The trainer calls these methods at fixed points, so the training loop is identical on one GPU,
eight GPUs, or several servers. ``single`` is the base implementation.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar, Literal

import torch
from pydantic import ConfigDict, Field, PrivateAttr
from torch import nn
from torch.utils.data import Sampler

from deepkeel.core.interfaces import DistributedContext
from deepkeel.training.precision import Precision
from deepkeel.utils.logging import get_logger
from deepkeel.utils.repro import seed_everything

log = get_logger(__name__)


def pick_device(accelerator: str, local_rank: int = 0) -> torch.device:
    if accelerator in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda", local_rank)
    if accelerator == "cuda":
        raise RuntimeError("accelerator is 'cuda' but no CUDA GPU is available")
    if accelerator in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EpochSeededSampler(Sampler[int]):
    """Shuffles with a seed that depends only on (seed, epoch). Makes mid-epoch resume exact."""

    def __init__(self, dataset: Any, shuffle: bool = True, seed: int = 0):
        self.n, self.shuffle, self.seed, self.epoch = len(dataset), shuffle, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            return iter(range(self.n))
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(self.n, generator=g).tolist())

    def __len__(self) -> int:
        return self.n


def atomic_save(obj: Any, path: Path) -> None:
    """Write to a temporary file, then rename: a crash never leaves a half-written checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


class Strategy(DistributedContext):
    """One process on one device. The settings are pydantic fields: a subclass declares its own."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: ClassVar[str] = "single"
    checkpoint_suffix: ClassVar[str] = ".pt"
    sharded: ClassVar[bool] = False

    accelerator: Literal["auto", "cuda", "cpu", "mps"] = "auto"
    seed: int = 42
    deterministic: bool = False
    sync_batchnorm: bool = False
    nodes: int = Field(1, ge=1)
    devices: int = Field(1, ge=1, description="GPUs per node")
    device: torch.device = Field(default_factory=lambda: torch.device("cpu"), description="Set by setup_environment")
    _ready: bool = PrivateAttr(False)

    # environment -------------------------------------------------------------------------
    def setup_environment(self) -> None:
        if self._ready:
            return
        self.device = pick_device(self.accelerator, self.local_rank)
        seed_everything(self.seed + self.rank, self.deterministic)
        self._ready = True

    def teardown(self) -> None:
        pass

    # model -------------------------------------------------------------------------------
    def wrap_model(self, model: nn.Module, precision: Precision | None = None) -> nn.Module:
        return model.to(self.device)

    def on_trainable_params_changed(self, model: nn.Module) -> nn.Module:
        """Called after (un)freezing during training. Wrappers that track parameters re-wrap here."""
        return model

    def no_sync(self, model: nn.Module) -> contextlib.AbstractContextManager[None]:
        """Skip gradient synchronization during gradient accumulation micro-steps."""
        return contextlib.nullcontext()

    def model_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """The full, unsharded state dict on CPU. Must be called on every rank."""
        from deepkeel.models.finetune import unwrap

        return {k: v.detach().cpu() for k, v in unwrap(model).state_dict().items()}

    # data --------------------------------------------------------------------------------
    def build_sampler(self, dataset: Any, shuffle: bool, train: bool = True) -> Sampler[int] | None:
        if not hasattr(dataset, "__len__"):
            return None
        return EpochSeededSampler(dataset, shuffle=shuffle, seed=self.seed)

    def to_device(self, batch: Any) -> Any:
        from deepkeel.utils.misc import to_device

        return to_device(batch, self.device)

    # communication -----------------------------------------------------------------------
    def barrier(self) -> None:
        pass

    def all_reduce(self, tensor: torch.Tensor, op: str = "sum") -> torch.Tensor:
        return tensor

    def broadcast_object(self, obj: Any) -> Any:
        return obj

    # checkpoints -------------------------------------------------------------------------
    def save_checkpoint(self, path: Path, model: nn.Module, optimizer: torch.optim.Optimizer | None,
                        extra: dict[str, Any]) -> None:
        if self.is_main_process:
            state = {"model": self.model_state_dict(model), **extra}
            if optimizer is not None:
                state["optimizer"] = optimizer.state_dict()
            atomic_save(state, path)
        self.barrier()

    def load_checkpoint(self, path: Path, model: nn.Module, optimizer: torch.optim.Optimizer | None) -> dict[str, Any]:
        from deepkeel.models.finetune import unwrap

        state = torch.load(path, map_location="cpu", weights_only=True)
        unwrap(model).load_state_dict(state.pop("model"))
        optim_state = state.pop("optimizer", None)
        if optimizer is not None and optim_state is not None:
            optimizer.load_state_dict(optim_state)
        return state
