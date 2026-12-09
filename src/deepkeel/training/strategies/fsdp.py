"""Fully sharded data parallel (FSDP2) and hybrid sharding (HSDP).

Each GPU stores a slice of every block's weights, gradients, and optimizer state, and gathers a
full block briefly when computing it. Every GPU still processes its own data. Checkpoints are
written in parallel by all ranks with ``torch.distributed.checkpoint`` and can be reloaded on a
different number of GPUs. HSDP shards inside each server and replicates across servers, so only
gradients cross the (slower) link between servers.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn

from deepkeel.core.registry import STRATEGIES
from deepkeel.models.composite import model_blocks
from deepkeel.models.finetune import unwrap
from deepkeel.training.precision import Precision
from deepkeel.training.strategies.ddp import DDPStrategy
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)


def _fsdp_api() -> tuple[Any, Any]:
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    except ImportError as err:
        raise ImportError("FSDP2 (fully_shard) needs torch>=2.6") from err
    return fully_shard, MixedPrecisionPolicy


@STRATEGIES.register("fsdp")
class FSDPStrategy(DDPStrategy):
    name = "fsdp"
    checkpoint_suffix = ""  # a directory of shards
    sharded = True

    def __init__(self, reshard_after_forward: bool = True, **kwargs: Any):
        super().__init__(**kwargs)
        self.reshard_after_forward = reshard_after_forward

    def _mesh(self) -> Any:
        return None

    def wrap_model(self, model: nn.Module, precision: Precision | None = None) -> nn.Module:
        fully_shard, MixedPrecisionPolicy = _fsdp_api()
        model = model.to(self.device)
        param_dtype = getattr(precision, "param_dtype", None)
        policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)
        kwargs: dict[str, Any] = {"mp_policy": policy, "reshard_after_forward": self.reshard_after_forward}
        if (mesh := self._mesh()) is not None:
            kwargs["mesh"] = mesh
        blocks = model_blocks(unwrap(model))
        if not blocks:
            log.warning("Model exposes no blocks (fsdp_blocks()); sharding it as one unit saves little memory.")
        for block in blocks:
            fully_shard(block, **kwargs)
        fully_shard(model, **kwargs)
        return model

    def on_trainable_params_changed(self, model: nn.Module) -> nn.Module:
        log.warning("Changing trainable parameters under FSDP: unfreeze whole blocks for best results.")
        return model

    @contextlib.contextmanager
    def _no_grad_sync(self, model: nn.Module) -> Iterator[None]:
        model.set_requires_gradient_sync(False)
        try:
            yield
        finally:
            model.set_requires_gradient_sync(True)

    def no_sync(self, model: nn.Module) -> contextlib.AbstractContextManager[None]:
        if hasattr(model, "set_requires_gradient_sync"):
            return self._no_grad_sync(model)
        return contextlib.nullcontext()

    def model_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        # Collective: every rank calls it; with cpu_offload only rank 0 receives the tensors.
        return get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))

    def save_checkpoint(self, path: Path, model: nn.Module, optimizer: torch.optim.Optimizer | None,
                        extra: dict[str, Any]) -> None:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict

        model_sd, optim_sd = get_state_dict(model, optimizer if optimizer is not None else [])
        state = {"model": model_sd}
        if optimizer is not None:
            state["optimizer"] = optim_sd
        dcp.save(state, checkpoint_id=str(path))  # every rank writes its own shard
        if self.is_main_process:
            from deepkeel.training.strategies.base import atomic_save

            atomic_save(extra, Path(path) / "extra.pt")
        self.barrier()

    def load_checkpoint(self, path: Path, model: nn.Module, optimizer: torch.optim.Optimizer | None) -> dict[str, Any]:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

        model_sd, optim_sd = get_state_dict(model, optimizer if optimizer is not None else [])
        state = {"model": model_sd}
        if optimizer is not None:
            state["optimizer"] = optim_sd
        dcp.load(state, checkpoint_id=str(path))
        set_state_dict(model, optimizer if optimizer is not None else [], model_state_dict=state["model"],
                       optim_state_dict=state.get("optimizer", {}))
        return torch.load(Path(path) / "extra.pt", map_location="cpu", weights_only=True)


@STRATEGIES.register("hsdp")
class HSDPStrategy(FSDPStrategy):
    """Shard within each node, replicate across nodes."""

    name = "hsdp"

    def _mesh(self) -> Any:
        from torch.distributed.device_mesh import init_device_mesh

        per_node = self.world_size // max(self.nodes, 1)
        if per_node * self.nodes != self.world_size:
            raise ValueError(f"hsdp needs world_size ({self.world_size}) divisible by nodes ({self.nodes})")
        return init_device_mesh(self.device.type, (self.nodes, per_node), mesh_dim_names=("replicate", "shard"))
