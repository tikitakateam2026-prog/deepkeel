"""Which number format the math runs in.

* ``32``          full fp32. Slowest; the reference when debugging numerical problems.
* ``bf16-mixed``  fp32 master weights, matmuls and convolutions in bf16. The default on modern GPUs.
* ``fp16-mixed``  the same with fp16, plus dynamic loss scaling so small gradients do not underflow.
* ``bf16-true``   the weights themselves are stored in bf16. Saves memory for very large models.

TF32 is enabled for the remaining fp32 matmuls on Ampere and newer GPUs.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from deepkeel.config.schema import Precision as PrecisionName
from deepkeel.core.validation import checked_init
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)


class Precision:
    @checked_init
    def __init__(self, name: PrecisionName, device: torch.device, sharded: bool = False):
        self.name = name
        self.device = device
        self.autocast_dtype: torch.dtype | None = None
        self.param_dtype: torch.dtype | None = None  # used by FSDP's mixed-precision policy
        self.scaler: Any = None

        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        if name == "bf16-mixed" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
            log.warning("This GPU does not support bf16; falling back to fp16-mixed.")
            name = self.name = "fp16-mixed"
        if name == "fp16-mixed" and device.type != "cuda":
            log.warning("fp16-mixed needs a CUDA GPU; using bf16-mixed on %s instead.", device.type)
            name = self.name = "bf16-mixed"

        if name == "bf16-mixed":
            self.autocast_dtype = self.param_dtype = torch.bfloat16
        elif name == "fp16-mixed":
            self.autocast_dtype = self.param_dtype = torch.float16
            if sharded:
                from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

                self.scaler = ShardedGradScaler()
            else:
                self.scaler = torch.amp.GradScaler("cuda")
        elif name == "bf16-true":
            self.param_dtype = torch.bfloat16
        elif name != "32":
            raise ValueError(f"Unknown precision '{name}'")

    def convert_model(self, model: nn.Module) -> nn.Module:
        return model.to(torch.bfloat16) if self.name == "bf16-true" else model

    @contextlib.contextmanager
    def forward_context(self) -> Iterator[None]:
        if self.autocast_dtype is None:
            yield
            return
        with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
            yield

    def backward(self, loss: torch.Tensor) -> None:
        (self.scaler.scale(loss) if self.scaler is not None else loss).backward()

    def clip_and_step(self, optimizer: torch.optim.Optimizer, max_norm: float | None) -> float | None:
        """Unscale (fp16), clip, and step. Returns the gradient norm before clipping, if computed."""
        if self.scaler is not None:
            self.scaler.unscale_(optimizer)  # clip the real gradients, not the scaled ones
        norm = None
        if max_norm:
            params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
            total = torch.nn.utils.clip_grad_norm_(params, max_norm)
            if hasattr(total, "full_tensor"):  # DTensor under FSDP
                total = total.full_tensor()
            norm = float(total)
        if self.scaler is not None:
            self.scaler.step(optimizer)  # skips the step if gradients overflowed
            self.scaler.update()
        else:
            optimizer.step()
        return norm

    def state_dict(self) -> dict[str, Any]:
        return {"scaler": self.scaler.state_dict()} if self.scaler is not None else {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.scaler is not None and state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
