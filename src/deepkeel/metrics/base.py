"""Distributed-aware metrics.

Each GPU sees only its slice of the validation data. Averaging per-GPU accuracies is subtly wrong,
so metrics accumulate *counts* locally and combine the counts across GPUs only in ``compute``.
"""

from __future__ import annotations

from typing import Any

import torch

from deepkeel.utils.distributed import all_reduce, reduction_device


class CountMetric:
    """Base for metrics that are a function of summed counters. Subclasses define ``_names``."""

    _names: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._state: dict[str, torch.Tensor] = {n: torch.zeros((), dtype=torch.float64) for n in self._names}

    def _add(self, **values: Any) -> None:
        for name, value in values.items():
            self._state[name] = self._state[name] + torch.as_tensor(value, dtype=torch.float64).detach().cpu()

    def _synced(self) -> dict[str, torch.Tensor]:
        names = list(self._state)
        flat = torch.stack([self._state[n].reshape(()) if self._state[n].numel() == 1 else self._state[n].sum()
                            for n in names]) if all(self._state[n].numel() == 1 for n in names) else None
        if flat is not None:
            flat = all_reduce(flat.to(reduction_device()), "sum").cpu()
            return {n: flat[i] for i, n in enumerate(names)}
        return {n: all_reduce(t.clone().to(reduction_device()), "sum").cpu() for n, t in self._state.items()}
