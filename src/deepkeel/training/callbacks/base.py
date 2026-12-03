"""Callbacks add behaviour around the training loop without changing it.

Hooks are called on every rank. Anything that should happen once (printing, writing files) must
check ``trainer.strategy.is_main_process``; anything collective (saving FSDP checkpoints) must not.
Callbacks with state implement ``state_dict``/``load_state_dict`` so resume restores it.
"""

from __future__ import annotations

from typing import Any


class Callback:
    order = 10  # lower runs first

    def on_fit_start(self, trainer: Any, model: Any) -> None: ...
    def on_train_epoch_start(self, trainer: Any, model: Any, epoch: int) -> None: ...
    def on_train_step_end(self, trainer: Any, model: Any, loss: float) -> None: ...
    def on_train_epoch_end(self, trainer: Any, model: Any, epoch: int) -> None: ...
    def on_validation_start(self, trainer: Any, model: Any) -> None: ...
    def on_after_validation(self, trainer: Any, model: Any) -> None: ...
    def on_validation_end(self, trainer: Any, model: Any, metrics: dict[str, float]) -> None: ...
    def on_fit_end(self, trainer: Any, model: Any) -> None: ...

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass

    @property
    def state_key(self) -> str:
        return type(self).__name__


class CallbackList:
    def __init__(self, callbacks: list[Callback] | None = None):
        self.callbacks = sorted(callbacks or [], key=lambda c: c.order)

    def add(self, callback: Callback) -> None:
        self.callbacks = sorted([*self.callbacks, callback], key=lambda c: c.order)

    def has(self, kind: type) -> bool:
        return any(isinstance(c, kind) for c in self.callbacks)

    def call(self, hook: str, *args: Any) -> None:
        for cb in self.callbacks:
            getattr(cb, hook)(*args)

    def state_dict(self) -> dict[str, Any]:
        return {cb.state_key: cb.state_dict() for cb in self.callbacks}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for cb in self.callbacks:
            if cb.state_key in state:
                cb.load_state_dict(state[cb.state_key])
