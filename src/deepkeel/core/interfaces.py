"""The contracts every component follows.

The trainer, the pipeline, and the server talk only to these interfaces, so any domain or any
custom project component works with them unchanged. They are ``Protocol`` classes: a component
does not need to inherit from them, only to provide the methods.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

from deepkeel.core.types import Batch, ModelOutput, Sample


@runtime_checkable
class Preprocessor(Protocol):
    """Deterministic transform from one raw input to tensors. Identical in training and serving.

    ``state_dict`` returns the constructor arguments, so the pipeline can rebuild it at inference.
    """

    def preprocess(self, raw: Any) -> Sample: ...

    def collate(self, samples: list[Sample]) -> Batch: ...

    def state_dict(self) -> dict[str, Any]: ...


@runtime_checkable
class Postprocessor(Protocol):
    """Turns raw model outputs into final answers (labels, boxes, text)."""

    def postprocess(self, outputs: ModelOutput, batch: Batch | None = None) -> list[Any]: ...

    def state_dict(self) -> dict[str, Any]: ...


@runtime_checkable
class Metric(Protocol):
    """Accumulates over batches; combines across GPUs only inside ``compute``."""

    def update(self, outputs: ModelOutput, batch: Batch) -> None: ...

    def compute(self) -> dict[str, float]: ...

    def reset(self) -> None: ...


@runtime_checkable
class Task(Protocol):
    """Binds a model to a loss and metrics. The trainer only ever calls these methods."""

    def training_step(self, model: torch.nn.Module, batch: Batch) -> dict[str, torch.Tensor]: ...

    def validation_step(self, model: torch.nn.Module, batch: Batch) -> dict[str, torch.Tensor]: ...

    def compute_metrics(self) -> dict[str, float]: ...

    def reset_metrics(self) -> None: ...


@runtime_checkable
class DataSource(Protocol):
    """Makes data available as a local folder and reports which version it is."""

    def prepare(self, strategy: Any) -> Path: ...

    def describe(self) -> dict[str, Any]: ...


@runtime_checkable
class ExperimentLogger(Protocol):
    """Where configs, metrics, and models of a run are recorded."""

    @property
    def experiment_key(self) -> str | None: ...

    def log_config(self, config: dict[str, Any]) -> None: ...

    def log_params(self, params: dict[str, Any]) -> None: ...

    def log_metrics(self, metrics: dict[str, float], step: int, epoch: int | None = None) -> None: ...

    def log_pipeline(self, path: Path, name: str, register_as: str | None = None) -> None: ...

    def finish(self) -> None: ...
