"""The base classes every component inherits from.

The trainer, the pipeline, and the server talk only to these interfaces, so any domain or any
custom project component works with them unchanged. A component that leaves out a required
method fails when it is built, before training starts, not hours later when the method is first
called. Optional methods have defaults, so adding a new hook never breaks existing components.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import default_collate

from deepkeel.core.types import Batch, ModelOutput, Sample


class DistributedContext(BaseModel, ABC):
    """Where this process sits among the processes a run is spread over.

    Every training strategy is one. The fields are validated on creation and on every assignment,
    so a rank can never be negative or a world size zero. With one process the defaults hold:
    ``is_main_process`` and ``is_local_main`` are true and ``barrier`` returns at once.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    rank: int = Field(0, ge=0, description="Position among all processes of the run")
    local_rank: int = Field(0, ge=0, description="Position among the processes on this machine")
    world_size: int = Field(1, ge=1, description="Number of processes in the run")

    @property
    def is_main_process(self) -> bool:
        """True on exactly one process of the whole run (rank 0)."""
        return self.rank == 0

    @property
    def is_local_main(self) -> bool:
        """True on exactly one process per machine (local rank 0)."""
        return self.local_rank == 0

    @abstractmethod
    def barrier(self) -> None:
        """Wait until every process of the run has reached this point."""


class Preprocessor(ABC):
    """Deterministic transform from one raw input to tensors. Identical in training and serving.

    ``state_dict`` returns the constructor arguments, so the pipeline can rebuild it at inference.
    It is required: a missing argument would make serving silently differ from training.
    Override ``collate`` when samples need padding to be batched.
    """

    @abstractmethod
    def preprocess(self, raw: Any) -> Sample: ...

    def collate(self, samples: list[Sample]) -> Batch:
        return default_collate(samples)

    @abstractmethod
    def state_dict(self) -> dict[str, Any]: ...


class Augmentation(ABC):
    """Random transform of a preprocessed sample. Applied to the training split only."""

    @abstractmethod
    def augment(self, sample: Sample) -> Sample: ...


class Postprocessor(ABC):
    """Turns raw model outputs into final answers (labels, boxes, text).

    ``state_dict`` returns the constructor arguments, so thresholds saved with the pipeline are the
    ones serving uses.
    """

    @abstractmethod
    def postprocess(self, outputs: ModelOutput, batch: Batch | None = None) -> list[Any]: ...

    @abstractmethod
    def state_dict(self) -> dict[str, Any]: ...


class Metric(ABC):
    """Accumulates over batches; combines across GPUs only inside ``compute``."""

    @abstractmethod
    def update(self, outputs: ModelOutput, batch: Batch) -> None: ...

    @abstractmethod
    def compute(self) -> dict[str, float]: ...

    @abstractmethod
    def reset(self) -> None: ...


class Task(ABC):
    """Binds a model to a loss and metrics. The trainer and evaluation only ever call these methods.

    A task implements ``compute_loss`` and sets ``metrics``; running the steps and the metrics is shared.
    """

    metrics: Sequence[Metric] = ()

    def forward(self, model: torch.nn.Module, batch: Batch) -> ModelOutput:
        return model(batch)

    @abstractmethod
    def compute_loss(self, outputs: ModelOutput, batch: Batch) -> torch.Tensor: ...

    def training_step(self, model: torch.nn.Module, batch: Batch) -> dict[str, torch.Tensor]:
        outputs = self.forward(model, batch)
        return {"loss": self.compute_loss(outputs, batch)}

    def validation_step(self, model: torch.nn.Module, batch: Batch) -> dict[str, torch.Tensor]:
        outputs = self.forward(model, batch)
        for metric in self.metrics:
            metric.update(outputs, batch)
        return {"loss": self.compute_loss(outputs, batch)}

    def compute_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for metric in self.metrics:
            out.update(metric.compute())
        return out

    def reset_metrics(self) -> None:
        for metric in self.metrics:
            metric.reset()

    def default_postprocessor(self) -> dict[str, Any] | None:
        """The postprocessor saved with the pipeline unless the config names another one."""
        return None


class DataSourceInfo(BaseModel):
    """Which data a run used. Logged with the run and saved in the pipeline's metadata.

    ``source`` names the kind of source. Subclass it with the fields that identify your data.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str


class DataSource(ABC):
    """Makes data available as a local folder and reports which version it is.

    ``prepare`` runs on every process. When it writes files (a download, an extraction), only the
    local main process should write them, and every process waits at ``strategy.barrier()`` before
    returning. ``strategy`` is ``None`` outside training.
    """

    @abstractmethod
    def prepare(self, strategy: DistributedContext | None = None) -> Path: ...

    @abstractmethod
    def describe(self) -> DataSourceInfo: ...


class ExperimentLogger(ABC):
    """Where configs, metrics, and models of a run are recorded.

    Only ``log_metrics`` is required. Every other hook does nothing by default, so a logger for a
    new backend can start small.
    """

    @property
    def experiment_key(self) -> str | None:
        """Identifies the experiment, so a resumed run continues it. ``None`` if the backend has none."""
        return None

    def log_config(self, config: dict[str, Any]) -> None: ...

    def log_params(self, params: dict[str, Any]) -> None: ...

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float], step: int, epoch: int | None = None) -> None: ...

    def log_data_source(self, info: DataSourceInfo) -> None: ...

    def log_environment(self, env: dict[str, Any]) -> None: ...

    def log_pipeline(self, path: Path, name: str, register_as: str | None = None) -> None: ...

    def finish(self) -> None: ...
