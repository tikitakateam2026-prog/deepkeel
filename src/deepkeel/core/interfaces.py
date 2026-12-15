"""The base classes every component inherits from.

The trainer, the pipeline, and the server talk only to these interfaces, so any domain or any
custom project component works with them unchanged. A component that leaves out a required
method fails when it is built, before training starts, not hours later when the method is first
called. Optional methods have defaults, so adding a new hook never breaks existing components.

Training runs on PyTorch Lightning, so what Lightning already defines is not defined again: a
metric is a ``torchmetrics.Metric``, a callback is a ``lightning.pytorch.Callback``, and an
``ExperimentLogger`` is a Lightning ``Logger`` with a few more hooks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch
import torchmetrics
from lightning.pytorch.loggers import Logger
from pydantic import BaseModel, ConfigDict
from torch.utils.data import default_collate

from deepkeel.core.types import LABELS, Batch, ModelOutput, Sample, output_logits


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


class Task(ABC):
    """Binds a model to a loss and metrics. Training and evaluation only ever call these methods.

    A task implements ``compute_loss`` and sets ``metrics``: torchmetrics metrics by name, which
    torchmetrics combines across GPUs. Running the steps and the metrics is shared.
    """

    metrics: Mapping[str, torchmetrics.Metric] = MappingProxyType({})

    def forward(self, model: torch.nn.Module, batch: Batch) -> ModelOutput:
        return model(batch)

    @abstractmethod
    def compute_loss(self, outputs: ModelOutput, batch: Batch) -> torch.Tensor: ...

    def training_step(self, model: torch.nn.Module, batch: Batch) -> dict[str, torch.Tensor]:
        outputs = self.forward(model, batch)
        return {"loss": self.compute_loss(outputs, batch)}

    def validation_step(self, model: torch.nn.Module, batch: Batch) -> dict[str, torch.Tensor]:
        outputs = self.forward(model, batch)
        self.update_metrics(outputs, batch)
        return {"loss": self.compute_loss(outputs, batch)}

    def update_metrics(self, outputs: ModelOutput, batch: Batch) -> None:
        """Feed one batch to the metrics: by default the model's logits and the batch's labels.
        Override when a metric needs something else."""
        for metric in self.metrics.values():
            metric.update(output_logits(outputs), batch[LABELS])

    def compute_metrics(self) -> dict[str, float]:
        """Every metric as plain numbers. A metric with one value per class becomes
        ``<name>/<class>``, named by the task's ``class_names`` when it has them."""
        out: dict[str, float] = {}
        for name, metric in self.metrics.items():
            value = metric.compute()
            if value.ndim == 0:
                out[name] = float(value)
                continue
            classes = getattr(self, "class_names", None) or range(len(value))
            out.update({f"{name}/{cls}": float(v) for cls, v in zip(classes, value, strict=True)})
        return out

    def reset_metrics(self) -> None:
        for metric in self.metrics.values():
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

    ``prepare`` downloads or extracts. Lightning calls it on one process per machine while the
    others wait, so it needs no rank checks. ``root`` runs on every process afterwards.
    """

    def prepare(self) -> None:
        """Fetch the data if it is not there yet. Does nothing by default."""

    @abstractmethod
    def root(self) -> Path:
        """The local folder that holds the data. Datasets receive it as ``root``."""

    @abstractmethod
    def describe(self) -> DataSourceInfo: ...


class ExperimentLogger(Logger):
    """Where configs, metrics, and models of a run are recorded.

    A Lightning ``Logger``, so Lightning sends it the metrics, plus hooks for what deepkeel records
    about a run. Only ``log_metrics`` is required. Every other hook does nothing by default, so a
    logger for a new backend can start small.
    """

    @property
    def experiment_key(self) -> str | None:
        """Identifies the experiment, so a resumed run continues it. ``None`` if the backend has none."""
        return None

    @property
    def name(self) -> str | None:
        return type(self).__name__

    @property
    def version(self) -> str | int | None:
        return self.experiment_key

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...

    def log_hyperparams(self, params: Any, *args: Any, **kwargs: Any) -> None: ...

    def log_config(self, config: dict[str, Any]) -> None: ...

    def log_data_source(self, info: DataSourceInfo) -> None: ...

    def log_environment(self, env: dict[str, Any]) -> None: ...

    def log_pipeline(self, path: Path, name: str, register_as: str | None = None) -> None: ...

    def finish(self) -> None:
        """The whole run is over, including the pipeline export. Lightning's own ``finalize`` is
        called earlier, after each fit and validation."""
