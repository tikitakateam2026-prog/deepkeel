"""deepkeel: the base deep learning infrastructure every model project is built on.

Everything a project should import is available here or in a domain package such as
``deepkeel.vision``. Anything else is internal and may change in any release. Training runs on
PyTorch Lightning: ``Trainer`` builds a ``lightning.Trainer``, and ``TaskModule`` and ``DataModule``
are the Lightning module and data module it trains.

    from deepkeel import Trainer, Pipeline, DATASETS, HEADS, load_config
"""

from deepkeel.__about__ import __version__
from deepkeel.config import ConfigError, ExperimentConfig, load_config
from deepkeel.core.interfaces import (
    Augmentation,
    DataSource,
    DataSourceInfo,
    ExperimentLogger,
    Metric,
    Postprocessor,
    Preprocessor,
    RunRecords,
    Task,
)
from deepkeel.core.registry import (
    AUGMENTATIONS,
    BACKBONES,
    CALLBACKS,
    DATA_SOURCES,
    DATASETS,
    HEADS,
    LOGGERS,
    LOSSES,
    METRICS,
    MODELS,
    NECKS,
    OPTIMIZERS,
    POSTPROCESSORS,
    PREPROCESSORS,
    SCHEDULERS,
    TASKS,
)
from deepkeel.data import BaseDataset, DataModule, build_dataloader, validate_dataset
from deepkeel.metrics import TorchMetric
from deepkeel.models import BackboneHeadModel, build_model, load_weights
from deepkeel.pipeline import Pipeline
from deepkeel.postprocessing import ClassificationPostprocessor
from deepkeel.tasks import BaseTask, ClassificationTask, MultiLabelTask, RegressionTask
from deepkeel.training import (
    EMA,
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    ProgressiveUnfreeze,
    TaskModule,
    Trainer,
)
from deepkeel.training.run import run_training

__all__ = [
    "__version__",
    # configuration
    "ConfigError", "ExperimentConfig", "load_config",
    # registries
    "AUGMENTATIONS", "BACKBONES", "CALLBACKS", "DATA_SOURCES", "DATASETS", "HEADS", "LOGGERS", "LOSSES",
    "METRICS", "MODELS", "NECKS", "OPTIMIZERS", "POSTPROCESSORS", "PREPROCESSORS", "SCHEDULERS",
    "TASKS",
    # base classes for components
    "Augmentation", "DataSource", "DataSourceInfo", "ExperimentLogger", "Metric",
    "Postprocessor", "Preprocessor", "RunRecords", "Task",
    # building blocks
    "BaseDataset", "build_dataloader", "validate_dataset", "BackboneHeadModel", "build_model", "load_weights",
    "BaseTask", "ClassificationTask", "MultiLabelTask", "RegressionTask", "ClassificationPostprocessor",
    "TorchMetric",
    # training (on PyTorch Lightning) and inference
    "Trainer", "TaskModule", "DataModule", "Callback", "EMA", "EarlyStopping", "ModelCheckpoint",
    "ProgressiveUnfreeze", "run_training", "Pipeline",
]
