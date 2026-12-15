import pytest
import torch
from lightning.pytorch.loggers import Logger
from torchmetrics import Metric

import deepkeel  # noqa: F401  (registers the built-in components)
from deepkeel.core.interfaces import (
    Augmentation,
    DataSource,
    DataSourceInfo,
    ExperimentLogger,
    Postprocessor,
    Preprocessor,
    Task,
)
from deepkeel.core.registry import (
    AUGMENTATIONS,
    DATA_SOURCES,
    LOGGERS,
    POSTPROCESSORS,
    PREPROCESSORS,
    TASKS,
)


@pytest.mark.parametrize("registry, base", [
    (PREPROCESSORS, Preprocessor), (POSTPROCESSORS, Postprocessor), (TASKS, Task),
    (DATA_SOURCES, DataSource), (LOGGERS, ExperimentLogger), (LOGGERS, Logger), (AUGMENTATIONS, Augmentation),
])
def test_built_in_components_inherit_their_base(registry, base):
    for name in registry:
        assert issubclass(registry.get(name), base), f"{registry.kind} '{name}' does not inherit {base.__name__}"


def test_missing_required_method_fails_when_built():
    class NoStateDict(Preprocessor):
        def preprocess(self, raw):
            return {"inputs": torch.as_tensor(raw)}

    with pytest.raises(TypeError, match="state_dict"):
        NoStateDict()


def test_preprocessor_collates_by_default():
    class Scale(Preprocessor):
        def preprocess(self, raw):
            return {"inputs": torch.as_tensor(raw, dtype=torch.float32)}

        def state_dict(self):
            return {}

    pre = Scale()
    batch = pre.collate([pre.preprocess([1, 2]), pre.preprocess([3, 4])])
    assert batch["inputs"].shape == (2, 2)


def test_logger_needs_only_log_metrics():
    class Recorder(ExperimentLogger):
        def __init__(self):
            self.seen = []

        def log_metrics(self, metrics, step=None):
            self.seen.append((step, metrics))

    logger = Recorder()
    logger.log_config({"a": 1})
    logger.log_environment({})
    logger.log_data_source(DataSourceInfo(source="test"))
    logger.log_pipeline("runs/x/pipeline", "x")
    logger.log_metrics({"loss": 0.5}, step=1)
    logger.log_hyperparams({"lr": 1e-3})  # Lightning calls these two on every logger
    logger.finalize("success")
    logger.finish()
    assert isinstance(logger, Logger)
    assert logger.experiment_key is None
    assert logger.seen == [(1, {"loss": 0.5})]


def test_task_needs_only_compute_loss_and_metrics():
    class MeanTask(Task):
        def compute_loss(self, outputs, batch):
            return outputs["logits"].mean()

    task = MeanTask()
    model = torch.nn.Sequential()
    model.forward = lambda batch: {"logits": batch["inputs"]}
    assert task.training_step(model, {"inputs": torch.ones(2, 3)})["loss"].item() == 1.0
    assert task.compute_metrics() == {}
    assert task.default_postprocessor() is None


def test_built_in_tasks_use_torchmetrics():
    for name, args in [("classification", {"num_classes": 3}), ("multilabel", {"num_labels": 3}), ("regression", {})]:
        task = TASKS.build(name, **args)
        assert task.metrics and all(isinstance(m, Metric) for m in task.metrics.values()), name


def test_data_source_info_rejects_unknown_fields():
    with pytest.raises(ValueError, match="extra"):
        DataSourceInfo(source="local", pth="typo")
