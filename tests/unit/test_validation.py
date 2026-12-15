import inspect

import pytest
from pydantic import BaseModel, ValidationError

import deepkeel  # noqa: F401  (registers the built-in components)
from deepkeel.config.schema import DataConfig
from deepkeel.core import registry as registries
from deepkeel.core.interfaces import DataSource, DataSourceInfo
from deepkeel.core.registry import DATA_SOURCES, HEADS, LOSSES, PREPROCESSORS, TASKS, Registry
from deepkeel.core.validation import is_validated
from deepkeel.data.builder import build_datasets
from deepkeel.data.preprocessing import IdentityPreprocessor
from deepkeel.tasks import ClassificationTask
from deepkeel.training import Trainer

ALL = [(reg, name) for reg in vars(registries).values() if isinstance(reg, Registry) for name in reg]


@pytest.mark.parametrize("registry, name", ALL, ids=[f"{r.kind}:{n}" for r, n in ALL])
def test_registered_components_validate_their_arguments(registry, name):
    obj = registry.get(name)
    if inspect.isclass(obj) and issubclass(obj, BaseModel):
        return  # pydantic validates its own fields
    target = obj.__init__ if inspect.isclass(obj) else obj
    if target is object.__init__:
        return  # takes no arguments
    assert is_validated(target), f"{registry.kind} '{name}' does not validate its arguments"


def test_wrong_argument_type_fails_when_built():
    with pytest.raises(ValidationError, match="in_features"):
        HEADS.build({"name": "linear", "in_features": "eight", "num_classes": 3})
    with pytest.raises(ValidationError, match="mode"):
        registries.CALLBACKS.build({"name": "model_checkpoint", "mode": "minimum"})


def test_config_shaped_values_are_accepted():
    # YAML gives ints where floats are expected and lists where tuples are expected.
    assert LOSSES.build({"name": "focal", "gamma": 2, "class_weights": [1, 2, 3]})
    pre = PREPROCESSORS.build({"name": "standardize", "mean": [1, 2], "std": 1})
    assert pre.state_dict()["mean"] == [1.0, 2.0]
    assert TASKS.build({"name": "classification", "num_classes": 3, "label_smoothing": 0})


def test_register_without_validation_leaves_the_class_alone():
    class Foreign:
        def __init__(self, x: int):
            self.x = x

    Registry("test").register("foreign", validate=False)(Foreign)
    assert not is_validated(Foreign.__init__)
    assert Foreign("not an int").x == "not an int"


def test_trainer_arguments_are_validated(tmp_path):
    with pytest.raises(ValidationError, match="instance of Task"):
        Trainer("classification", output_dir=tmp_path)
    with pytest.raises(ValidationError, match="accelerator"):
        Trainer(ClassificationTask(3), accelerator="gpus", output_dir=tmp_path)


def test_data_source_prepares_then_reports_its_root(tmp_path):
    calls = []

    class Info(DataSourceInfo):
        source: str = "recording"

    @DATA_SOURCES.register("recording", override=True)
    class Recording(DataSource):
        def prepare(self):
            calls.append("prepare")

        def root(self):
            calls.append("root")
            return tmp_path

        def describe(self):
            return Info()

    cfg = DataConfig(source={"type": "recording"}, dataset={"name": "synthetic_classification", "num_samples": 4})
    datasets, info = build_datasets(cfg, IdentityPreprocessor())
    assert calls == ["prepare", "root"] and datasets["train"].root == tmp_path and info == Info()
    build_datasets(cfg, IdentityPreprocessor(), prepare=False)  # the data module prepares in its own hook
    assert calls == ["prepare", "root", "root"]
