import inspect

import pytest
import torch
from pydantic import BaseModel, ValidationError

import deepkeel  # noqa: F401  (registers the built-in components)
from deepkeel.config.schema import DataConfig
from deepkeel.core import registry as registries
from deepkeel.core.interfaces import DataSource, DataSourceInfo
from deepkeel.core.registry import DATA_SOURCES, HEADS, LOSSES, PREPROCESSORS, TASKS, Registry
from deepkeel.core.validation import is_validated
from deepkeel.data.builder import build_datasets
from deepkeel.data.preprocessing import IdentityPreprocessor
from deepkeel.training.strategies import DDPStrategy, Strategy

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
        registries.CALLBACKS.build({"name": "early_stopping", "mode": "minimum"})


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


def test_strategy_fields_are_validated():
    with pytest.raises(ValidationError, match="nodes"):
        Strategy(nodes=0)
    with pytest.raises(ValidationError, match="Extra inputs"):
        DDPStrategy(find_unused=True)
    strategy = DDPStrategy()
    strategy.rank, strategy.world_size, strategy.local_rank = 1, 2, 1
    strategy.device = torch.device("cuda", 1)
    assert not strategy.is_main_process and not strategy.is_local_main
    with pytest.raises(ValidationError, match="rank"):
        strategy.rank = -1
    with pytest.raises(ValidationError, match="device"):
        strategy.device = "cuda"


def test_the_same_strategy_object_reaches_the_data_source(tmp_path):
    seen = []

    class Info(DataSourceInfo):
        source: str = "recording"

    @DATA_SOURCES.register("recording", override=True)
    class Recording(DataSource):
        def prepare(self, strategy=None):
            seen.append(strategy)
            return tmp_path

        def describe(self):
            return Info()

    strategy = DDPStrategy()
    cfg = DataConfig(source={"type": "recording"}, dataset={"name": "synthetic_classification", "num_samples": 4})
    build_datasets(cfg, IdentityPreprocessor(), strategy=strategy)
    assert seen == [strategy] and seen[0] is strategy
