import pytest

from deepkeel.config import ConfigError, load_config

BASE = {
    "data": {"dataset": {"name": "synthetic_classification"}},
    "model": {"backbone": {"name": "mlp", "in_features": 8}, "head": {"name": "linear", "num_classes": 3}},
    "task": {"name": "classification", "num_classes": 3},
}


def test_defaults_and_overrides():
    cfg = load_config(BASE, ["trainer.devices=4", "optim.lr=1e-4", "tracking.tags=[a, b]"])
    assert cfg.trainer.devices == 4
    assert cfg.optim.lr == pytest.approx(1e-4)
    assert cfg.tracking.tags == ["a", "b"]
    assert cfg.trainer.precision == "bf16-mixed"


def test_typo_is_an_error():
    with pytest.raises(ConfigError, match="trainer.max_epoch"):
        load_config(BASE, ["trainer.max_epoch=3"])


def test_invalid_value_is_an_error():
    with pytest.raises(ConfigError, match="precision"):
        load_config(BASE, ["trainer.precision=bf17"])


def test_model_needs_name_or_backbone_and_head():
    with pytest.raises(ConfigError, match="model"):
        load_config({**BASE, "model": {"head": {"name": "linear"}}})


def test_unfreeze_requires_freeze():
    with pytest.raises(ConfigError, match="not frozen"):
        load_config(BASE, ["finetune.unfreeze_at_epoch={backbone: 2}"])


def test_extends(tmp_path):
    (tmp_path / "base.yaml").write_text("trainer: {max_epochs: 7}\n")
    child = tmp_path / "child.yaml"
    import yaml

    child.write_text(yaml.safe_dump({"extends": "base.yaml", **BASE}))
    assert load_config(child).trainer.max_epochs == 7
