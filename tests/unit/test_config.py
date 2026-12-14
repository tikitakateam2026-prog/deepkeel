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


def test_precision_uses_lightning_names_and_reads_the_old_ones():
    assert load_config(BASE, ["trainer.precision=16-mixed"]).trainer.precision == "16-mixed"
    assert load_config(BASE, ["trainer.precision=32"]).trainer.precision == "32-true"
    assert load_config(BASE, ["trainer.precision=fp16-mixed"]).trainer.precision == "16-mixed"


def test_lightning_arguments_pass_through():
    cfg = load_config(BASE, ["trainer.lightning={val_check_interval: 0.5}", "trainer.strategy=ddp_spawn"])
    assert cfg.trainer.lightning == {"val_check_interval": 0.5}
    assert cfg.trainer.strategy == "ddp_spawn"


def test_overrides_do_not_change_the_given_dict():
    load_config(BASE, ["data.dataset.num_samples=7", "trainer.fast_dev_run=true"])
    assert BASE["data"] == {"dataset": {"name": "synthetic_classification"}} and "trainer" not in BASE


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


def test_extends_replace_and_empty_dict(tmp_path):
    import yaml

    (tmp_path / "base.yaml").write_text(yaml.safe_dump({**BASE, "finetune": {"lr_multipliers": {"backbone": 0.1}}}))
    child = tmp_path / "child.yaml"
    child.write_text(yaml.safe_dump({"extends": "base.yaml", "finetune": {"lr_multipliers": {}},
                                     "model": {"_replace": True, "name": "custom_net"}}))
    cfg = load_config(child, import_project=False)
    assert cfg.finetune.lr_multipliers == {}
    assert cfg.model == {"name": "custom_net"}
