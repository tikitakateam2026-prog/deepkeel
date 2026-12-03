import pytest
import torch
from safetensors.torch import save_file

from deepkeel.config.schema import FinetuneConfig
from deepkeel.models import apply_finetune, build_model, load_weights, param_groups

CFG = {"backbone": {"name": "mlp", "in_features": 8, "hidden": 16}, "head": {"name": "linear", "num_classes": 3}}


def test_build_and_forward():
    model = build_model(CFG)
    out = model({"inputs": torch.randn(4, 8)})
    assert out["logits"].shape == (4, 3)


def test_freeze_backbone_excludes_it_from_param_groups():
    model = apply_finetune(build_model(CFG), FinetuneConfig(freeze=["backbone"]))
    groups = param_groups(model, 1e-3, 0.01)
    in_groups = {id(p) for g in groups for p in g["params"]}
    assert not any(id(p) in in_groups for p in model.backbone.parameters())
    assert all(id(p) in in_groups for p in model.head.parameters())


def test_lr_multipliers_and_no_decay():
    groups = param_groups(build_model(CFG), 1e-3, 0.05, {"backbone": 0.1})
    by_name = {g["name"]: g for g in groups}
    assert by_name["backbone"]["lr"] == pytest.approx(1e-4)
    assert by_name["backbone/no_decay"]["weight_decay"] == 0.0
    assert by_name["default"]["lr"] == pytest.approx(1e-3)


def test_unknown_module_name_is_clear():
    with pytest.raises(AttributeError, match="describe-model"):
        apply_finetune(build_model(CFG), FinetuneConfig(freeze=["bakbone"]))


def test_load_weights_reports_head_mismatch(tmp_path):
    src = build_model(CFG)
    path = tmp_path / "w.safetensors"
    save_file({k: v.contiguous() for k, v in src.state_dict().items()}, str(path))

    other = build_model({**CFG, "head": {"name": "linear", "num_classes": 5}})
    with pytest.raises(RuntimeError, match="mismatched=2"):
        load_weights(other, path, strict=True)
    report = load_weights(other, path, strict=False)
    assert len(report.mismatched) == 2
    assert torch.equal(other.backbone.stem.weight, src.backbone.stem.weight)
