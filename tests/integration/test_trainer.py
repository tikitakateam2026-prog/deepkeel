import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import EarlyStopping, EMAWeightAveraging, Timer

from deepkeel.data import DataModule
from deepkeel.data.datasets import SyntheticClassification
from deepkeel.models import build_model
from deepkeel.tasks import ClassificationTask
from deepkeel.training import ModelCheckpoint, TaskModule, Trainer
from deepkeel.training.callbacks import build_callbacks
from deepkeel.training.trainer import latest_checkpoint

MODEL = {"backbone": {"name": "mlp", "in_features": 8, "hidden": 32}, "head": {"name": "linear", "num_classes": 3}}


def _data():
    kw = {"num_samples": 256, "in_features": 8, "num_classes": 3}
    return SyntheticClassification(split="train", **kw), SyntheticClassification(split="val", **kw)


def _trainer(tmp_path, **kw):
    base = dict(precision="32-true", batch_size=32, max_epochs=3, num_workers=0, log_every_n_steps=1000,
                output_dir=tmp_path, optim={"lr": 3e-3, "warmup_steps": 0}, accelerator="cpu")
    base.update(kw)
    return Trainer(ClassificationTask(3), **base)


def test_learns_synthetic_task(tmp_path):
    train, val = _data()
    trainer = _trainer(tmp_path, max_epochs=8, callbacks=[ModelCheckpoint(monitor="val/accuracy", mode="max")])
    trainer.fit(build_model(MODEL), train, val)
    assert trainer.validate()["val/accuracy"] > 0.85


def test_overfit_one_batch(tmp_path):
    train, _ = _data()
    trainer = _trainer(tmp_path, max_epochs=60, overfit_batches=1, resume_from=None)
    trainer.fit(build_model(MODEL), train)
    assert trainer.validate()["val/loss"] < 0.05


def test_resume_equals_uninterrupted(tmp_path):
    train, _ = _data()
    torch.manual_seed(0)
    # A constant schedule: the interrupted run is configured for fewer epochs than the full one.
    const = {"lr": 3e-3, "schedule": "constant"}
    full = _trainer(tmp_path / "full", max_epochs=4, seed=1, optim=const)
    reference = full.fit(build_model(MODEL), train)

    torch.manual_seed(0)
    first = _trainer(tmp_path / "split", max_epochs=2, seed=1, optim=const)
    first.fit(build_model(MODEL), train)
    # The second run has a fresh model and picks up the checkpoint of the first automatically.
    torch.manual_seed(123)
    second = _trainer(tmp_path / "split", max_epochs=4, seed=1, optim=const)
    resumed = second.fit(build_model(MODEL), train)
    assert second.resumed_from == latest_checkpoint(tmp_path / "split")
    assert first.resumed_from is None and second.lightning.current_epoch == 4
    for (k, a), (_, b) in zip(reference.state_dict().items(), resumed.state_dict().items(), strict=True):
        assert torch.allclose(a, b, atol=1e-5), k


def test_gradient_accumulation_matches_large_batch(tmp_path):
    train, _ = _data()
    torch.manual_seed(0)
    big = _trainer(tmp_path / "a", max_epochs=1, batch_size=64, grad_clip=None, resume_from=None, seed=3)
    m1 = big.fit(build_model(MODEL), train)
    torch.manual_seed(0)
    small = _trainer(tmp_path / "b", max_epochs=1, batch_size=16, grad_accumulation=4, grad_clip=None,
                     resume_from=None, seed=3)
    m2 = small.fit(build_model(MODEL), train)
    for a, b in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-4)


def test_frozen_backbone_does_not_change(tmp_path):
    train, _ = _data()
    model = build_model(MODEL)
    before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    trainer = _trainer(tmp_path, max_epochs=1, finetune={"freeze": ["backbone"]}, resume_from=None)
    trained = trainer.fit(model, train)
    for k, v in trained.backbone.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_progressive_unfreeze(tmp_path):
    train, _ = _data()
    model = build_model(MODEL)
    before = model.backbone.stem.weight.clone()
    trainer = _trainer(tmp_path, max_epochs=2, resume_from=None,
                       finetune={"freeze": ["backbone"], "unfreeze_at_epoch": {"backbone": 1}})
    trained = trainer.fit(model, train)
    assert not torch.equal(trained.backbone.stem.weight, before)
    assert all(p.requires_grad for p in trained.backbone.parameters())


def test_ema_and_early_stopping_run(tmp_path):
    train, val = _data()
    callbacks = [EMAWeightAveraging(decay=0.9), EarlyStopping(monitor="val/loss", patience=1, min_delta=10.0)]
    trainer = _trainer(tmp_path, max_epochs=5, callbacks=callbacks)
    trainer.fit(build_model(MODEL), train, val)
    assert trainer.lightning.current_epoch < 4  # stopped early


def test_bf16_mixed_on_cpu_is_close_to_fp32(tmp_path):
    train, val = _data()
    torch.manual_seed(0)
    a = _trainer(tmp_path / "a", precision="32-true", resume_from=None)
    a.fit(build_model(MODEL), train, val)
    torch.manual_seed(0)
    b = _trainer(tmp_path / "b", precision="bf16-mixed", resume_from=None)
    b.fit(build_model(MODEL), train, val)
    assert abs(a.validate()["val/loss"] - b.validate()["val/loss"]) < 0.1


def test_checkpoints_keep_last_and_best(tmp_path):
    train, val = _data()
    best = ModelCheckpoint(monitor="val/accuracy", mode="max")
    trainer = _trainer(tmp_path, max_epochs=5, keep_last=2, callbacks=[best])
    trainer.fit(build_model(MODEL), train, val)
    names = sorted(p.name for p in (tmp_path / "checkpoints").iterdir())
    assert names == ["best.ckpt", "last.ckpt", "step00000032.ckpt", "step00000040.ckpt"]
    assert best.best_model_path.endswith("best.ckpt")
    # restore_best: the model that fit returns scores what the best checkpoint scored.
    assert trainer.validate()["val/accuracy"] == pytest.approx(float(best.best_model_score))


def test_lightning_arguments_and_trainer_are_exposed(tmp_path):
    train, val = _data()
    trainer = _trainer(tmp_path, max_epochs=1, lightning={"limit_train_batches": 3, "num_sanity_val_steps": 0})
    assert isinstance(trainer.lightning, L.Trainer)
    trainer.fit(build_model(MODEL), train, val)
    assert trainer.lightning.global_step == 3 and trainer.lightning.current_epoch == 1


def test_module_and_datamodule_work_with_a_plain_lightning_trainer(tmp_path):
    train, val = _data()
    module = TaskModule(build_model(MODEL), ClassificationTask(3), optim={"lr": 3e-3})
    lightning = L.Trainer(max_epochs=6, accelerator="cpu", logger=False, enable_checkpointing=False,
                          enable_progress_bar=False, default_root_dir=tmp_path)
    lightning.fit(module, datamodule=DataModule(train, val, batch_size=32, num_workers=0))
    assert lightning.callback_metrics["val/accuracy"] > 0.8
    assert {"val/loss", "val/macro_f1", "train/loss"} <= set(lightning.callback_metrics)


def test_callbacks_by_name_and_by_class_path():
    built = build_callbacks([{"name": "early_stopping", "monitor": "val/loss", "patience": 2},
                             {"name": "ema", "decay": 0.99},
                             {"name": "model_checkpoint", "monitor": "val/accuracy", "mode": "max"},
                             {"name": "lightning.pytorch.callbacks.Timer", "duration": "00:00:10:00"}])
    assert type(built[0]) is EarlyStopping and built[0].patience == 2  # Lightning's own classes
    assert type(built[1]) is EMAWeightAveraging and isinstance(built[2], ModelCheckpoint) and type(built[3]) is Timer
    with pytest.raises(KeyError, match="model_checkpoint"):
        build_callbacks([{"name": "model_checkpont"}])


def test_non_finite_loss_stops_with_a_clear_error(tmp_path):
    train, _ = _data()
    trainer = _trainer(tmp_path, max_epochs=1, resume_from=None, optim={"lr": 1e30}, grad_clip=None)
    with pytest.raises(FloatingPointError, match="lower learning rate"):
        trainer.fit(build_model(MODEL), train)
