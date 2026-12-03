import torch

from deepkeel.data.datasets import SyntheticClassification
from deepkeel.models import build_model
from deepkeel.tasks import ClassificationTask
from deepkeel.training import EMA, EarlyStopping, ModelCheckpoint, Trainer

MODEL = {"backbone": {"name": "mlp", "in_features": 8, "hidden": 32}, "head": {"name": "linear", "num_classes": 3}}


def _data():
    kw = {"num_samples": 256, "in_features": 8, "num_classes": 3}
    return SyntheticClassification(split="train", **kw), SyntheticClassification(split="val", **kw)


def _trainer(tmp_path, **kw):
    base = dict(precision="32", batch_size=32, max_epochs=3, num_workers=0, log_every_n_steps=1000,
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
    assert second.resumed_from is not None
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
    small.strategy.build_sampler = big.strategy.build_sampler  # identical sample order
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
    trainer = _trainer(tmp_path, max_epochs=5, callbacks=[EMA(decay=0.9), EarlyStopping(patience=1, min_delta=10.0)])
    trainer.fit(build_model(MODEL), train, val)
    assert trainer.epoch < 4  # stopped early


def test_bf16_mixed_on_cpu_is_close_to_fp32(tmp_path):
    train, val = _data()
    torch.manual_seed(0)
    a = _trainer(tmp_path / "a", precision="32", resume_from=None)
    a.fit(build_model(MODEL), train, val)
    torch.manual_seed(0)
    b = _trainer(tmp_path / "b", precision="bf16-mixed", resume_from=None)
    b.fit(build_model(MODEL), train, val)
    assert abs(a.validate()["val/loss"] - b.validate()["val/loss"]) < 0.1
