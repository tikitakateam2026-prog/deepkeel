"""Training and inference from Python instead of a config file.

    python examples/python_api.py
"""

import torch
from lightning.pytorch.callbacks import EarlyStopping

from deepkeel import ClassificationTask, ModelCheckpoint, Pipeline, Trainer, build_model
from deepkeel.data.datasets import SyntheticClassification
from deepkeel.data.preprocessing import IdentityPreprocessor
from deepkeel.postprocessing import ClassificationPostprocessor


def main() -> None:
    pre = IdentityPreprocessor()
    train = SyntheticClassification(split="train", preprocessor=pre, num_samples=2048, in_features=32, num_classes=4)
    val = SyntheticClassification(split="val", preprocessor=pre, num_samples=512, in_features=32, num_classes=4)

    model_cfg = {"backbone": {"name": "mlp", "in_features": 32, "hidden": 128},
                 "head": {"name": "linear", "num_classes": 4}}
    model = build_model(model_cfg)

    trainer = Trainer(
        ClassificationTask(num_classes=4),
        precision="bf16-mixed",
        batch_size=64,
        max_epochs=10,
        num_workers=0,
        optim={"lr": 3e-3, "warmup_steps": 20},
        callbacks=[ModelCheckpoint(monitor="val/accuracy", mode="max"), EarlyStopping(monitor="val/accuracy", mode="max")],
        output_dir="runs/python-api",
    )
    model = trainer.fit(model, train, val)
    print(trainer.validate())

    pipeline = Pipeline(pre, model, ClassificationPostprocessor(class_names=["n", "e", "s", "w"]),
                        metadata={"model": model_cfg})
    pipeline.save("runs/python-api/pipeline")
    print(Pipeline.load("runs/python-api/pipeline").predict([torch.randn(32) for _ in range(3)]))


if __name__ == "__main__":  # required for DataLoader workers on Windows
    main()
