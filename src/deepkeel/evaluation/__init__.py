"""Standalone evaluation of a saved pipeline, with exactly the preprocessing and model used in production."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from deepkeel.config.schema import ExperimentConfig
from deepkeel.core.interfaces import Task
from deepkeel.core.registry import TASKS
from deepkeel.data.builder import build_datasets
from deepkeel.data.loaders import build_dataloader
from deepkeel.pipeline import Pipeline
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)


@torch.inference_mode()
def evaluate(pipeline: Pipeline, dataset: Any, task: Task, batch_size: int = 64, num_workers: int = 0,
             predictions_path: str | Path | None = None) -> dict[str, float]:
    loader = build_dataloader(dataset, batch_size, collate_fn=pipeline.preprocessor.collate,
                              num_workers=num_workers, pin_memory=False, train=False)
    task.reset_metrics()
    loss_sum, count = 0.0, 0
    writer = open(predictions_path, "w", encoding="utf-8") if predictions_path else None
    try:
        for batch in loader:
            batch = {k: v.to(pipeline.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            outputs = pipeline.model(batch)
            for metric in task.metrics:
                metric.update(outputs, batch)
            n = int(batch["labels"].shape[0])
            loss_sum += float(task.compute_loss(outputs, batch)) * n
            count += n
            if writer and pipeline.postprocessor is not None:
                for pred, label in zip(pipeline.postprocessor.postprocess(outputs, batch), batch["labels"].tolist(), strict=True):
                    writer.write(json.dumps({**pred, "target": label}, default=str) + "\n")
    finally:
        if writer:
            writer.close()
    return {"loss": loss_sum / max(count, 1), **task.compute_metrics()}


def evaluate_from_config(cfg: ExperimentConfig, pipeline_uri: str, split: str = "test", batch_size: int = 64,
                         output_dir: str | Path | None = None) -> dict[str, float]:
    pipeline = Pipeline.load(pipeline_uri)
    datasets, source = build_datasets(cfg.data, pipeline.preprocessor, None, None, splits=(split,))
    if split not in datasets:
        raise FileNotFoundError(f"Split '{split}' was not found in the data source")
    preds = Path(output_dir) / f"predictions_{split}.jsonl" if output_dir else None
    if preds:
        preds.parent.mkdir(parents=True, exist_ok=True)
    metrics = evaluate(pipeline, datasets[split], TASKS.build(cfg.task), batch_size, cfg.data.num_workers, preds)
    if output_dir:
        report = {"pipeline": str(pipeline_uri), "split": split, "data": source.model_dump(mode="json") if source else None, "metrics": metrics}
        (Path(output_dir) / f"eval_{split}.json").write_text(json.dumps(report, indent=2, default=str))
    return metrics
