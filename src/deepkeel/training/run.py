"""Runs one experiment from a config: what ``deepkeel train`` does on every process.

1. set up the strategy (processes, GPUs, seeds);
2. start tracking (rank 0), continuing the same experiment when resuming;
3. prepare data from its source (one download per machine) and check the data contract;
4. build the model, preprocessor, task, and callbacks;
5. train;
6. export the trained model as a Pipeline, log it, and optionally register it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from deepkeel.config.loader import save_config
from deepkeel.config.schema import ExperimentConfig
from deepkeel.core.registry import POSTPROCESSORS, TASKS
from deepkeel.data.builder import build_augment, build_datasets, build_preprocessor
from deepkeel.data.validation import validate_dataset
from deepkeel.models.builder import build_model
from deepkeel.models.finetune import unwrap
from deepkeel.pipeline import Pipeline
from deepkeel.tracking import build_logger
from deepkeel.training.callbacks import build_callbacks
from deepkeel.training.checkpointing import CheckpointManager
from deepkeel.training.strategies import Strategy, build_strategy
from deepkeel.training.trainer import Trainer, peek_tracking_key
from deepkeel.utils.logging import add_file_handler, get_logger
from deepkeel.utils.repro import environment_info

log = get_logger(__name__)


def preprocessor_defaults(model: Any) -> dict[str, Any]:
    """Settings the pretrained weights expect (size, mean, std, tokenizer ...), if the backbone knows them."""
    backbone = getattr(unwrap(model), "backbone", unwrap(model))
    hook = getattr(backbone, "preprocessor_defaults", None)
    return dict(hook()) if callable(hook) else {}


def run_training(cfg: ExperimentConfig) -> dict[str, Any]:
    t = cfg.trainer
    strategy = build_strategy(t.strategy, accelerator=t.accelerator, seed=t.seed, deterministic=t.deterministic,
                              sync_batchnorm=t.sync_batchnorm, nodes=t.nodes, devices=t.devices)
    strategy.setup_environment()
    run_dir = Path(cfg.output.dir)
    if strategy.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        add_file_handler(str(run_dir / "train.log"))
        save_config(cfg, run_dir / "config.yaml")
    strategy.barrier()

    # Tracking: continue the same experiment when resuming.
    resume_path = None if t.fast_dev_run else CheckpointManager(run_dir, strategy).resolve_resume(t.resume_from)
    logger = build_logger(cfg.tracking, strategy, run_dir, experiment_key=peek_tracking_key(resume_path))
    config_dict = cfg.model_dump(mode="json")
    logger.log_config(config_dict)
    logger.log_environment(environment_info())

    # Model first: its pretrained weights decide the preprocessing.
    model = build_model(cfg.model)
    pre_spec = dict(cfg.data.preprocessor)
    defaults = preprocessor_defaults(model) if pre_spec.get("from_pretrained") else {}
    preprocessor = build_preprocessor(pre_spec, **defaults)
    augment = build_augment(cfg.data.augment, **({"size": preprocessor.size} if hasattr(preprocessor, "size") else {}))

    datasets, source = build_datasets(cfg.data, preprocessor, augment, strategy, splits=("train", "val"))
    num_classes = cfg.task.get("num_classes")
    validate_dataset(datasets["train"], cfg.data.validate_samples, num_classes=num_classes, name="train dataset")
    if "val" in datasets:
        validate_dataset(datasets["val"], cfg.data.validate_samples, num_classes=num_classes, name="val dataset")
    if source:
        logger.log_data_source(source)

    task = TASKS.build(cfg.task)
    trainer = Trainer.from_config(
        t, task, strategy=strategy, optim=cfg.optim, finetune=cfg.finetune, callbacks=build_callbacks(cfg.callbacks), logger=logger,
        output_dir=run_dir, keep_last=cfg.output.keep_last, num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory, collate_fn=preprocessor.collate, config=config_dict,
    )
    trained = trainer.fit(model, datasets["train"], datasets.get("val"))
    metrics = trainer.validate() if "val" in datasets else {}
    if metrics:
        logger.log_metrics({f"final/{k}": v for k, v in metrics.items()}, step=trainer.global_step)

    pipeline_dir = None
    if cfg.output.save_pipeline and not t.fast_dev_run and not trainer._preempted.is_set():
        state = _export_state(trained, trainer, strategy)  # collective under FSDP
        if strategy.is_main_process:
            export_model = build_model(cfg.model, for_inference=True)
            export_model.load_state_dict(state)
            post_spec = cfg.postprocessor or task.default_postprocessor() or {"name": "raw"}
            pipeline = Pipeline(preprocessor, export_model, POSTPROCESSORS.build(post_spec), device="cpu", metadata={
                "model": cfg.model,
                "task": cfg.task,
                "metrics": metrics,
                "data": source.model_dump(mode="json") if source else None,
                "training": {"precision": t.precision, "strategy": strategy.name, "epochs": trainer.epoch,
                             "steps": trainer.global_step, "tracking_key": logger.experiment_key},
            })
            pipeline_dir = pipeline.save(run_dir / "pipeline")
            name = cfg.output.register_model or cfg.tracking.experiment_name or run_dir.name
            logger.log_pipeline(pipeline_dir, name, register_as=cfg.output.register_model)
    strategy.barrier()
    logger.finish()
    strategy.teardown()
    return {"metrics": metrics, "pipeline": pipeline_dir, "run_dir": run_dir}


def _export_state(trained: nn.Module, trainer: Trainer, strategy: Strategy) -> dict[str, torch.Tensor]:
    if hasattr(trained, "merge_and_unload"):  # LoRA: fold the adapters into the weights
        if strategy.sharded:
            raise NotImplementedError("Exporting a LoRA model trained with fsdp is not supported yet")
        trained = trained.merge_and_unload()  # type: ignore[operator]  # a peft model, typed as nn.Module
        return {k: v.detach().cpu() for k, v in trained.state_dict().items()}
    state = trainer.final_state_dict()
    return {k.replace("_orig_mod.", ""): v for k, v in state.items()}
