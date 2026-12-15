"""Runs one experiment from a config: what ``deepkeel train`` does on every process.

1. start tracking (rank 0), continuing the same experiment when resuming;
2. build the model, preprocessor, task, callbacks, and the data module;
3. train with PyTorch Lightning, which starts the processes, prepares the data (one download per
   machine), and checks the data contract before the first step;
4. export the trained model as a Pipeline, log it, and optionally register it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightning as L
import torch
from torch import nn

from deepkeel.config.loader import save_config
from deepkeel.config.schema import ExperimentConfig
from deepkeel.core.registry import POSTPROCESSORS, TASKS
from deepkeel.data.builder import build_augment, build_preprocessor
from deepkeel.data.datamodule import DataModule
from deepkeel.models.builder import build_model
from deepkeel.models.finetune import unwrap
from deepkeel.pipeline import Pipeline
from deepkeel.tracking import build_logger
from deepkeel.training.callbacks import build_callbacks
from deepkeel.training.trainer import Trainer, latest_checkpoint
from deepkeel.utils.distributed import is_main_process
from deepkeel.utils.logging import add_file_handler, get_logger
from deepkeel.utils.repro import environment_info

log = get_logger(__name__)

_KEY_FILE = "experiment_key"  # in the run folder, so a resumed run continues the same experiment


def preprocessor_defaults(model: Any) -> dict[str, Any]:
    """Settings the pretrained weights expect (size, mean, std, tokenizer ...), if the backbone knows them."""
    backbone = getattr(unwrap(model), "backbone", unwrap(model))
    hook = getattr(backbone, "preprocessor_defaults", None)
    return dict(hook()) if callable(hook) else {}


def run_training(cfg: ExperimentConfig) -> dict[str, Any]:
    t = cfg.trainer
    L.seed_everything(t.seed, workers=True, verbose=False)
    run_dir = Path(cfg.output.dir)
    if is_main_process():
        run_dir.mkdir(parents=True, exist_ok=True)
        add_file_handler(str(run_dir / "train.log"))
        save_config(cfg, run_dir / "config.yaml")

    # Tracking: continue the same experiment when resuming.
    resuming = not t.fast_dev_run and t.resume_from and (t.resume_from != "auto" or latest_checkpoint(run_dir))
    key_file = run_dir / _KEY_FILE
    logger = build_logger(cfg.tracking, run_dir,
                          experiment_key=key_file.read_text().strip() if resuming and key_file.exists() else None)
    if is_main_process() and logger.experiment_key:
        key_file.write_text(str(logger.experiment_key))
    logger.log_config(cfg.model_dump(mode="json"))
    logger.log_environment(environment_info())

    # Model first: its pretrained weights decide the preprocessing.
    model = build_model(cfg.model)
    pre_spec = dict(cfg.data.preprocessor)
    defaults = preprocessor_defaults(model) if pre_spec.get("from_pretrained") else {}
    preprocessor = build_preprocessor(pre_spec, **defaults)
    augment = build_augment(cfg.data.augment, **({"size": preprocessor.size} if hasattr(preprocessor, "size") else {}))

    datamodule = DataModule.from_config(cfg.data, preprocessor, augment, num_classes=cfg.task.get("num_classes"),
                                        batch_size=t.batch_size, eval_batch_size=t.eval_batch_size, seed=t.seed)
    source = datamodule.source_info
    if source:
        logger.log_data_source(source)

    task = TASKS.build(cfg.task)
    trainer = Trainer.from_config(
        t, task, optim=cfg.optim, finetune=cfg.finetune, callbacks=build_callbacks(cfg.callbacks), logger=logger,
        output_dir=run_dir, keep_last=cfg.output.keep_last,
    )
    lightning = trainer.lightning
    trained = trainer.fit(model, datamodule=datamodule)
    metrics = trainer.validate()
    if metrics:
        logger.log_metrics({f"final/{k}": v for k, v in metrics.items()}, step=lightning.global_step)

    pipeline_dir = None
    if cfg.output.save_pipeline and not t.fast_dev_run and not lightning.interrupted:
        state = _export_state(trained, sharded=trainer.sharded)  # with fsdp every process takes part
        if lightning.is_global_zero:
            export_model = build_model(cfg.model, for_inference=True)
            export_model.load_state_dict(state)
            post_spec = cfg.postprocessor or task.default_postprocessor() or {"name": "raw"}
            pipeline = Pipeline(preprocessor, export_model, POSTPROCESSORS.build(post_spec), device="cpu", metadata={
                "model": cfg.model,
                "task": cfg.task,
                "metrics": metrics,
                "data": source.model_dump(mode="json") if source else None,
                "training": {"precision": str(lightning.precision), "strategy": type(lightning.strategy).__name__,
                             "epochs": lightning.current_epoch, "steps": lightning.global_step,
                             "tracking_key": logger.experiment_key},
            })
            pipeline_dir = pipeline.save(run_dir / "pipeline")
            name = cfg.output.register_model or cfg.tracking.experiment_name or run_dir.name
            logger.log_pipeline(pipeline_dir, name, register_as=cfg.output.register_model)
    logger.finish()
    return {"metrics": metrics, "pipeline": pipeline_dir, "run_dir": run_dir}


def _export_state(trained: nn.Module, sharded: bool) -> dict[str, torch.Tensor]:
    """Full weights of the trained network on CPU, as the pipeline stores them."""
    if hasattr(trained, "merge_and_unload"):  # LoRA: fold the adapters into the weights
        if sharded:
            raise NotImplementedError("Exporting a LoRA model trained with fsdp is not supported yet")
        trained = trained.merge_and_unload()  # type: ignore[operator]  # a peft model, typed as nn.Module
    if sharded:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        state = get_model_state_dict(trained, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    else:
        state = {k: v.detach().cpu() for k, v in trained.state_dict().items()}
    return state
