# Changelog

All notable changes are documented here. The project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- **Breaking:** training runs on PyTorch Lightning. `lightning>=2.6` and `torchmetrics` are required.
  deepkeel's own training loop, strategies, `Precision`, `CheckpointManager`, and callback base class
  are gone; Lightning does that work.
  - `Trainer` keeps its arguments and `fit` / `validate`, and builds a `lightning.Trainer`
    (`trainer.lightning`). Any other Lightning argument passes through `lightning={...}` or
    `trainer.lightning` in the config. `Trainer.epoch` is now the number of epochs completed.
  - New `TaskModule` (a `LightningModule` driven by a `Task`) and `DataModule` (a
    `LightningDataModule`); both work with a plain `lightning.Trainer`.
  - Callbacks are `lightning.pytorch.Callback`s. `model_checkpoint`, `early_stopping`, and `ema` are
    Lightning's `ModelCheckpoint`, `EarlyStopping`, and `EMAWeightAveraging` with deepkeel's defaults;
    `lr_monitor`, `device_stats`, `swa`, `timer`, `rich_progress_bar`, and `accumulation_schedule`
    name more of Lightning's, and any other is named by its class path. Custom callbacks written
    against the old hooks (`on_validation_end(trainer, model, metrics)`, ...) must move to Lightning's.
    `ModelCheckpoint(save_best=...)` and `EMA(validate_with_ema=...)` no longer exist.
  - Precision uses Lightning's names: `32-true`, `16-mixed`, `bf16-mixed`, `bf16-true`. `32` and
    `fp16-mixed` are still read.
  - Strategies are Lightning's: `ddp` and its variants, `deepspeed`, and FSDP2 through
    `ModelParallelStrategy` as `fsdp` and `hsdp`. The `STRATEGIES` registry and `DistributedContext`
    are removed.
  - Checkpoints are Lightning `.ckpt` files in `<run>/checkpoints`: `stepNNNNNNNN.ckpt` for the last
    `output.keep_last` epochs, `last.ckpt` (what a rerun resumes from), and `best.ckpt` when a
    `model_checkpoint` callback monitors a metric. Checkpoints written by earlier versions cannot be
    resumed.
  - A `Metric` is a `torchmetrics.Metric`: call `super().__init__()` and register running totals with
    `add_state(..., dist_reduce_fx="sum")`. `TorchMetric` wraps any torchmetrics metric.
  - An `ExperimentLogger` is a Lightning `Logger`; `log_metrics(metrics, step)` has no `epoch`
    argument (Lightning puts `epoch` in the metrics). New tracking backends `csv` and `tensorboard`
    are Lightning's loggers. `build_logger` no longer takes a strategy.
  - A `DataSource` implements `prepare()` (download; Lightning runs it on one process per machine)
    and `root()` (the local folder) instead of `prepare(strategy) -> Path`. `build_datasets` no
    longer takes a strategy.
  - `deepkeel train` lets Lightning start the per-GPU processes. A SLURM launch runs one task per GPU
    under `srun`, so Lightning requeues a preempted job; an SSH launch still uses `torchrun`.
- Validation during multi-GPU training splits the data as Lightning does, padding it to divide evenly,
  so its metrics can differ from a single-GPU evaluation by the few repeated samples. `deepkeel eval`
  runs on one process and is exact.
- Resuming continues from the last finished epoch, not from the middle of one.
- Logged training metrics are `train/loss`, `train/lr`, and `train/grad_norm`;
  `train/samples_per_sec` and `system/max_memory_gb` are replaced by Lightning's progress bar and
  the `device_stats` callback.
- **Breaking:** components no longer use `__call__`; each has an explicitly named method.
  Preprocessors implement `preprocess(raw)`, postprocessors `postprocess(outputs, batch)`,
  augmentations `augment(sample)`, and a pipeline runs with `pipeline.predict(inputs)`.
- **Breaking:** the component interfaces are abstract base classes instead of protocols. Custom
  preprocessors, postprocessors, metrics, tasks, data sources, and loggers inherit `Preprocessor`,
  `Postprocessor`, `Metric`, `Task`, `DataSource`, or `ExperimentLogger` (all exported by `deepkeel`).
  A missing required method now fails when the component is built instead of when it is first called.
  Optional methods have defaults: `Preprocessor.collate` uses `default_collate`, every logger hook
  except `log_metrics` does nothing, and `Task` runs the steps and metrics given `compute_loss` and
  `metrics`.
- **Breaking:** parameters that were typed `Any` are typed with what they must be. Data sources receive a
  `DistributedContext` (which every strategy inherits) and `describe()` returns a `DataSourceInfo`
  pydantic model instead of a dict; loggers' `log_data_source` receives that model. Augmentations
  inherit `Augmentation`. `build_datasets`, `build_augment`, `build_source`, and `build_logger` check
  their argument and return types at runtime.
- **Breaking:** constructor arguments are checked with pydantic. Registering a class validates its
  `__init__` against its type hints (lax, so YAML values still work), and `Trainer`, `Pipeline`,
  `Precision`, and `CheckpointManager` do the same; a wrong value raises `ValidationError` when the
  object is built. `register(..., validate=False)` opts out for classes you do not own.
- **Breaking:** `DistributedContext` and the strategies are pydantic models. `rank`, `local_rank`, and
  `world_size` are validated fields, custom strategies declare their settings as fields instead of in
  `__init__`, and unknown strategy arguments are rejected instead of ignored.

### Fixed
- `load_config` changed the dict it was given, so an override leaked into the caller's config.
- A `comet_artifact` data source given both `type` and `name` lost its `name` argument and failed to build.

## [0.1.0] - 2026-12-03

First release: the core of the infrastructure, with the vision plugin.

### Added
- **Core:** component interfaces, name-based registries, plugin discovery through entry points.
- **Config:** typed, validated experiment schema; YAML with dotted overrides; `extends` with `_replace`.
- **Data:** local, URI (fsspec) and Comet artifact data sources with a version-aware cache and one
  download per machine; the dataset contract and its validation; synthetic and CSV datasets;
  identity and standardize preprocessors.
- **Models:** backbone + neck + head composition, model builder, weight loading with mismatch reports,
  `init_from`, `describe-model`.
- **Fine-tuning:** freezing, partial freezing, progressive unfreezing, LoRA (peft), per-module learning
  rates, no weight decay on biases and norms.
- **Tasks:** classification, multi-label, regression; losses; distributed-aware metrics; postprocessors.
- **Training:** trainer with gradient accumulation, clipping, warmup schedules, NaN detection,
  `fast_dev_run`, `overfit_batches`, activation checkpointing, `torch.compile`, preemption handling.
- **Precision:** `32`, `bf16-mixed`, `fp16-mixed` (loss scaling), `bf16-true`.
- **Strategies:** single, DDP, FSDP2, HSDP; exact distributed evaluation.
- **Checkpoints:** atomic writes, retention, best-weight restore, exact resume including mid-epoch.
- **Callbacks:** model checkpoint, early stopping, EMA, progressive unfreeze.
- **Pipeline:** preprocessing + safetensors weights + postprocessing, loadable from local, S3 and Comet.
- **Tracking:** local and Comet loggers; the same Comet experiment continues on resume.
- **Evaluation, batch inference, ONNX export** with verification.
- **Launch:** local, SSH (several servers) and SLURM.
- **CLI:** `train`, `eval`, `predict`, `export`, `describe-model`, `estimate-memory`, `doctor`, `version`.
- **Vision plugin:** image preprocessing from pretrained settings, augmentations, timm backbones,
  image folder and image CSV datasets.
- Examples, project template, overview presentation, CI for Linux and Windows, Docker images.
