# Changelog

All notable changes are documented here. The project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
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
