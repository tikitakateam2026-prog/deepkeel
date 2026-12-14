"""Typed schema of an experiment config.

Every section has defaults, allowed values are checked, and unknown keys at the top level and in
the strict sections are errors, so a typo fails in the first second instead of after an hour.
Sections that describe components (``model``, ``data.dataset``, ``task``, ...) are free-form dicts
because their keys are the arguments of whichever registered component is named.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# The names PyTorch Lightning uses. The older deepkeel spellings are still read.
Precision = Literal["32-true", "16-mixed", "bf16-mixed", "bf16-true", "64-true"]
PRECISION_ALIASES = {"32": "32-true", "fp16-mixed": "16-mixed", "16": "16-mixed", "bf16": "bf16-mixed", "64": "64-true"}
# ``single`` is one process; ``fsdp`` and ``hsdp`` are FSDP2 through Lightning's ModelParallelStrategy;
# the rest are Lightning's own strategy names.
StrategyName = Literal["auto", "single", "ddp", "ddp_spawn", "ddp_notebook", "ddp_find_unused_parameters_true",
                       "fsdp", "hsdp", "deepspeed"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    source: dict[str, Any] | None = Field(None, description="Where data comes from, e.g. {type: comet_artifact, ...}")
    dataset: dict[str, Any] = Field(..., description="The registered dataset and its arguments")
    preprocessor: dict[str, Any] = Field(default_factory=lambda: {"name": "identity"})
    augment: dict[str, Any] | None = Field(None, description="Training-only augmentation")
    splits: dict[str, str] = Field(default_factory=lambda: {"train": "train", "val": "val", "test": "test"})
    num_workers: int = 4
    pin_memory: bool = True
    validate_samples: int = Field(4, description="Samples checked against the data contract before training")


class FinetuneConfig(_Strict):
    freeze: list[str] = Field(default_factory=list, description="Module names to freeze, e.g. [backbone]")
    unfreeze_at_epoch: dict[str, int] = Field(default_factory=dict, description="Progressive unfreezing")
    lr_multipliers: dict[str, float] = Field(default_factory=dict, description="e.g. {backbone: 0.1}")
    unfreeze_lr_multiplier: float = 0.1
    method: Literal["full", "lora"] = "full"
    lora: dict[str, Any] = Field(default_factory=dict)
    no_decay_on_norm_and_bias: bool = True


class OptimConfig(_Strict):
    name: Literal["adamw", "adam", "sgd"] = "adamw"
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    momentum: float = 0.9
    schedule: Literal["cosine", "linear", "constant"] = "cosine"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.0


class TrainerConfig(_Strict):
    """How to train. The training itself is done by ``lightning.Trainer``; ``lightning`` passes
    any of its other arguments through unchanged."""

    strategy: StrategyName = "auto"
    devices: int = Field(1, ge=1, description="GPUs per node")
    nodes: int = Field(1, ge=1)
    accelerator: Literal["auto", "cuda", "gpu", "cpu", "mps"] = "auto"
    precision: Precision = "bf16-mixed"
    batch_size: int = Field(32, ge=1, description="Per GPU")
    eval_batch_size: int | None = None
    max_epochs: int = Field(10, ge=1)
    max_steps: int | None = None
    grad_accumulation: int = Field(1, ge=1)
    grad_clip: float | None = 1.0
    val_every_n_epochs: int = Field(1, ge=1)
    log_every_n_steps: int = Field(50, ge=1)
    resume_from: str | None = "auto"
    seed: int = 42
    deterministic: bool = False
    compile: bool = False
    activation_checkpointing: bool = False
    sync_batchnorm: bool = False
    fast_dev_run: bool = False
    overfit_batches: int = Field(0, ge=0)
    lightning: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra lightning.Trainer arguments, e.g. {profiler: simple, val_check_interval: 0.5}",
    )

    @field_validator("precision", mode="before")
    @classmethod
    def _precision_name(cls, v: Any) -> Any:
        return PRECISION_ALIASES.get(str(v), v)


class TrackingConfig(_Strict):
    backend: Literal["local", "comet", "csv", "tensorboard", "none"] = "local"
    workspace: str | None = None
    project: str | None = None
    experiment_name: str | None = None
    tags: list[str] = Field(default_factory=list)
    offline: bool = False


class OutputConfig(_Strict):
    dir: str = "runs/default"
    keep_last: int = Field(3, ge=1, description="Epoch checkpoints kept for resuming")
    save_pipeline: bool = True
    register_model: str | None = None


class ExperimentConfig(_Strict):
    imports: list[str] = Field(default_factory=list, description="Project modules that register components")
    data: DataConfig
    model: dict[str, Any]
    task: dict[str, Any]
    postprocessor: dict[str, Any] | None = None
    optim: OptimConfig = Field(default_factory=OptimConfig)
    finetune: FinetuneConfig = Field(default_factory=FinetuneConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    callbacks: list[dict[str, Any]] = Field(default_factory=list)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @field_validator("model")
    @classmethod
    def _model_shape(cls, v: dict[str, Any]) -> dict[str, Any]:
        if "name" not in v and not ("backbone" in v and "head" in v):
            raise ValueError("model needs either 'name' (a registered model) or both 'backbone' and 'head'")
        return v

    @field_validator("task")
    @classmethod
    def _task_name(cls, v: dict[str, Any]) -> dict[str, Any]:
        if "name" not in v:
            raise ValueError("task needs a 'name', e.g. {name: classification, num_classes: 5}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> ExperimentConfig:
        if self.finetune.method == "lora" and not self.finetune.lora:
            raise ValueError("finetune.method is 'lora' but finetune.lora is empty (set r, target_modules, ...)")
        overlap = set(self.finetune.unfreeze_at_epoch) - set(self.finetune.freeze)
        for name in overlap:
            if not any(name.startswith(f + ".") for f in self.finetune.freeze):
                raise ValueError(f"finetune.unfreeze_at_epoch lists '{name}', which is not frozen")
        return self
