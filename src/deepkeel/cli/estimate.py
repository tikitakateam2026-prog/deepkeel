"""Training memory estimate from the parameter count, precision, optimizer, and strategy.

Model states (weights, gradients, optimizer state) are computed exactly from the model. Activations
depend on batch and input size and are not estimated here; measure them with a short run
(``system/max_memory_gb`` is logged during training).
"""

from __future__ import annotations

from deepkeel.config.schema import ExperimentConfig

# bytes per parameter: weights, gradients, optimizer state
_WEIGHTS = {"32-true": 4, "bf16-mixed": 4, "16-mixed": 4, "bf16-true": 2, "64-true": 8}  # mixed keeps fp32 weights
_OPTIM = {"adamw": 8, "adam": 8, "sgd": 4}


def estimate(cfg: ExperimentConfig, total_params: int, trainable_params: int) -> list[tuple[str, float]]:
    world = cfg.trainer.devices * cfg.trainer.nodes
    shard = world if cfg.trainer.strategy in ("fsdp", "hsdp") else 1
    if cfg.trainer.strategy == "hsdp":
        shard = cfg.trainer.devices
    w = _WEIGHTS[cfg.trainer.precision] * total_params
    g = _WEIGHTS[cfg.trainer.precision] * trainable_params
    o = _OPTIM[cfg.optim.name] * trainable_params
    if cfg.optim.name == "sgd" and cfg.optim.momentum == 0:
        o = 0
    gb = 1024**3
    rows = [
        ("weights", w / shard / gb),
        ("gradients", g / shard / gb),
        ("optimizer state", o / shard / gb),
    ]
    rows.append(("model states per GPU", sum(r[1] for r in rows)))
    rows.append(("+ CUDA context and buffers (approx.)", 1.5))
    return rows
