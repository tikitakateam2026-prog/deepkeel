from __future__ import annotations

from pathlib import Path

from deepkeel.config.schema import TrackingConfig
from deepkeel.core.interfaces import DistributedContext, ExperimentLogger
from deepkeel.core.registry import LOGGERS
from deepkeel.core.validation import checked
from deepkeel.tracking.base import NoOpLogger


@checked
def build_logger(cfg: TrackingConfig, strategy: DistributedContext, run_dir: str | Path,
                 experiment_key: str | None = None) -> ExperimentLogger:
    """The run's logger on rank 0; a NoOpLogger on every other rank or when tracking is off."""
    if not strategy.is_main_process or cfg.backend == "none":
        return NoOpLogger()
    params = cfg.model_dump(exclude={"backend"})
    return LOGGERS.build(cfg.backend, run_dir=run_dir, experiment_key=experiment_key, **params)
