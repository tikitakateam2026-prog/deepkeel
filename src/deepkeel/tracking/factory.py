from __future__ import annotations

from pathlib import Path

from lightning.pytorch.loggers import Logger

from deepkeel.config.schema import TrackingConfig
from deepkeel.core.registry import LOGGERS
from deepkeel.core.validation import checked
from deepkeel.tracking.base import NoOpLogger
from deepkeel.utils.distributed import is_main_process


@checked
def build_logger(cfg: TrackingConfig, run_dir: str | Path, experiment_key: str | None = None) -> Logger:
    """The run's logger on rank 0; a NoOpLogger on every other rank or when tracking is off.

    Every backend is a Lightning ``Logger`` with deepkeel's ``RunRecords`` hooks.
    """
    if not is_main_process() or cfg.backend == "none":
        return NoOpLogger()
    params = cfg.model_dump(exclude={"backend"})
    return LOGGERS.build(cfg.backend, run_dir=run_dir, experiment_key=experiment_key, **params)
