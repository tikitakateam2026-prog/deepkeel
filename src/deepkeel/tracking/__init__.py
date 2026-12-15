"""Experiment loggers. Each is a Lightning ``Logger``; only rank 0 logs."""

from __future__ import annotations

from pathlib import Path

from deepkeel.config.schema import TrackingConfig
from deepkeel.core.interfaces import ExperimentLogger
from deepkeel.core.registry import LOGGERS
from deepkeel.core.validation import checked
from deepkeel.tracking import comet, local  # noqa: F401  (registers loggers; comet imports its SDK lazily)
from deepkeel.tracking.local import LocalLogger
from deepkeel.utils.distributed import is_main_process


class NoOpLogger(ExperimentLogger):
    """Accepts every call and does nothing. Used on non-zero ranks and when tracking is off."""

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...


@checked
def build_logger(cfg: TrackingConfig, run_dir: str | Path, experiment_key: str | None = None) -> ExperimentLogger:
    """The run's logger on rank 0; a NoOpLogger on every other rank or when tracking is off."""
    if not is_main_process() or cfg.backend == "none":
        return NoOpLogger()
    params = cfg.model_dump(exclude={"backend"})
    return LOGGERS.build(cfg.backend, run_dir=run_dir, experiment_key=experiment_key, **params)


__all__ = ["NoOpLogger", "LocalLogger", "build_logger"]
