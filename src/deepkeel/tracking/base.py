"""Experiment loggers. Each is a Lightning ``Logger``; only rank 0 logs, every other rank gets a NoOpLogger."""

from __future__ import annotations

from deepkeel.core.interfaces import ExperimentLogger


class NoOpLogger(ExperimentLogger):
    """Accepts every call and does nothing. Used on non-zero ranks and when tracking is off."""

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...
