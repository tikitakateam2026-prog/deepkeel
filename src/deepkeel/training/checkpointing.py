"""Checkpoint naming, retention, and automatic resume.

* checkpoints are written atomically by the strategy (a crash never corrupts the only copy);
* only the last ``keep_last`` step checkpoints are kept, plus ``best``;
* ``resume_from: auto`` continues from the latest checkpoint of the run, so running the same
  command again after a crash simply continues.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from deepkeel.core.validation import checked_init
from deepkeel.training.strategies.base import Strategy

_STEP = re.compile(r"^step-(\d+)")


class CheckpointManager:
    @checked_init
    def __init__(self, run_dir: str | Path, strategy: Strategy, keep_last: int = 3):
        self.dir = Path(run_dir) / "checkpoints"
        self.strategy = strategy
        self.keep_last = keep_last

    def step_path(self, step: int) -> Path:
        return self.dir / f"step-{step:08d}{self.strategy.checkpoint_suffix}"

    @property
    def best_path(self) -> Path:
        return self.dir / f"best{self.strategy.checkpoint_suffix}"

    def step_checkpoints(self) -> list[Path]:
        if not self.dir.exists():
            return []
        found = [p for p in self.dir.iterdir() if _STEP.match(p.name) and not p.name.endswith(".tmp")]
        return sorted(found, key=lambda p: int(_STEP.match(p.name).group(1)))  # type: ignore[union-attr]

    def latest(self) -> Path | None:
        found = self.step_checkpoints()
        return found[-1] if found else None

    def prune(self) -> None:
        if not self.strategy.is_main_process:
            return
        for old in self.step_checkpoints()[: -self.keep_last]:
            shutil.rmtree(old) if old.is_dir() else old.unlink(missing_ok=True)

    def resolve_resume(self, resume_from: str | None) -> Path | None:
        if not resume_from:
            return None
        if resume_from == "auto":
            return self.latest()
        path = Path(resume_from)
        if not path.exists():
            raise FileNotFoundError(f"resume_from checkpoint not found: {path}")
        return path
