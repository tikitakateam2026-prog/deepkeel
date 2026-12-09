"""Writes everything to the run folder. For development, CI, and machines without internet."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path
from typing import Any

import yaml

from deepkeel.core.interfaces import DataSourceInfo, ExperimentLogger
from deepkeel.core.registry import LOGGERS
from deepkeel.utils.misc import flatten_dict


@LOGGERS.register("local")
class LocalLogger(ExperimentLogger):
    def __init__(self, run_dir: str | Path, experiment_key: str | None = None, **_: Any):
        self.dir = Path(run_dir) / "tracking"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._key = experiment_key or dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]

    @property
    def experiment_key(self) -> str:
        return self._key

    def _write(self, name: str, data: Any) -> None:
        (self.dir / name).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def log_config(self, config: dict[str, Any]) -> None:
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        self._write("params.json", flatten_dict(config))

    def log_params(self, params: dict[str, Any]) -> None:
        self._write("extra_params.json", params)

    def log_metrics(self, metrics: dict[str, float], step: int, epoch: int | None = None) -> None:
        with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "epoch": epoch, **metrics}) + "\n")

    def log_data_source(self, info: DataSourceInfo) -> None:
        self._write("data.json", info.model_dump(mode="json"))

    def log_environment(self, env: dict[str, Any]) -> None:
        self._write("environment.json", env)

    def log_pipeline(self, path: Path, name: str, register_as: str | None = None) -> None:
        self._write("pipeline.json", {"path": str(path), "name": name, "registered_as": register_as})
