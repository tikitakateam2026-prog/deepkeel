"""Comet experiment tracking.

Only rank 0 creates the experiment. The experiment key is stored in every checkpoint, so a resumed
run continues the same experiment instead of starting a new one. The API key comes from the
``COMET_API_KEY`` environment variable, never from a config file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from deepkeel.core.interfaces import DataSourceInfo, ExperimentLogger
from deepkeel.core.registry import LOGGERS
from deepkeel.integrations.comet import require_comet
from deepkeel.utils.logging import get_logger
from deepkeel.utils.misc import flatten_dict

log = get_logger(__name__)


@LOGGERS.register("comet")
class CometLogger(ExperimentLogger):
    def __init__(self, workspace: str | None = None, project: str | None = None, experiment_name: str | None = None,
                 tags: list[str] | None = None, offline: bool = False, experiment_key: str | None = None, **_: Any):
        comet_ml = require_comet()
        self.exp = comet_ml.start(
            workspace=workspace,
            project_name=project,
            experiment_key=experiment_key,
            mode="get_or_create" if experiment_key else "create",
            online=not offline,
        )
        if experiment_key:
            log.info("Continuing Comet experiment %s", experiment_key)
        if experiment_name:
            self.exp.set_name(experiment_name)
        if tags:
            self.exp.add_tags(list(tags))

    @property
    def experiment_key(self) -> str:
        return self.exp.get_key()

    def log_config(self, config: dict[str, Any]) -> None:
        self.exp.log_parameters(flatten_dict(config))
        self.exp.log_asset_data(yaml.safe_dump(config, sort_keys=False), name="config.yaml", overwrite=True)

    def log_params(self, params: dict[str, Any]) -> None:
        self.exp.log_parameters(flatten_dict(params))

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        epoch = metrics.get("epoch")  # Lightning adds it to every row
        self.exp.log_metrics(metrics, step=step, epoch=int(epoch) if epoch is not None else None)

    def log_data_source(self, info: DataSourceInfo) -> None:
        self.exp.log_parameters(flatten_dict({"data_source": info.model_dump(mode="json")}))

    def log_environment(self, env: dict[str, Any]) -> None:
        self.exp.log_others(flatten_dict({"env": env}))

    def log_pipeline(self, path: Path, name: str, register_as: str | None = None) -> None:
        self.exp.log_model(name, str(path))
        if register_as:
            self.exp.register_model(name, registry_name=register_as)
            log.info("Registered pipeline as '%s' in the Comet Model Registry", register_as)

    def finish(self) -> None:
        self.exp.end()
