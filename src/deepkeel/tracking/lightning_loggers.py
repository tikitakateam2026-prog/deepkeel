"""Lightning's own loggers as tracking backends (``tracking.backend: csv`` or ``tensorboard``).

They log metrics and hyperparameters as Lightning does and write into ``<run>/tracking``. The
records only deepkeel knows about go where the backend has a place for them: the config and the
data source become hyperparameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lightning.pytorch.loggers import CSVLogger as _CSVLogger
from lightning.pytorch.loggers import TensorBoardLogger as _TensorBoardLogger

from deepkeel.core.interfaces import DataSourceInfo, RunRecords
from deepkeel.core.registry import LOGGERS
from deepkeel.utils.misc import flatten_dict


class _AsHyperparams(RunRecords):
    """Maps deepkeel's run records onto a Lightning logger's hyperparameters."""

    def log_config(self, config: dict[str, Any]) -> None:
        self.log_hyperparams(flatten_dict(config))

    def log_data_source(self, info: DataSourceInfo) -> None:
        self.log_hyperparams(flatten_dict({"data_source": info.model_dump(mode="json")}))

    def finish(self) -> None:
        self.finalize("success")


@LOGGERS.register("csv")
class CSVLogger(_AsHyperparams, _CSVLogger):
    """``metrics.csv`` and ``hparams.yaml`` in the run folder."""

    def __init__(self, run_dir: str | Path, **_: Any):
        super().__init__(save_dir=str(run_dir), name="tracking", version="")


@LOGGERS.register("tensorboard")
class TensorBoardLogger(_AsHyperparams, _TensorBoardLogger):
    """TensorBoard event files in the run folder (needs ``tensorboard`` installed)."""

    def __init__(self, run_dir: str | Path, **_: Any):
        super().__init__(save_dir=str(run_dir), name="tracking", version="")
