"""The data of a run as a ``LightningDataModule``.

Lightning calls its hooks at the right moments on the right processes, so nothing here knows about
ranks: ``prepare_data`` (one process per machine) downloads, ``setup`` (every process) builds the
datasets and checks them against the data contract, and the loaders get deepkeel's defaults
(training drops the last incomplete batch, workers stay alive between epochs). With several GPUs Lightning gives every process its own share of the data.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import lightning as L
from torch.utils.data import DataLoader, DistributedSampler, IterableDataset, default_collate

from deepkeel.config.schema import DataConfig
from deepkeel.core.interfaces import Augmentation, DataSource, DataSourceInfo, Preprocessor
from deepkeel.core.types import Batch, Sample
from deepkeel.core.validation import checked_init
from deepkeel.data.builder import build_datasets
from deepkeel.data.sources import build_source
from deepkeel.data.validation import validate_dataset

# A run without validation data returns no validation loaders, which is intended.
warnings.filterwarnings("ignore", message="Total length of `list` across ranks is zero")


class DataModule(L.LightningDataModule):
    """Datasets (or ready DataLoaders) for training and validation.

        DataModule(train_dataset, val_dataset, batch_size=64)
        DataModule.from_config(cfg.data, preprocessor, augment, batch_size=64)
    """

    @checked_init
    def __init__(self, train: Any = None, val: Any = None, *, batch_size: int = 32,
                 eval_batch_size: int | None = None, num_workers: int = 4, pin_memory: bool = True,
                 collate_fn: Callable[[list[Sample]], Batch] | None = None, seed: int = 42):
        super().__init__()
        self.train_dataset, self.val_dataset = train, val
        self.batch_size, self.eval_batch_size = batch_size, eval_batch_size or batch_size
        self.num_workers, self.pin_memory, self.collate_fn, self.seed = num_workers, pin_memory, collate_fn, seed
        self._cfg: DataConfig | None = None
        self._source: DataSource | None = None
        self._preprocessor: Preprocessor | None = None
        self._augment: Augmentation | None = None
        self._num_classes: int | None = None
        self._prepared = False

    @classmethod
    def from_config(cls, cfg: DataConfig, preprocessor: Preprocessor, augment: Augmentation | None = None, *,
                    num_classes: int | None = None, **kwargs: Any) -> DataModule:
        """Build from the ``data`` config section. The datasets are created in ``setup``, after the
        data source has fetched the data. ``num_classes`` lets the data contract check the labels."""
        module = cls(num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, collate_fn=preprocessor.collate, **kwargs)
        module._cfg, module._source = cfg, build_source(cfg.source)
        module._preprocessor, module._augment, module._num_classes = preprocessor, augment, num_classes
        return module

    @property
    def source_info(self) -> DataSourceInfo | None:
        """Which data this is, for the run's records. ``None`` without a data source."""
        return self._source.describe() if self._source is not None else None

    # --------------------------------------------------------------------------- lightning hooks
    def prepare_data(self) -> None:
        if self._source is not None and not self._prepared:  # Lightning asks again before each validation
            self._source.prepare()
            self._prepared = True

    def setup(self, stage: str) -> None:
        if self._cfg is None or self.train_dataset is not None:
            return
        datasets, _ = build_datasets(self._cfg, self._preprocessor, self._augment, splits=("train", "val"),
                                     source=self._source, prepare=False)
        for split, dataset in datasets.items():
            validate_dataset(dataset, self._cfg.validate_samples, num_classes=self._num_classes, name=f"{split} dataset")
        self.train_dataset, self.val_dataset = datasets["train"], datasets.get("val")

    def train_dataloader(self) -> Any:
        return self._loader(self.train_dataset, train=True)

    def val_dataloader(self) -> Any:
        if self._overfitting:  # validate on the batches being overfitted: their loss should approach zero
            return self._loader(self.train_dataset, train=False, batch_size=self.batch_size)
        return self._loader(self.val_dataset, train=False) if self.val_dataset is not None else []

    # ---------------------------------------------------------------------------------- helpers
    @property
    def _overfitting(self) -> bool:
        return self.trainer is not None and bool(self.trainer.overfit_batches)

    def _loader(self, data: Any, train: bool, batch_size: int | None = None) -> Any:
        if isinstance(data, DataLoader):
            return data
        trainer = self.trainer
        streaming = isinstance(data, IterableDataset)  # has no length: it cannot be shuffled or sampled
        shuffle = train and not streaming and not self._overfitting
        sampler = None
        # A DistributedSampler shuffles with (seed + epoch) only, so a resumed run repeats the order.
        # One process gets a single replica of it; with several, Lightning puts in its own.
        if shuffle and (trainer is None or trainer.world_size == 1):
            sampler = DistributedSampler(data, num_replicas=1, rank=0, shuffle=True, seed=self.seed)
        collate = self.collate_fn or getattr(data, "collate_fn", None)
        if collate is None and hasattr(data, "pre") and hasattr(data.pre, "collate"):
            collate = data.pre.collate
        on_cuda = trainer is not None and trainer.strategy.root_device.type == "cuda"
        return DataLoader(
            data,
            batch_size=batch_size or (self.batch_size if train else self.eval_batch_size),
            sampler=sampler,
            shuffle=shuffle and sampler is None,
            collate_fn=collate or default_collate,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory and on_cuda,
            persistent_workers=self.num_workers > 0,
            drop_last=train and not streaming,
        )
