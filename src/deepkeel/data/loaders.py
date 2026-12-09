"""DataLoaders with good defaults. Projects never build DataLoaders themselves."""

from __future__ import annotations

from collections.abc import Callable

from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler, default_collate

from deepkeel.core.types import Batch, Sample


def build_dataloader(dataset: Dataset, batch_size: int, *, sampler: Sampler[int] | None = None,
                     collate_fn: Callable[[list[Sample]], Batch] | None = None,
                     num_workers: int = 4, pin_memory: bool = True, train: bool = True) -> DataLoader:
    iterable = isinstance(dataset, IterableDataset)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=None if iterable else sampler,
        shuffle=False if (sampler is not None or iterable) else train,
        collate_fn=collate_fn or default_collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        drop_last=train and not iterable,
    )
