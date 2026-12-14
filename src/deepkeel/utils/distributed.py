"""Which process of a run this is. Lightning sets the ranks; these read them."""

from __future__ import annotations


def get_rank() -> int:
    """Position of this process among all processes of the run (0 when there is only one)."""
    from lightning.pytorch.utilities import rank_zero_only

    return int(getattr(rank_zero_only, "rank", 0) or 0)


def is_main_process() -> bool:
    """True on exactly one process of the whole run: the one that writes files and logs."""
    return get_rank() == 0


def launched_externally() -> bool:
    """True when SLURM or torchrun already started one process per GPU, so nothing else should."""
    from lightning.fabric.plugins.environments import SLURMEnvironment, TorchElasticEnvironment

    return TorchElasticEnvironment.detect() or SLURMEnvironment.detect()
