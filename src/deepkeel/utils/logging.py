"""Rank-aware logging: one clean log stream instead of one copy per GPU."""

from __future__ import annotations

import logging
import os
import sys

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def _rank() -> int:
    from deepkeel.utils.distributed import get_rank

    return get_rank()


class _RankFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        rank = _rank()
        record.rank = rank
        # Non-zero ranks only report warnings and errors.
        return rank == 0 or record.levelno >= logging.WARNING


def get_logger(name: str = "deepkeel") -> logging.Logger:
    logger = logging.getLogger(name)
    root = logging.getLogger("deepkeel")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
        handler.addFilter(_RankFilter())
        root.addHandler(handler)
        root.setLevel(os.environ.get("DEEPKEEL_LOG_LEVEL", "INFO"))
        root.propagate = False
    return logger


def add_file_handler(path: str) -> None:
    """Also write logs to a file (rank 0 only)."""
    if _rank() != 0:
        return
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT))
    logging.getLogger("deepkeel").addHandler(handler)
