"""Batch (offline) inference: score many inputs and write results to a JSON-lines file.

Under ``torchrun`` every process takes a different slice of the inputs and writes its own part.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from deepkeel.pipeline import Pipeline
from deepkeel.utils.distributed import get_rank, get_world_size
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)


def list_inputs(inputs: str | Path, pattern: str = "*") -> list[str]:
    path = Path(inputs)
    if path.is_dir():
        return sorted(str(p) for p in path.rglob(pattern) if p.is_file())
    if path.suffix in (".txt", ".lst"):
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return [str(path)]


def predict(pipeline: Pipeline | str, inputs: list[Any], output: str | Path, batch_size: int = 32) -> Path:
    pipe = Pipeline.load(pipeline) if isinstance(pipeline, (str, Path)) else pipeline
    rank, world = get_rank(), get_world_size()
    mine = inputs[rank::world]
    out = Path(output)
    if world > 1:
        out = out.with_name(f"{out.stem}.part{rank:03d}{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for start in range(0, len(mine), batch_size):
            chunk = mine[start:start + batch_size]
            for item, pred in zip(chunk, pipe.predict(chunk, batch_size=batch_size), strict=True):
                f.write(json.dumps({"input": str(item), **pred}, default=str) + "\n")
    log.info("Wrote %d predictions to %s", len(mine), out)
    return out
