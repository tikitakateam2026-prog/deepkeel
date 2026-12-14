"""Hardware descriptions (``configs/launch/*.yaml``), kept separate from experiments so any
experiment can run on any hardware."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class LaunchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["local", "ssh", "slurm"] = "local"
    nodes: list[str] | int = 1                   # ssh: host list (first is the master); slurm: node count
    gpus_per_node: int = Field(1, ge=1)
    master_port: int = 29500                     # ssh
    env: dict[str, str] = Field(default_factory=dict)
    workdir: str | None = None                   # ssh: project folder on every node (default: current)
    python: str = "python"                       # ssh, slurm: interpreter on the nodes
    partition: str | None = None                 # slurm
    account: str | None = None
    time: str = "24:00:00"
    cpus_per_task: int | None = None
    job_name: str | None = None
    extra_sbatch: list[str] = Field(default_factory=list)
    setup: list[str] = Field(default_factory=list)   # shell lines run before training (module load, activate)

    @property
    def num_nodes(self) -> int:
        return len(self.nodes) if isinstance(self.nodes, list) else int(self.nodes)


def load_launch(path: str | Path) -> LaunchConfig:
    return LaunchConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
