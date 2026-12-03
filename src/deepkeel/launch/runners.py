"""Start one training process per GPU: locally, on several servers over SSH, or as a SLURM job.

Every backend ends up running ``torchrun ... -m deepkeel.cli.main train <config> <overrides>`` on each
node, so the training code sees the same environment (RANK, LOCAL_RANK, WORLD_SIZE) everywhere.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path

from deepkeel.launch.config import LaunchConfig
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)


def torchrun_args(nproc: int, nnodes: int = 1, node_rank: int = 0, master_addr: str = "127.0.0.1",
                  master_port: int = 29500) -> list[str]:
    args = ["-m", "torch.distributed.run", f"--nproc_per_node={nproc}"]
    if nnodes > 1:
        args += [f"--nnodes={nnodes}", f"--node_rank={node_rank}", f"--master_addr={master_addr}",
                 f"--master_port={master_port}"]
    else:
        args += ["--standalone"]
    return args


def train_args(config: str, overrides: list[str]) -> list[str]:
    return ["-m", "deepkeel.cli.main", "train", config, *overrides]


def run_local(nproc: int, config: str, overrides: list[str], env: dict[str, str] | None = None) -> int:
    cmd = [sys.executable, *torchrun_args(nproc), *train_args(config, overrides)]
    log.info("Starting %d processes: %s", nproc, " ".join(cmd))
    return subprocess.call(cmd, env={**os.environ, **(env or {})})


def _stream(prefix: str, proc: subprocess.Popen) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(f"[{prefix}] {line}")


def run_ssh(launch: LaunchConfig, config: str, overrides: list[str]) -> int:
    if not isinstance(launch.nodes, list) or not launch.nodes:
        raise ValueError("ssh launch needs `nodes: [host1, host2, ...]`")
    master = launch.nodes[0]
    workdir = launch.workdir or os.getcwd()
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in launch.env.items())
    procs = []
    for rank, host in enumerate(launch.nodes):
        inner = [launch.python, *torchrun_args(launch.gpus_per_node, launch.num_nodes, rank, master, launch.master_port),
                 *train_args(config, overrides)]
        script = "; ".join([*launch.setup, f"cd {shlex.quote(workdir)}",
                            f"{env} {' '.join(shlex.quote(a) for a in inner)}".strip()])
        cmd = ["ssh", "-o", "BatchMode=yes", host, script]
        log.info("node %d (%s): %s", rank, host, script)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=_stream, args=(host, proc), daemon=True).start()
        procs.append(proc)
    codes = [p.wait() for p in procs]
    return max(codes, default=0)


SBATCH = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node={gpus}
#SBATCH --time={time}
#SBATCH --signal=USR1@120
{optional}
{setup}
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
{env}
srun python -m torch.distributed.run --nnodes={nodes} --nproc_per_node={gpus} \\
    --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:{port} \\
    -m deepkeel.cli.main train {config} {overrides}
"""


def render_sbatch(launch: LaunchConfig, config: str, overrides: list[str]) -> str:
    optional = []
    if launch.partition:
        optional.append(f"#SBATCH --partition={launch.partition}")
    if launch.account:
        optional.append(f"#SBATCH --account={launch.account}")
    if launch.cpus_per_task:
        optional.append(f"#SBATCH --cpus-per-task={launch.cpus_per_task}")
    optional += [line if line.startswith("#SBATCH") else f"#SBATCH {line}" for line in launch.extra_sbatch]
    return SBATCH.format(
        job_name=launch.job_name or Path(config).stem, nodes=launch.num_nodes, gpus=launch.gpus_per_node,
        time=launch.time, optional="\n".join(optional), setup="\n".join(launch.setup),
        env="\n".join(f"export {k}={shlex.quote(v)}" for k, v in launch.env.items()),
        port=launch.master_port, config=shlex.quote(config), overrides=" ".join(shlex.quote(o) for o in overrides),
    )


def run_slurm(launch: LaunchConfig, config: str, overrides: list[str], dry_run: bool = False) -> int:
    script = render_sbatch(launch, config, overrides)
    if dry_run:
        print(script)
        return 0
    result = subprocess.run(["sbatch"], input=script, text=True, capture_output=True)
    print(result.stdout or result.stderr, end="")
    return result.returncode


def launch_training(launch: LaunchConfig, config: str, overrides: list[str], dry_run: bool = False) -> int:
    # The experiment must know the hardware it runs on.
    overrides = [*overrides, f"trainer.nodes={launch.num_nodes}", f"trainer.devices={launch.gpus_per_node}"]
    if launch.backend == "local":
        return run_local(launch.gpus_per_node, config, overrides, launch.env)
    if launch.backend == "ssh":
        return run_ssh(launch, config, overrides)
    return run_slurm(launch, config, overrides, dry_run=dry_run)
