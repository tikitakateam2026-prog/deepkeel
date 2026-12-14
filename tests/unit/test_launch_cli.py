from typer.testing import CliRunner

from deepkeel.cli.main import app
from deepkeel.launch import LaunchConfig, render_sbatch, torchrun_args


def test_sbatch_contains_resources_and_overrides():
    launch = LaunchConfig(backend="slurm", nodes=4, gpus_per_node=8, partition="gpu", env={"NCCL_DEBUG": "WARN"})
    script = render_sbatch(launch, "configs/x.yaml", ["optim.lr=1e-4"])
    assert "#SBATCH --nodes=4" in script and "#SBATCH --gpus-per-node=8" in script
    assert "#SBATCH --partition=gpu" in script and "export NCCL_DEBUG=WARN" in script
    assert "train configs/x.yaml optim.lr=1e-4" in script
    # One task per GPU: Lightning reads the ranks from SLURM and requeues the job on SIGUSR1.
    assert "#SBATCH --ntasks-per-node=8" in script and "--signal=SIGUSR1" in script
    assert "srun python -m deepkeel.cli.main train" in script


def test_torchrun_args_multinode():
    args = torchrun_args(8, nnodes=2, node_rank=1, master_addr="10.0.0.1")
    assert "--node_rank=1" in args and "--master_addr=10.0.0.1" in args


def test_cli_rejects_invalid_config(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("data: {dataset: {name: synthetic_classification}}\nmodel: {name: x}\ntask: {name: classification}\n"
                   "trainer: {max_epoch: 3}\n")
    result = CliRunner().invoke(app, ["train", str(cfg)])
    assert result.exit_code == 2
    assert "max_epoch" in result.output


def test_cli_version():
    assert CliRunner().invoke(app, ["version"]).exit_code == 0
