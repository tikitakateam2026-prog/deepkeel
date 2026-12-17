"""The ``deepkeel`` command.

    deepkeel train configs/finetune.yaml trainer.devices=4 optim.lr=1e-4
    deepkeel train configs/finetune.yaml --launch configs/launch/two-servers.yaml
    deepkeel eval configs/finetune.yaml --pipeline runs/x/pipeline --split test
    deepkeel predict --pipeline comet://registry/team/model:1.0.0 --inputs images/ --output preds.jsonl
    deepkeel export --pipeline runs/x/pipeline --input-shape 3,224,224
    deepkeel describe-model configs/finetune.yaml
    deepkeel estimate-memory configs/finetune.yaml trainer.strategy=fsdp trainer.devices=8
    deepkeel doctor
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import typer

app = typer.Typer(help="deepkeel: train, evaluate, and deploy deep learning models.", no_args_is_help=True,
                  pretty_exceptions_show_locals=False)

OverridesArg = typer.Argument(None, help="Config overrides such as trainer.devices=4 optim.lr=1e-4")


def _load(config: str, overrides: list[str] | None):
    from deepkeel.config import ConfigError, load_config

    try:
        return load_config(config, overrides or [])
    except ConfigError as err:
        typer.secho(str(err), fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from None


@app.command()
def train(
    config: str = typer.Argument(..., help="Experiment YAML"),
    overrides: list[str] = OverridesArg,
    launch: str | None = typer.Option(None, help="Hardware description YAML for several machines (ssh or slurm)"),
    dry_run: bool = typer.Option(False, help="With a SLURM launch: print the job script instead of submitting"),
) -> None:
    """Train a model. Lightning starts one process per GPU automatically."""
    from deepkeel.utils.distributed import launched_externally

    overrides = overrides or []
    cfg = _load(config, overrides)  # validate before starting anything
    if launch and not launched_externally():
        from deepkeel.launch import launch_training, load_launch

        raise typer.Exit(launch_training(load_launch(launch), config, overrides, dry_run=dry_run))
    if cfg.trainer.nodes > 1 and not launched_externally():
        typer.secho("Multi-node runs need --launch (ssh or slurm).", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    # With several GPUs Lightning starts the other processes by running this command again.
    # It re-runs sys.argv[0], which must be a Python file: the `deepkeel` executable is not one.
    sys.argv[0] = __file__

    from deepkeel.training.run import run_training

    result = run_training(cfg)
    if result["pipeline"]:
        typer.echo(f"Pipeline saved to {result['pipeline']}")


@app.command("eval")
def evaluate(
    config: str = typer.Argument(..., help="Experiment YAML (for the data and task)"),
    overrides: list[str] = OverridesArg,
    pipeline: str = typer.Option(..., help="Pipeline path or URI (local, s3://, comet://registry/...)"),
    split: str = typer.Option("test"),
    batch_size: int = typer.Option(64),
    output: str | None = typer.Option(None, help="Folder for the report and per-sample predictions"),
) -> None:
    """Evaluate a saved pipeline with the exact production code path."""
    from deepkeel.evaluation import evaluate_from_config

    metrics = evaluate_from_config(_load(config, overrides), pipeline, split, batch_size, output)
    for key, value in metrics.items():
        typer.echo(f"{key:<30} {value:.5f}")


@app.command()
def predict(
    pipeline: str = typer.Option(..., help="Pipeline path or URI"),
    inputs: str = typer.Option(..., help="A folder, a file, or a .txt list of inputs"),
    output: str = typer.Option("predictions.jsonl"),
    pattern: str = typer.Option("*", help="File pattern inside a folder"),
    batch_size: int = typer.Option(32),
) -> None:
    """Batch inference over many inputs (splits work across processes under torchrun)."""
    from deepkeel.inference import list_inputs
    from deepkeel.inference import predict as run_predict

    out = run_predict(pipeline, list_inputs(inputs, pattern), output, batch_size)
    typer.echo(f"Predictions written to {out}")


@app.command()
def export(
    pipeline: str = typer.Option(..., help="Pipeline path or URI"),
    output: str = typer.Option("export", help="Output folder"),
    fmt: str = typer.Option("onnx", "--format", help="Export format (onnx)"),
    input_shape: str | None = typer.Option(None, help="One sample's input shape, e.g. 3,224,224"),
    example: list[str] = typer.Option(None, help="Example input files (instead of --input-shape)"),
    verify: bool = typer.Option(True, help="Check the exported model against PyTorch"),
) -> None:
    """Export a pipeline's network for fast deployment, verified against the original."""
    if fmt != "onnx":
        typer.secho(f"Format '{fmt}' is not supported yet (onnx is).", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    from deepkeel.export import export_onnx

    shape = tuple(int(s) for s in input_shape.split(",")) if input_shape else None
    path = export_onnx(pipeline, output, example_inputs=example or None, input_shape=shape, verify=verify)
    typer.echo(f"Exported to {path}")


@app.command("describe-model")
def describe_model_cmd(config: str = typer.Argument(...), overrides: list[str] = OverridesArg,
                       depth: int = typer.Option(3)) -> None:
    """List module names and parameter counts (the names freeze and lr_multipliers use)."""
    from deepkeel.models import apply_finetune, build_model, describe_model

    cfg = _load(config, overrides)
    model = apply_finetune(build_model(cfg.model), cfg.finetune)
    typer.echo(describe_model(model, depth))


@app.command("estimate-memory")
def estimate_memory(config: str = typer.Argument(...), overrides: list[str] = OverridesArg) -> None:
    """Estimate GPU memory for weights, gradients and optimizer state per GPU."""
    from deepkeel.cli.estimate import estimate
    from deepkeel.models import apply_finetune, build_model
    from deepkeel.utils.misc import count_parameters

    cfg = _load(config, overrides)
    model = apply_finetune(build_model(cfg.model, for_inference=True), cfg.finetune)
    total, trainable = count_parameters(model)
    typer.echo(f"parameters: {total:,} total, {trainable:,} trainable")
    typer.echo(f"setup: {cfg.trainer.precision}, {cfg.optim.name}, strategy {cfg.trainer.strategy}, "
               f"{cfg.trainer.devices * cfg.trainer.nodes} GPU(s)")
    for name, gb in estimate(cfg, total, trainable):
        typer.echo(f"  {name:<38} {gb:8.2f} GB")
    typer.echo("Activations come on top and grow with batch size and input size; measure them "
               "with a short run.")


@app.command()
def doctor(output_dir: str = typer.Option(".", help="Where checkpoints will be written")) -> None:
    """Check the environment: PyTorch, Lightning, GPUs, bf16, NCCL, Comet, and free disk space."""
    import lightning
    import torch

    from deepkeel.__about__ import __version__

    def line(ok: bool | None, text: str) -> None:
        mark = {True: "ok  ", False: "FAIL", None: "info"}[ok]
        color = {True: typer.colors.GREEN, False: typer.colors.RED, None: typer.colors.BLUE}[ok]
        typer.secho(f"[{mark}] {text}", fg=color)

    line(None, f"deepkeel {__version__}, torch {torch.__version__}, lightning {lightning.__version__}, "
               f"python {sys.version.split()[0]}, {sys.platform}")
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        line(True, f"CUDA {torch.version.cuda}: {n} GPU(s): {', '.join(torch.cuda.get_device_name(i) for i in range(n))}")
        line(torch.cuda.is_bf16_supported(), "bf16 supported (use precision bf16-mixed)"
             if torch.cuda.is_bf16_supported() else "bf16 not supported (use precision 16-mixed)")
    else:
        line(None, "No CUDA GPU found: training will run on CPU")
    import torch.distributed as dist

    line(dist.is_available() and dist.is_nccl_available(), "NCCL available" if dist.is_nccl_available()
         else "NCCL not available (multi-GPU uses gloo, slower; expected on native Windows)")
    try:
        import comet_ml  # noqa: F401

        line(bool(os.environ.get("COMET_API_KEY")), "COMET_API_KEY is set" if os.environ.get("COMET_API_KEY")
             else "comet_ml installed but COMET_API_KEY is not set")
    except ImportError:
        line(None, 'comet_ml not installed (pip install "deepkeel[comet]")')
    free_gb = shutil.disk_usage(Path(output_dir).resolve()).free / 1024**3
    line(free_gb > 20, f"{free_gb:.0f} GB free in {Path(output_dir).resolve()}")
    from deepkeel.core.plugins import load_plugins

    line(None, f"plugins: {', '.join(load_plugins()) or 'none loaded'}")


@app.command()
def version() -> None:
    """Print the deepkeel version."""
    from deepkeel.__about__ import __version__

    typer.echo(__version__)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
