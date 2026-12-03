"""All direct calls to the Comet SDK live here, so the rest of the library stays vendor-neutral."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def require_comet() -> Any:
    try:
        import comet_ml
    except ImportError as err:
        raise ImportError('Comet support needs the comet extra: pip install "deepkeel[comet]"') from err
    return comet_ml


def _experiment_for_download(workspace: str) -> tuple[Any, bool]:
    """Reuse the running experiment when there is one (it links the data to the run in Comet)."""
    comet_ml = require_comet()
    running = comet_ml.get_running_experiment()
    if running is not None:
        return running, False
    # Processes without an experiment (other nodes, offline tools) use a short-lived one.
    exp = comet_ml.start(workspace=workspace, project_name="deepkeel-downloads")
    exp.add_tag("artifact-download")
    return exp, True


def download_artifact(workspace: str, name: str, version: str | None, target: Path) -> dict[str, Any]:
    exp, owned = _experiment_for_download(workspace)
    try:
        logged = exp.get_artifact(name, workspace, version_or_alias=version)
        logged.download(str(target))
        return {"name": name, "workspace": workspace, "version": str(getattr(logged, "version", version))}
    finally:
        if owned:
            exp.end()


def download_registry_model(workspace: str, registry_name: str, version: str | None, target: Path) -> None:
    comet_ml = require_comet()
    comet_ml.API().download_registry_model(
        workspace, registry_name, version=version, output_path=str(target), expand=True
    )
