"""The deployable unit: preprocessing + model weights + postprocessing + metadata.

Evaluation, batch inference, export, and serving all use this object, so there is exactly one way
to run a trained model and training and production cannot drift apart. A saved pipeline is a folder::

    pipeline/
    ├── model.safetensors   weights only: safe to load, no code execution
    └── pipeline.yaml       model config, preprocessor, postprocessor, metrics, versions, lineage

It loads the same way from disk, S3, or the Comet Model Registry::

    pipe = Pipeline.load("comet://registry/my-team/defect-detector:1.3.0")
    pipe.predict(["part_0001.png", "part_0002.png"])
"""

from __future__ import annotations

import datetime as dt
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from deepkeel.__about__ import __version__
from deepkeel.core.interfaces import Postprocessor, Preprocessor
from deepkeel.core.registry import POSTPROCESSORS, PREPROCESSORS, registry_name
from deepkeel.core.validation import checked_init
from deepkeel.models.builder import build_model
from deepkeel.storage.uri import is_remote, resolve, upload
from deepkeel.utils.logging import get_logger
from deepkeel.utils.misc import to_device

log = get_logger(__name__)
WEIGHTS, META = "model.safetensors", "pipeline.yaml"
FORMAT_VERSION = 1


def component_spec(component: Any) -> dict[str, Any] | None:
    """``{"name": <registered name>, **constructor args}`` so the component can be rebuilt."""
    if component is None:
        return None
    name = registry_name(component)
    if name is None:
        raise ValueError(f"{type(component).__name__} is not registered; register it so the pipeline can rebuild it")
    return {"name": name, **component.state_dict()}


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class Pipeline:
    @checked_init
    def __init__(self, preprocessor: Preprocessor, model: nn.Module, postprocessor: Postprocessor | None = None,
                 metadata: dict[str, Any] | None = None, device: str | torch.device | None = None,
                 precision: str | None = None):
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.metadata = dict(metadata or {})
        self.device = torch.device(device or _default_device())
        self.model = model.to(self.device).eval()
        self.autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision or "", None)

    # inference ---------------------------------------------------------------------------
    @torch.inference_mode()
    def forward_batch(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        batch = to_device(batch, self.device)
        if self.autocast_dtype is not None and self.device.type in ("cuda", "cpu"):
            with torch.autocast(self.device.type, dtype=self.autocast_dtype):
                return self.model(batch)
        return self.model(batch)

    def predict(self, raw_inputs: Sequence[Any] | Any, batch_size: int = 32) -> list[Any]:
        single = not isinstance(raw_inputs, (list, tuple))
        items = [raw_inputs] if single else list(raw_inputs)
        results: list[Any] = []
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            batch = self.preprocessor.collate([self.preprocessor.preprocess(x) for x in chunk])
            outputs = self.forward_batch(batch)
            if self.postprocessor is None:
                results.extend({k: v[i].float().cpu() for k, v in outputs.items()} for i in range(len(chunk)))
            else:
                results.extend(self.postprocessor.postprocess(outputs, batch))
        return results[0] if single else results

    # persistence -------------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        from safetensors.torch import save_file

        if is_remote(path):
            with tempfile.TemporaryDirectory() as tmp:
                local = self.save(Path(tmp) / "pipeline")
                upload(local, str(path))
            return Path(str(path))
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu().contiguous().clone() for k, v in self.model.state_dict().items()}
        save_file(state, str(folder / WEIGHTS))
        meta = {
            "format_version": FORMAT_VERSION,
            "deepkeel_version": __version__,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            **self.metadata,
            "preprocessor": component_spec(self.preprocessor),
            "postprocessor": component_spec(self.postprocessor),
        }
        (folder / META).write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
        log.info("Saved pipeline to %s", folder)
        return folder

    @classmethod
    def load(cls, uri: str | Path, device: str | torch.device | None = None, precision: str | None = None) -> Pipeline:
        from safetensors.torch import load_file

        folder = resolve(uri)
        meta_path = folder / META
        if not meta_path.exists():
            raise FileNotFoundError(f"{uri} is not a deepkeel pipeline (no {META})")
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        _check_compatible(meta)
        if "model" not in meta:
            raise ValueError(f"{META} has no model config")
        model = build_model(meta["model"], for_inference=True)
        model.load_state_dict(load_file(str(folder / WEIGHTS)), strict=True)
        pre = PREPROCESSORS.build(meta["preprocessor"]) if meta.get("preprocessor") else None
        post = POSTPROCESSORS.build(meta["postprocessor"]) if meta.get("postprocessor") else None
        extra = {k: v for k, v in meta.items() if k not in ("preprocessor", "postprocessor")}
        return cls(pre, model, post, extra, device=device, precision=precision)


def _check_compatible(meta: dict[str, Any]) -> None:
    fmt = meta.get("format_version", 1)
    if fmt > FORMAT_VERSION:
        raise RuntimeError(f"Pipeline format {fmt} is newer than this deepkeel ({__version__}) supports; upgrade deepkeel")
    saved = str(meta.get("deepkeel_version", "0"))
    if saved.split(".")[0] != __version__.split(".")[0]:
        log.warning("Pipeline was saved with deepkeel %s; this is %s", saved, __version__)
