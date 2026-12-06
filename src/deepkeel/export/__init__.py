"""Export a pipeline's network to ONNX and verify the exported model gives the same outputs.

Pre- and postprocessing stay in the pipeline metadata, so serving systems (or NVIDIA Triton) can
rebuild them with deepkeel instead of re-implementing them.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

from deepkeel.pipeline import Pipeline
from deepkeel.pipeline.pipeline import META
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)


class _TensorWrapper(nn.Module):
    """Exposes ``model({"inputs": x})`` as ``model(x) -> tuple`` for exporters."""

    def __init__(self, model: nn.Module, output_keys: list[str]):
        super().__init__()
        self.model, self.output_keys = model, output_keys

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model({"inputs": inputs})
        return tuple(out[k] for k in self.output_keys)


def export_onnx(pipeline: Pipeline | str, output_dir: str | Path, example_inputs: list[Any] | None = None,
                input_shape: tuple[int, ...] | None = None, opset: int = 17, verify: bool = True,
                atol: float = 1e-3, dynamo: bool = False) -> Path:
    """Export with either real ``example_inputs`` (preprocessed by the pipeline) or a random
    tensor of ``input_shape`` (one sample, without the batch dimension)."""
    pipe = Pipeline.load(pipeline, device="cpu") if isinstance(pipeline, (str, Path)) else pipeline
    model = pipe.model.float().cpu().eval()
    if example_inputs:
        x = pipe.preprocessor.collate([pipe.preprocessor.preprocess(e) for e in example_inputs])["inputs"].float()
    elif input_shape:
        x = torch.randn(2, *input_shape)
    else:
        raise ValueError("Pass example_inputs or input_shape")
    with torch.inference_mode():
        reference = model({"inputs": x})
    keys = [k for k, v in reference.items() if isinstance(v, torch.Tensor)]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.onnx"
    dynamic = {"inputs": {0: "batch"}, **{k: {0: "batch"} for k in keys}}
    torch.onnx.export(_TensorWrapper(model, keys), (x,), str(path), input_names=["inputs"], output_names=keys,
                      dynamic_axes=dynamic, opset_version=opset, dynamo=dynamo)
    if isinstance(pipeline, (str, Path)):
        from deepkeel.storage.uri import resolve

        shutil.copy(resolve(pipeline) / META, out_dir / META)  # pre/postprocessing travel with the model
    if verify:
        verify_onnx(path, x, {k: reference[k] for k in keys}, atol)
    log.info("Exported %s", path)
    return path


def verify_onnx(path: Path, x: torch.Tensor, expected: dict[str, torch.Tensor], atol: float = 1e-3) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        log.warning('onnxruntime is not installed; skipping verification (pip install "deepkeel[export]")')
        return
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(list(expected), {"inputs": x.numpy()})
    for (key, ref), got in zip(expected.items(), actual, strict=True):
        diff = (ref - torch.from_numpy(got)).abs().max().item()
        if diff > atol:
            raise ValueError(f"Export mismatch on '{key}': max difference {diff:.2e} > {atol}")
        log.info("Verified %s: max difference %.2e", key, diff)
