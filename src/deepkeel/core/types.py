"""Shared type definitions.

A batch is always a dict of named fields. Dicts let one trainer handle images, token sequences,
audio, and multimodal inputs without special cases. Conventional keys:

* ``inputs``  what the model consumes (image tensor, token ids, waveform, sensor window)
* ``labels``  the training target
* anything else a task or model needs (``attention_mask``, ``boxes``, ``id``, ...)

A model returns a dict too, with its main result under ``logits`` (or ``predictions``).
"""

from __future__ import annotations

from typing import Any

import torch

Batch = dict[str, Any]
Sample = dict[str, Any]
ModelOutput = dict[str, Any]

INPUTS = "inputs"
LABELS = "labels"


def output_logits(out: ModelOutput) -> torch.Tensor:
    for key in ("logits", "predictions"):
        if key in out:
            return out[key]
    raise KeyError(f"Model output has no 'logits' or 'predictions'; got {sorted(out)}")
