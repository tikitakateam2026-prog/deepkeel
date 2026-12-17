# deepkeel

**The base deep learning infrastructure every model project is built on.**

Projects `pip install deepkeel`, write only what is unique to their problem (usually a dataset class
and a config file), and get training, multi-GPU scaling, mixed precision, crash-safe checkpoints,
Comet tracking, and one deployable model format.

Training runs on [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/). Lightning does the loop,
the devices, the precision, the checkpoints, and the callbacks; deepkeel puts a validated config, registries,
fine-tuning rules, data versioning, and the deployable pipeline around it.

```bash
pip install "deepkeel[vision,comet]"
deepkeel train configs/finetune.yaml
```

For the motivation and the full picture, open [`docs/overview.html`](docs/overview.html) in a browser.

## What it gives every project

| | |
|---|---|
| **Any domain, one trainer** | Domains are plugins; the core knows nothing about images, text, or audio. |
| **Every training mode** | From scratch, fine-tuning, frozen backbone, partial freeze, progressive unfreezing, LoRA, `init_from` your own model, exact resume. |
| **One GPU to a cluster** | Lightning's strategies (`ddp`, FSDP2 as `fsdp` / `hsdp`, `deepspeed`); one machine, several servers over SSH, or SLURM. No project code changes. |
| **Mixed precision** | Lightning's `bf16-mixed`, `16-mixed` with loss scaling, `bf16-true`, or `32-true`. |
| **Crash-safe** | A checkpoint after every epoch; run the same command again to resume. SLURM preemption saves and requeues. |
| **Reproducible** | Every run records its resolved config, git commit, environment, and dataset version. |
| **Comet** | Versioned datasets from Comet artifacts; experiments, models, and registry in Comet. |
| **One deployable unit** | A `Pipeline` bundles preprocessing, weights, and postprocessing for evaluation, inference, export, and serving. |

## Quickstart (runs anywhere, no data needed)

```bash
git clone https://github.com/tikitakateam2026-prog/deepkeel && cd deepkeel
pip install -e ".[vision,dev]"
deepkeel train examples/quickstart/config.yaml
```

## A project on top of deepkeel

```
my-project/
├── pyproject.toml              # dependencies = ["deepkeel[vision,comet]>=0.1,<1"]
├── my_project/
│   ├── data.py                 # the dataset class (required)
│   └── models.py               # custom heads or networks (optional)
└── configs/
    ├── finetune.yaml           # experiments
    └── launch/two-servers.yaml # hardware descriptions
```

```python
# my_project/data.py
from deepkeel import DATASETS, BaseDataset

@DATASETS.register("defects")
class DefectDataset(BaseDataset):
    classes = ["ok", "scratch", "dent", "crack", "stain"]

    def __init__(self, root, split, preprocessor, augment=None):
        super().__init__(root, split, preprocessor, augment)
        self.items = read_my_index(root / f"{split}.csv")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.make_sample(self.root / "images" / path, self.classes.index(label))
```

```yaml
# configs/finetune.yaml
imports: [my_project.data]
data:
  source: {type: comet_artifact, workspace: my-team, name: defects-dataset, version: 2.1.0}
  dataset: {name: defects}
  preprocessor: {name: image, from_pretrained: true}
  augment: {name: image_light_aug}
model:
  backbone: {name: timm, model_name: convnext_tiny.fb_in22k, pretrained: true}
  head: {name: linear, num_classes: 5}
task: {name: classification, num_classes: 5}
finetune: {lr_multipliers: {backbone: 0.1}}
trainer: {devices: 4, precision: bf16-mixed, batch_size: 64, max_epochs: 30}
tracking: {backend: comet, workspace: my-team, project: defect-detection}
output: {dir: runs/convnext, register_model: defect-detector}
```

A complete example with one config per training mode is in [`examples/image_classification`](examples/image_classification).

### What Lightning does and what deepkeel adds

| Lightning | deepkeel |
|---|---|
| The training loop, validation, sanity check, progress bar | `TaskModule`: one `LightningModule` for every task, driven by a `Task` (loss + metrics) |
| Devices, DDP, FSDP2, DeepSpeed, starting one process per GPU | `trainer.strategy` / `trainer.devices` in the config; `--launch` files for SSH and SLURM |
| Mixed precision, gradient accumulation and clipping | The `trainer` config section, validated before anything starts |
| `ModelCheckpoint`, `EarlyStopping`, EMA, SWA, every other callback | Naming them in the config (any of them by class path); progressive unfreezing |
| Checkpoint files and restoring them | One folder per run; rerun the command to resume; best weights restored for the export |
| The metrics and their sync across GPUs (`torchmetrics`) | Each task picks its metrics and feeds them the model outputs |
| `prepare_data` on one process per machine, `setup` on all | `DataModule`: data sources, the data contract check, loaders with good defaults |
| The `Logger` interface | Comet and local loggers that also record the run's config, data version, environment, and pipeline |

Everything `lightning.Trainer` accepts that deepkeel does not name goes under `trainer.lightning`:

```yaml
trainer:
  devices: 4
  precision: bf16-mixed
  lightning: {val_check_interval: 0.25, profiler: simple}
callbacks:
  - {name: model_checkpoint, monitor: val/accuracy, mode: max}
  - {name: early_stopping, monitor: val/accuracy, mode: max}
  - {name: lightning.pytorch.callbacks.StochasticWeightAveraging, swa_lrs: 0.01}
```

From Python, use deepkeel's `Trainer` (the Lightning trainer is `trainer.lightning`), or use the two
Lightning objects directly:

```python
import lightning as L
from deepkeel import ClassificationTask, DataModule, TaskModule, Trainer

Trainer(ClassificationTask(num_classes=5), max_epochs=10).fit(model, train_dataset, val_dataset)

module = TaskModule(model, ClassificationTask(num_classes=5), optim={"lr": 1e-4})
L.Trainer(max_epochs=10).fit(module, datamodule=DataModule(train_dataset, val_dataset, batch_size=64))
```

### The data contract

A dataset receives `root` (the folder its data source prepared), `split`, `preprocessor`, and `augment`,
and returns dict samples with at least `inputs` and `labels`. Deterministic preprocessing goes through the
given preprocessor (it is saved in the pipeline, so serving matches training); augmentation is for
training only. The contract is checked on a few samples before training starts.

### Custom components

Preprocessors, augmentations, postprocessors, tasks, data sources, and experiment loggers
inherit the base classes exported by `deepkeel`: `Preprocessor`, `Augmentation`, `Postprocessor`,
`Task`, `DataSource`, and `ExperimentLogger`. A class that leaves out a required method fails when it is built, before training
starts; optional methods have defaults.

What Lightning already defines has no deepkeel base class. A metric is a `torchmetrics.Metric`: a task
lists its metrics by name in `self.metrics`, and they are fed the logits and labels (override
`Task.update_metrics` to feed them something else). A callback is a `lightning.pytorch.Callback`. An
`ExperimentLogger` is a Lightning `Logger` with a few more hooks.

Registering a class makes pydantic check its constructor arguments against their type hints, so a wrong
value fails when the component is built: `in_features: "eight"` raises a `ValidationError` naming the
argument. Values from YAML still work (`1` for a float, a list for a tuple). Annotate every argument;
an unannotated one is not checked. Register a class you do not own with `register(..., validate=False)`,
since checking changes its `__init__` everywhere.

```python
import torch
from deepkeel import PREPROCESSORS, Preprocessor

@PREPROCESSORS.register("scale")
class Scale(Preprocessor):
    def __init__(self, factor: float = 1.0):
        self.factor = factor

    def preprocess(self, raw):
        return {"inputs": torch.as_tensor(raw, dtype=torch.float32) * self.factor}

    def state_dict(self):  # the constructor arguments, saved with the pipeline
        return {"factor": self.factor}
```

A data source has three methods. `prepare()` downloads; Lightning calls it on one process per machine while
the others wait, so it needs no rank checks. `root()` returns the local folder and runs on every process.
`describe()` returns a `DataSourceInfo`, a pydantic model with the fields that identify the data:

```python
from pathlib import Path
from deepkeel import DATA_SOURCES, DataSource, DataSourceInfo

class TableInfo(DataSourceInfo):
    source: str = "my_db"
    table: str

@DATA_SOURCES.register("my_db")
class TableSource(DataSource):
    def __init__(self, table: str):
        self.table = table

    def prepare(self) -> None:  # once per machine
        if not self.root().exists():
            ...

    def root(self) -> Path:
        return Path("~/.cache/my_db").expanduser() / self.table

    def describe(self) -> TableInfo:
        return TableInfo(table=self.table)
```

Entry points such as `build_datasets` and `Trainer` check their argument types at runtime, so passing a
task's name instead of the task fails at once with a clear error.

## Commands

| Command | What it does |
|---|---|
| `deepkeel train CONFIG [overrides] [--launch FILE]` | Train. Lightning starts one process per GPU automatically. |
| `deepkeel eval CONFIG --pipeline URI --split test` | Evaluate a saved pipeline with the production code path. |
| `deepkeel predict --pipeline URI --inputs DIR` | Batch inference to JSON lines. |
| `deepkeel export --pipeline URI --input-shape 3,224,224` | ONNX export, verified against PyTorch. |
| `deepkeel describe-model CONFIG` | Module names and parameter counts (for `freeze`, `lr_multipliers`). |
| `deepkeel estimate-memory CONFIG` | Memory per GPU for weights, gradients, optimizer state. |
| `deepkeel doctor` | Check PyTorch, Lightning, GPUs, bf16, NCCL, Comet, disk space. |

Overrides use dotted keys: `deepkeel train configs/x.yaml trainer.devices=8 optim.lr=1e-4`.
Quick checks before a long run: `trainer.fast_dev_run=true` and `trainer.overfit_batches=1`.

## Repository layout

```
src/deepkeel/
├── core/          interfaces, registries, plugin discovery
├── config/        typed schema, YAML loading, overrides, extends
├── data/          data sources (local, URI, Comet), datasets, the DataModule, preprocessing, contract checks
├── storage/       local, fsspec and comet:// URIs with a version-aware cache
├── models/        backbone + neck + head, builder, pretrained loading, fine-tuning rules
├── tasks/         classification, multi-label, regression
├── losses.py      the losses a task can name
├── optim.py       optimizer and learning-rate schedule from the config
├── postprocessing.py   logits to final answers, saved with the pipeline
├── training/      the Trainer (builds lightning.Trainer), the TaskModule, callbacks, run
├── pipeline/      the deployable bundle
├── evaluation.py  deepkeel eval: score a saved pipeline
├── inference.py   deepkeel predict: batch inference
├── export.py      deepkeel export: ONNX, verified against PyTorch
├── tracking/      local and Comet loggers (Lightning loggers)
├── launch/        several servers: ssh (torchrun), slurm (srun)
├── cli/           the deepkeel command
└── vision/        vision plugin (pip install "deepkeel[vision]")
```

## Platform support

Linux and WSL2 are fully supported. Native Windows supports single-GPU training and inference; multi-GPU
there uses the slower gloo backend because NCCL is not available.

## Development

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the branching model, commit conventions, and tests.

```bash
pip install -r requirements-dev.txt && pip install -e .
pytest -m "not distributed"      # unit, integration, vision
pytest -m distributed            # 2 processes on CPU
ruff check src tests
```

## Roadmap

Serving (`deepkeel serve` and NVIDIA Triton export), the NLP and audio plugins, hyperparameter search,
and a Kubernetes launcher. See `CHANGELOG.md` for what each release contains.
