# deepkeel: context for Claude Code

deepkeel is a pip-installable deep learning **library** (not an application). Model projects install it,
write only their dataset class (sometimes a model) and YAML configs, and get training, scaling, tracking
and deployment from deepkeel. `docs/overview.html` is the presentation of the whole design.

## Status (v0.1.0)

- Built in a claude.ai session and handed over here. Repository: github.com/tikitakateam2026-prog/deepkeel.
- **Not pushed yet**: the owner's computer could not reach github.com (`Failed to connect to github.com port
  443`, likely a firewall, proxy or VPN). When the network works: `git push origin --all && git push origin --tags`.
- **Tests have not been run yet** (PyTorch was not installed where the code was written). First job here:
  ```
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
  pip install -r requirements-dev.txt && pip install -e .
  pytest -m "not distributed" -q
  pytest -m distributed -q        # Linux/WSL only (2 processes, gloo)
  ruff check src tests
  ```
  Fix failures on `fix/<topic>` branches merged into `develop` (see CONTRIBUTING.md).

## The owner's environment

- Windows PC with PyCharm. The user prefers short, plain explanations.
- Experiment data lives in **Comet** (versioned artifacts); experiments, configs, hyperparameters and models
  are tracked in Comet. The API key comes from `COMET_API_KEY`, never from a config file.
- Must support training on a cluster (SLURM) and on two servers connected directly (SSH launcher), and both
  Linux and Windows (Windows: single GPU natively; multi-GPU only via gloo; WSL2 recommended).

## Design decisions (keep them)

1. The core knows nothing about domains or vendors. Domains are plugins (`deepkeel.vision`, entry point
   group `deepkeel.plugins`); Comet calls live only in `integrations/comet.py`. Ruff bans timm/transformers
   imports outside plugins.
2. Components are found by name through registries (`core/registry.py`); projects register their own and
   list their modules under `imports:` in the config.
3. Batches and model outputs are dicts (`inputs`, `labels`, `logits`). Models: dict in, dict out, with named
   parts (`backbone`, `neck`, `head`) because freezing and lr multipliers refer to them by name.
4. A **Task** owns loss and metrics; the trainer never knows the problem type.
5. A **Strategy** (`single`, `ddp`, `fsdp` = FSDP2 `fully_shard`, `hsdp`) is the only place that knows about
   multiple GPUs. Evaluation uses an unpadded sampler so distributed metrics are exact.
6. **Precision**: `32`, `bf16-mixed` (default), `fp16-mixed` (GradScaler, ShardedGradScaler under FSDP),
   `bf16-true`.
7. **Training modes** are config: from scratch, full fine-tune with `lr_multipliers`, `freeze`, partial freeze,
   `unfreeze_at_epoch` (optimizer groups for these are reserved up front so resume works), LoRA via peft,
   `init_from` (new run from own weights, `strict: false` for a new head), `resume_from: auto` (exact resume,
   including mid-epoch, same Comet experiment).
8. The **Pipeline** (preprocessor + safetensors weights + postprocessor + metadata) is the single deployable
   unit used by evaluation, inference, export and (later) serving, so training and production never drift.
   Deterministic preprocessing goes through the preprocessor; augmentation is training-only.
9. Dataset contract: constructor `(root, split, preprocessor, augment, **config_args)`, dict samples with
   `inputs` and `labels`, picklable. Checked by `data/validation.py` before training.
10. Library hygiene: dependency ranges not pins, a small public API in `deepkeel/__init__.py`, semver.

## Repository conventions

- Branches: `main` (tagged releases only), `develop` (integration), `feature/*`, `fix/*`, `refactor/*`,
  `release/<version>`. Merge with `--no-ff`.
- Conventional Commits (`feat(scope): ...`, `fix(scope): ...`) with a body explaining why.
- Every behaviour has a test; correctness tests compare against a known answer (resume vs uninterrupted,
  DDP vs single process, accumulation vs a large batch, bf16 vs fp32).

## Roadmap (agreed, not built yet)

- `deepkeel serve` (FastAPI, dynamic batching) and export to an NVIDIA Triton model repository
  (Python-backend pre/postprocessing that reuses deepkeel, `verify-serving`, `triton://` pipelines).
- NLP and audio plugins, a detection task (FPN neck, NMS postprocessor), hyperparameter search (Optuna),
  Kubernetes launcher, memory estimation of activations, a `doctor` bandwidth test between nodes.
