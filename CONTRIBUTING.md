# Contributing to deepkeel

## Branching model

| Branch | Purpose |
|---|---|
| `main` | Released versions only. Every commit on `main` is a tagged release (`v0.1.0`, ...). |
| `develop` | Integration branch. Feature, fix and refactor branches merge here. |
| `feature/<topic>` | New functionality, branched from `develop`. |
| `fix/<topic>` | Bug fixes, branched from `develop` (or from `main` as `hotfix/<topic>` for a release). |
| `refactor/<topic>` | Internal changes with no behaviour change. |
| `release/<version>` | Version bump and changelog; merged into `main` (tagged) and back into `develop`. |

Merges use `--no-ff` so each feature stays visible as one unit in the history.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `type(scope): summary`, then a body that
explains why. Types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `ci`, `perf`.

```
feat(callbacks): name any Lightning callback by its class path

A config can now use a callback deepkeel has no short name for, so new Lightning
callbacks work without a release.
```

## Rules for the codebase

1. **The core never imports domains or vendors.** `timm`, `transformers` and the Comet SDK are only
   imported in their plugin or integration modules (enforced by ruff's banned-api rule).
2. **Models take a dict and return a dict.**
3. **PyTorch Lightning is the only place that knows about multiple GPUs.** deepkeel code never starts
   processes or checks ranks itself; where it must write a file once, it asks `deepkeel.utils.distributed`.
4. **Every public behaviour has a test**, and correctness tests compare against a known answer
   (single GPU vs DDP, resumed vs uninterrupted, accumulation vs large batch).
5. **The public API is what `deepkeel/__init__.py` exports.** Breaking it needs a major version and a
   deprecation period of one minor release.

## Tests

```bash
pytest -m "not distributed"   # fast: unit, integration, vision
pytest -m distributed         # 2 processes with gloo on CPU
```
