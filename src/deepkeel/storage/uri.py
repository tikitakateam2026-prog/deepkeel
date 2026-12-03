"""One way to reach files anywhere: local paths, NFS, ``s3://`` / ``gs://`` (via fsspec) and ``comet://``.

Remote files are downloaded into a version-specific cache and a local path is returned, so the rest
of the library only ever works with local paths.

Comet URIs:

* ``comet://registry/<workspace>/<model>:<version>``  a model in the Comet Model Registry
* ``comet://<workspace>/<artifact>:<version>``        a Comet artifact (e.g. a dataset)
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

CACHE_DIR = Path(os.environ.get("DEEPKEEL_CACHE", Path.home() / ".cache" / "deepkeel"))
_DONE = ".complete"


@dataclass(frozen=True)
class CometURI:
    kind: str  # "registry" or "artifact"
    workspace: str
    name: str
    version: str | None

    @property
    def cache_path(self) -> Path:
        return CACHE_DIR / "comet" / self.kind / self.workspace / self.name / (self.version or "latest")


def parse_comet_uri(uri: str) -> CometURI:
    if not uri.startswith("comet://"):
        raise ValueError(f"Not a comet:// URI: {uri}")
    parts = uri[len("comet://") :].strip("/").split("/")
    kind = "artifact"
    if parts[0] == "registry":
        kind, parts = "registry", parts[1:]
    if len(parts) != 2:
        raise ValueError(f"Expected comet://[registry/]<workspace>/<name>[:<version>], got {uri}")
    workspace, name_version = parts
    name, _, version = name_version.partition(":")
    return CometURI(kind, workspace, name, version or None)


def is_remote(uri: str | os.PathLike[str]) -> bool:
    s = str(uri)
    return "://" in s and not s.startswith("file://")


def _is_complete(path: Path) -> bool:
    return (path / _DONE).exists()


def _mark_complete(path: Path) -> None:
    (path / _DONE).touch()


def resolve(uri: str | os.PathLike[str], refresh: bool = False) -> Path:
    """Return a local path for ``uri``, downloading into the cache when needed."""
    s = str(uri)
    if s.startswith("file://"):
        return Path(s[len("file://") :])
    if not is_remote(s):
        return Path(s).expanduser()
    if s.startswith("comet://"):
        return _resolve_comet(parse_comet_uri(s), refresh)
    return _resolve_fsspec(s, refresh)


def _resolve_comet(ref: CometURI, refresh: bool) -> Path:
    from deepkeel.integrations import comet

    target = ref.cache_path
    if _is_complete(target) and not refresh:
        return target
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    if ref.kind == "registry":
        comet.download_registry_model(ref.workspace, ref.name, ref.version, target)
    else:
        comet.download_artifact(ref.workspace, ref.name, ref.version, target)
    _mark_complete(target)
    return target


def _resolve_fsspec(uri: str, refresh: bool) -> Path:
    import hashlib

    import fsspec

    target = CACHE_DIR / "remote" / hashlib.sha1(uri.encode()).hexdigest()[:16]
    if _is_complete(target) and not refresh:
        return target / Path(uri.rstrip("/")).name
    fs, path = fsspec.core.url_to_fs(uri)
    target.mkdir(parents=True, exist_ok=True)
    local = target / Path(path.rstrip("/")).name
    fs.get(path, str(local), recursive=fs.isdir(path))
    _mark_complete(target)
    return local


def upload(local: str | os.PathLike[str], uri: str) -> None:
    """Copy a local file or folder to a remote fsspec URI (s3://, gs://, ...)."""
    import fsspec

    fs, path = fsspec.core.url_to_fs(uri)
    fs.put(str(local), path, recursive=Path(local).is_dir())
