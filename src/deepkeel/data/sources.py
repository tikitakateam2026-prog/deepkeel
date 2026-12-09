"""Data sources make data available as a local folder. Datasets only read that folder.

Only one process per machine downloads; the others wait at a barrier, so 8 GPUs on a server
never download the same dataset 8 times.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from deepkeel.core.interfaces import DataSource, DataSourceInfo, DistributedContext
from deepkeel.core.registry import DATA_SOURCES
from deepkeel.core.validation import checked
from deepkeel.storage.uri import CometURI, resolve
from deepkeel.utils.logging import get_logger

log = get_logger(__name__)


def _is_local_main(strategy: DistributedContext | None) -> bool:
    return strategy is None or strategy.is_local_main


def _barrier(strategy: DistributedContext | None) -> None:
    if strategy is not None:
        strategy.barrier()


class LocalSourceInfo(DataSourceInfo):
    source: Literal["local"] = "local"
    path: str


class URISourceInfo(DataSourceInfo):
    source: Literal["uri"] = "uri"
    uri: str


class CometSourceInfo(DataSourceInfo):
    source: Literal["comet"] = "comet"
    workspace: str
    name: str
    version: str | None


@DATA_SOURCES.register("local")
class LocalSource(DataSource):
    """A folder that is already on disk (local, NFS, or a mounted share)."""

    def __init__(self, path: str):
        self.path = Path(path).expanduser()

    def prepare(self, strategy: DistributedContext | None = None) -> Path:
        if not self.path.exists():
            raise FileNotFoundError(f"Data folder does not exist: {self.path}")
        return self.path

    def describe(self) -> LocalSourceInfo:
        return LocalSourceInfo(path=str(self.path))


@DATA_SOURCES.register("uri")
class URISource(DataSource):
    """Any fsspec URI (s3://, gs://, https://), downloaded into the cache."""

    def __init__(self, uri: str):
        self.uri = uri

    def prepare(self, strategy: DistributedContext | None = None) -> Path:
        if _is_local_main(strategy):
            resolve(self.uri)
        _barrier(strategy)
        return resolve(self.uri)

    def describe(self) -> URISourceInfo:
        return URISourceInfo(uri=self.uri)


@DATA_SOURCES.register("comet_artifact")
class CometArtifactSource(DataSource):
    """A versioned Comet artifact. Pin ``version`` for experiments you want to reproduce."""

    def __init__(self, workspace: str, name: str, version: str | None = None, alias: str | None = None):
        self.ref = CometURI("artifact", workspace, name, version or alias)

    def prepare(self, strategy: DistributedContext | None = None) -> Path:
        uri = f"comet://{self.ref.workspace}/{self.ref.name}" + (f":{self.ref.version}" if self.ref.version else "")
        if _is_local_main(strategy):
            if self.ref.version is None:
                log.warning("Dataset %s has no pinned version; using the latest. Pin it to reproduce runs.", self.ref.name)
            path = resolve(uri, refresh=self.ref.version is None)
            log.info("Dataset %s:%s ready at %s", self.ref.name, self.ref.version or "latest", path)
        _barrier(strategy)
        return self.ref.cache_path

    def describe(self) -> CometSourceInfo:
        return CometSourceInfo(workspace=self.ref.workspace, name=self.ref.name, version=self.ref.version)


@checked
def build_source(spec: dict[str, Any] | None) -> DataSource | None:
    if spec is None:
        return None
    spec = dict(spec)
    # Only fall back to 'name' without a 'type': a comet artifact's 'name' is its own argument.
    kind = spec.pop("type") if "type" in spec else spec.pop("name", None)
    if kind is None:
        raise KeyError("data.source needs a 'type', e.g. {type: comet_artifact, workspace: ..., name: ...}")
    return DATA_SOURCES.build(kind, **spec)
