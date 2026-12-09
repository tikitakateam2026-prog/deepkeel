"""Name-based registries of components.

Configs refer to components by name (``head: {name: linear}``). Libraries and projects add their
own components with a decorator, so the base repo never needs to know a project exists::

    from deepkeel import HEADS

    @HEADS.register("defect_head")
    class DefectHead(nn.Module): ...
"""

from __future__ import annotations

import copy
import difflib
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TypeVar

from deepkeel.core.validation import validate_constructor

T = TypeVar("T")


class Registry:
    """A catalog of named factories (classes or functions) of one kind."""

    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str | None = None, *, override: bool = False, validate: bool = True) -> Callable[[T], T]:
        """Decorator that registers a class or function under ``name`` (default: its own name).

        With ``validate`` (the default), the class's constructor or the function checks its
        arguments against their type hints with pydantic, so a wrong value fails when the component
        is built. Pass ``validate=False`` when registering a class you do not own (e.g. from torch),
        since its ``__init__`` would be changed everywhere.
        """

        def wrap(obj: T) -> T:
            if validate:
                obj = validate_constructor(obj)
            key = name or getattr(obj, "__name__", None)
            if not key:
                raise ValueError(f"Cannot infer a name for {obj!r}; pass register('name').")
            if key in self._items and not override and self._items[key] is not obj:
                raise KeyError(
                    f"{self.kind} '{key}' is already registered by {self._items[key]!r}. "
                    "Use a different name or register(..., override=True)."
                )
            self._items[key] = obj  # type: ignore[assignment]
            try:
                obj._registry_name = key  # type: ignore[attr-defined]
            except (AttributeError, TypeError):
                pass
            return obj

        return wrap

    def get(self, name: str) -> Callable[..., Any]:
        if name not in self._items:
            from deepkeel.core.plugins import load_plugins

            load_plugins()  # a plugin may provide it
        if name not in self._items:
            hint = difflib.get_close_matches(name, self._items, n=1)
            did_you_mean = f" Did you mean '{hint[0]}'?" if hint else ""
            raise KeyError(
                f"Unknown {self.kind} '{name}'.{did_you_mean} Available: {sorted(self._items) or 'none'}. "
                "If it is defined in your project, list its module under `imports:` in the config."
            )
        return self._items[name]

    def build(self, spec: str | Mapping[str, Any], **kwargs: Any) -> Any:
        """Build from a name or a config dict ``{"name": ..., **kwargs}``. Explicit kwargs win."""
        if isinstance(spec, str):
            name, params = spec, {}
        else:
            params = copy.deepcopy(dict(spec))
            if "name" not in params:
                raise KeyError(f"A {self.kind} config needs a 'name' key, got keys {sorted(params)}")
            name = params.pop("name")
        params.update(kwargs)
        return self.get(name)(**params)

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._items))

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"Registry({self.kind!r}, {self.names()})"


def registry_name(obj: Any) -> str | None:
    """The name a class (or an instance of it) was registered under, if any."""
    return getattr(obj, "_registry_name", None) or getattr(type(obj), "_registry_name", None)


MODELS = Registry("model")
BACKBONES = Registry("backbone")
NECKS = Registry("neck")
HEADS = Registry("head")
DATA_SOURCES = Registry("data source")
DATASETS = Registry("dataset")
PREPROCESSORS = Registry("preprocessor")
AUGMENTATIONS = Registry("augmentation")
POSTPROCESSORS = Registry("postprocessor")
TASKS = Registry("task")
LOSSES = Registry("loss")
METRICS = Registry("metric")
OPTIMIZERS = Registry("optimizer")
SCHEDULERS = Registry("scheduler")
CALLBACKS = Registry("callback")
LOGGERS = Registry("logger")
STRATEGIES = Registry("strategy")
