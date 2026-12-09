"""Runtime type checks with pydantic.

Type hints alone are not enforced, so a wrong argument (a strategy name instead of a strategy, the
string "ten" for a number of classes) would fail deep inside, or not at all.

* ``checked`` validates a function's arguments and return value in strict mode: no coercion, and
  class types are checked with ``isinstance``. Used on the library's entry points.
* ``checked_init`` validates a constructor's arguments in lax mode, so values from a YAML config
  still work (a list where a tuple is expected, ``1`` where a float is expected, a string path),
  while a value of the wrong kind fails with a ``ValidationError`` when the object is built.
  Every class registered in a registry gets it automatically.

Only annotated parameters are checked; an unannotated one accepts anything.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, validate_call

T = TypeVar("T")

checked = validate_call(config=ConfigDict(arbitrary_types_allowed=True, strict=True), validate_return=True)

checked_init = validate_call(config=ConfigDict(arbitrary_types_allowed=True))


def is_validated(func: Any) -> bool:
    return hasattr(func, "raw_function")


def validate_constructor(obj: T) -> T:
    """Make ``obj`` check its arguments when called: a class's ``__init__``, or a factory function.

    Pydantic models validate their fields already and are returned unchanged.
    """
    if inspect.isclass(obj):
        if issubclass(obj, BaseModel):
            return obj
        init: Callable[..., None] = obj.__init__
        if init is object.__init__ or is_validated(init):
            return obj
        obj.__init__ = checked_init(init)  # type: ignore[method-assign]
        return obj
    if inspect.isfunction(obj) and not is_validated(obj):
        return checked_init(obj)  # type: ignore[return-value]
    return obj
