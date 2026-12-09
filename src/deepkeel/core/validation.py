"""Runtime type checks at the library's entry points.

Type hints alone are not enforced, so a wrong argument (a strategy name instead of a strategy, a
dict instead of a ``DataSourceInfo``) would fail deep inside, or not at all. ``checked`` validates
the arguments and the return value against the hints with pydantic, in strict mode: no coercion,
and class types are checked with ``isinstance``.
"""

from __future__ import annotations

from pydantic import ConfigDict, validate_call

checked = validate_call(config=ConfigDict(arbitrary_types_allowed=True, strict=True), validate_return=True)
