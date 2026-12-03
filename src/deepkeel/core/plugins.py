"""Discovery of domain plugins through the ``deepkeel.plugins`` entry point group.

A plugin is any installed package that declares, in its pyproject::

    [project.entry-points."deepkeel.plugins"]
    my_domain = "my_package.domain:register"

The function is called once; importing its modules registers their components. Plugins whose
optional dependencies are missing are skipped with a debug message instead of failing.
"""

from __future__ import annotations

import logging
from importlib.metadata import entry_points

_log = logging.getLogger("deepkeel")
_loaded = False


def load_plugins() -> list[str]:
    """Load all installed plugins once. Returns the names of plugins that loaded."""
    global _loaded
    if _loaded:
        return []
    _loaded = True
    loaded: list[str] = []
    for ep in entry_points(group="deepkeel.plugins"):
        try:
            register = ep.load()
            register()
            loaded.append(ep.name)
        except ImportError as err:  # optional extra not installed
            _log.debug("Skipping plugin %s: %s", ep.name, err)
    return loaded
