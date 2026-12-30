"""Reaching the packages that only drawing needs.

pyvista, matplotlib and Qt are imported when something is drawn, not when
pycanha is: a script that builds and solves a model on a machine without a
screen neither waits for them nor needs them installed.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from types import ModuleType

#: What to import to draw, by top-level package.
VIEWER_PACKAGES = frozenset({"PySide6", "matplotlib", "pyvista", "pyvistaqt", "vtk", "vtkmodules"})


def viewer_import(name: str) -> ModuleType:
    """Import ``name``, saying what to install if a drawing package is missing.

    Any other failure is left as it is: a broken install of one of these
    packages is not a missing one.
    """
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        missing = (error.name or "").partition(".")[0]
        if missing not in VIEWER_PACKAGES:
            raise
        msg = (
            f"drawing needs {missing}, which is not installed. Install the packages "
            "the plots and the viewer use: pip install pyvista pyvistaqt PySide6-Essentials "
            "matplotlib"
        )
        raise ModuleNotFoundError(msg, name=error.name) from error


class LazyModule:
    """Stand-in for a drawing package that imports it on first use."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attribute: str) -> Any:
        return getattr(viewer_import(self._name), attribute)
