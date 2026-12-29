"""ESATAN-TMS model files.

:func:`run` solves an analysis file (``.d``) and saves its results.  The
reader of those files, :class:`~pycanha.io.ESATANReader`, lives in
:mod:`pycanha.io.esatan_reader`; this package holds its implementation
modules, the Workbench language (:mod:`.lang`), the geometry reader
(:mod:`.geometry`) and the case-file readers (:mod:`.cases`): :func:`load_case`
and the radiative- and analysis-case readers, reachable here.  They, like
:func:`run`, are imported on first use, so importing this package stays light.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .errors import EsatanParseError

if TYPE_CHECKING:
    from .cases import (
        Case,
        CaseFileRead,
        WorkbenchSession,
        load_case,
        read_esatan_ere,
        read_esatan_erk,
    )
    from .deck_run import DeckNotSupportedError, DeckRun, run

__all__ = [
    "Case",
    "CaseFileRead",
    "DeckNotSupportedError",
    "DeckRun",
    "EsatanParseError",
    "WorkbenchSession",
    "load_case",
    "read_esatan_ere",
    "read_esatan_erk",
    "run",
]

#: Names reached through :mod:`.cases`, imported when first asked for.
_FROM_CASES = frozenset(
    {"Case", "CaseFileRead", "WorkbenchSession", "load_case", "read_esatan_ere", "read_esatan_erk"}
)
#: Names reached through :mod:`.deck_run`, likewise.
_FROM_DECK_RUN = frozenset({"DeckNotSupportedError", "DeckRun", "run"})


def __getattr__(name: str) -> Any:
    if name in _FROM_CASES:
        return getattr(import_module(".cases", __name__), name)
    if name in _FROM_DECK_RUN:
        return getattr(import_module(".deck_run", __name__), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
