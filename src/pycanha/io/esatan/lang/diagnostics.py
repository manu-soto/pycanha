"""Diagnostics produced while reading or writing an ESATAN model.

The machinery is shared with the other formats -- see
:mod:`pycanha.io.diagnostics` -- and only the exception raised under ``strict``
belongs to ESATAN.  The names are re-exported here so that the ESATAN reader's
callers keep one obvious import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...diagnostics import Diagnostic, Severity
from ...diagnostics import DiagnosticCollector as _BaseCollector
from ..errors import EsatanParseError

if TYPE_CHECKING:
    from ..geometry.deferred import Deferred

__all__ = ["Diagnostic", "DiagnosticCollector", "Severity"]


class DiagnosticCollector(_BaseCollector):
    """Collects diagnostics, raising :class:`EsatanParseError` under ``strict``."""

    error_type = EsatanParseError

    _deferred: Deferred | None = None
    """The statements a geometry read understood but did not apply, by kind."""

    current_source: str | None = None
    """The file the statement being read comes from.  A diagnostic that names no
    file of its own is given this one, and the root file when it is None, so
    that one raised from an included file says which."""

    def add(
        self,
        severity: Severity,
        code: str,
        message: str,
        *,
        line: int = 0,
        source: str | None = None,
    ) -> Diagnostic:
        """Record one diagnostic, from the file being read unless *source* says."""
        return super().add(
            severity,
            code,
            message,
            line=line,
            source=self.current_source if source is None else source,
        )
