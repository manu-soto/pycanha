"""Errors raised while reading or running an ESATAN operations block.

Every error carries a stable ``code`` (what tests assert on), the line of the
statement it concerns and the file the block came from.  Three kinds:

* :class:`OpsSyntaxError` -- the text is not a statement of the language;
* :class:`OpsUnsupportedError` -- a construct ESATAN accepts but this package
  does not reproduce yet; it is refused *by name* rather than run differently;
* :class:`OpsRuntimeError` -- a statement failed while it ran (an unknown
  entity, a type mismatch, an index out of bounds...).

The first two are reading errors, so they derive from
:class:`~pycanha.io.esatan.errors.EsatanParseError` as well.
"""

from __future__ import annotations

import copy
from typing import Self

from ..errors import EsatanParseError

__all__ = ["OpsError", "OpsRuntimeError", "OpsSyntaxError", "OpsUnsupportedError"]


class OpsError(Exception):
    """Base of the operations-block errors."""

    default_code = "OPS_ERROR"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        line: int = 0,
        source: str = "",
    ) -> None:
        self.message = message
        self.code = code or self.default_code
        self.line = line
        self.source = source
        super().__init__(self._render())

    def _render(self) -> str:
        if self.source:
            where = f"{self.source}:{self.line}: "
        elif self.line:
            where = f"line {self.line}: "
        else:
            where = ""
        return f"{where}[{self.code}] {self.message}"

    def at(self, line: int, source: str = "") -> Self:
        """A copy of this error placed at ``line`` of ``source``.

        Errors raised below the statement level (type rules, entity lookups)
        do not know where they happened; the statement that ran them adds it.
        An error that already has a line keeps it.
        """
        if self.line:
            return self
        placed = copy.copy(self)
        placed.line = line
        placed.source = source or self.source
        placed.args = (placed._render(),)
        return placed


class OpsSyntaxError(OpsError, EsatanParseError):
    """The text is not a valid statement, or the blocks do not nest."""

    default_code = "OPS_SYNTAX"


class OpsUnsupportedError(OpsError, EsatanParseError):
    """A valid construct this package refuses rather than runs differently.

    ``construct`` names it (``"GOTO (computed)"``, ``"COMMON"``...), so a
    caller can count what a model needs.  ``partial`` is true for one met with
    a solution half done: leaving out the statement that solves would pass
    half a solution for a whole one, so nothing skips it.
    """

    default_code = "OPS_UNSUPPORTED"
    partial = False

    def __init__(
        self,
        construct: str,
        message: str = "",
        *,
        code: str | None = None,
        line: int = 0,
        source: str = "",
    ) -> None:
        self.construct = construct
        super().__init__(
            message or f"{construct} is not supported in operations blocks yet",
            code=code,
            line=line,
            source=source,
        )


class OpsRuntimeError(OpsError):
    """A statement could not be executed."""

    default_code = "OPS_RUNTIME"
