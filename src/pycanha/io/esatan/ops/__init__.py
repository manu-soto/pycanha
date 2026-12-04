"""ESATAN operations blocks: ``$INITIAL``, ``$VARIABLES1``, ``$VARIABLES2``,
``$EXECUTION`` and ``$OUTPUTS``.

These blocks are written in Mortran, ESATAN's superset of Fortran 77.  This
package reads them -- :mod:`.source` splits the fixed-form text into
statements, :mod:`.lexer` cuts each statement into tokens,
:mod:`.expressions` reads expressions into the tree of :mod:`.ir`.
"""

from __future__ import annotations

from . import ir
from .errors import OpsError, OpsRuntimeError, OpsSyntaxError, OpsUnsupportedError
from .expressions import parse_expression
from .lexer import Token, TokenKind, tokenize
from .source import LogicalLine, logical_lines

__all__ = [
    "LogicalLine",
    "OpsError",
    "OpsRuntimeError",
    "OpsSyntaxError",
    "OpsUnsupportedError",
    "Token",
    "TokenKind",
    "ir",
    "logical_lines",
    "parse_expression",
    "tokenize",
]
