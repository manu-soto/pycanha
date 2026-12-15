"""ESATAN operations blocks: ``$INITIAL``, ``$VARIABLES1``, ``$VARIABLES2``,
``$EXECUTION`` and ``$OUTPUTS``.

These blocks are written in Mortran, ESATAN's superset of Fortran 77.  This
package reads them -- :mod:`.source` splits the fixed-form text into
statements, :mod:`.lexer` cuts each statement into tokens,
:mod:`.expressions` and :mod:`.parser` build the statement tree of
:mod:`.ir` -- and runs them: :class:`Interpreter` executes a block with the
Fortran 77 rules of :mod:`.ftypes` against a :class:`~.model.ModelView`
(:class:`ThermalModelView` for a pycanha model), calling ESATAN's library
routines through a :class:`Library`; their reports and files go to an
:class:`Output`.
"""

from __future__ import annotations

from . import ir
from .entities import ThermalModelView
from .errors import OpsError, OpsRuntimeError, OpsSyntaxError, OpsUnsupportedError
from .expressions import parse_expression
from .interpreter import Interpreter, OpsStop
from .lexer import Token, TokenKind, tokenize
from .library import CallContext, Library, Param, Routine
from .output import Output
from .parser import parse_block
from .routines import default_library
from .run import OpsRun
from .source import LogicalLine, logical_lines

__all__ = [
    "CallContext",
    "Interpreter",
    "Library",
    "LogicalLine",
    "OpsError",
    "OpsRun",
    "OpsRuntimeError",
    "OpsStop",
    "OpsSyntaxError",
    "OpsUnsupportedError",
    "Output",
    "Param",
    "Routine",
    "ThermalModelView",
    "Token",
    "TokenKind",
    "default_library",
    "ir",
    "logical_lines",
    "parse_block",
    "parse_expression",
    "tokenize",
]
