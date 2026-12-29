"""The model's own routines: the ``$SUBROUTINES`` block.

A ``$SUBROUTINES`` block defines subroutines and functions the other blocks
call, as ESATAN-TMS's analysis files do with the routines it generates
(``QCYCLC`` interpolating the orbit's heat fluxes, ``QAVERG`` their means)::

          SUBROUTINE QCYCLC LANG = MORTRAN
          QS101 = INTCYC(TIMEM, ORBTIM, SU101, 1, PERIOD, 0.0D0)
          RETURN
          END

:func:`parse_subroutines` reads each ``SUBROUTINE name [(args)]`` or
``[type] FUNCTION name(args)`` up to its ``END``; :func:`define` adds them to
an interpreter's library, so ``CALL QCYCLC`` or ``X = TAV(A, B)`` runs them.
Arguments are passed by reference; a dummy's type is the one declared in the
routine or its implicit type, and an actual argument of another numeric type
is refused by name (or converted, by the interpreter's ``argument_mismatch``).
A function returns the value of the variable that has its name, of the type
before ``FUNCTION``, else of its declaration in the routine, else implicit.

A routine written ``LANG = FORTRAN`` is passed to the compiler untouched by
ESATAN -- its names are not the model's entities -- and is refused by name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import ir
from .errors import OpsSyntaxError, OpsUnsupportedError
from .ftypes import FType, implicit_type
from .library import Param, Routine
from .parser import parse_lines
from .source import logical_lines
from .storage import FArray, Ref, Variable

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ...diagnostics import DiagnosticCollector
    from .ftypes import Value
    from .interpreter import Interpreter
    from .library import CallContext
    from .storage import CName

__all__ = ["UserRoutine", "define", "parse_subroutines"]

_TYPES = {
    "INTEGER": FType.INTEGER,
    "REAL": FType.REAL,
    "DOUBLEPRECISION": FType.DOUBLE,
    "LOGICAL": FType.LOGICAL,
    "CHARACTER": FType.CHARACTER,
}
_HEAD_RE = re.compile(
    r"(?:(INTEGER|REAL|DOUBLE\s*PRECISION|LOGICAL|CHARACTER(?:\s*\*\s*\d+)?)\s+)?"
    r"(SUBROUTINE|FUNCTION)\s+([A-Z][A-Z0-9_]*)\s*(?:\(([^)]*)\))?\s*"
    r"(?:LANG\s*=\s*(MORTRAN|FORTRAN))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class UserRoutine:
    """One routine of the ``$SUBROUTINES`` block."""

    name: str
    params: tuple[str, ...]
    body: ir.Block
    function: bool
    result: FType | None
    """The type before ``FUNCTION``; ``None`` if the head states none."""
    fortran: bool = False
    line: int = 0
    length: int | None = None
    """The length of a string result: the 4 of ``CHARACTER*4 FUNCTION``."""

    def param_types(self) -> list[FType]:
        """Each dummy's type: as declared in the routine, or implicit."""
        declared = self._declared()
        return [declared.get(p, implicit_type(p)) for p in self.params]

    def result_type(self) -> FType | None:
        """A function's type: of its head, as declared in its body, or implicit."""
        if not self.function:
            return None
        name = self.name.upper()
        return self.result or self._declared().get(name, implicit_type(name))

    def _declared(self) -> dict[str, FType]:
        """The type of each name that the routine's own statements give one."""
        declared: dict[str, FType] = {}
        for stmt in self.body.body:
            if isinstance(stmt, ir.Declaration) and stmt.type is not None:
                for item in stmt.items:
                    declared[item.name.upper()] = _TYPES[stmt.type.replace(" ", "")]
        return declared


def parse_subroutines(
    text: str,
    *,
    first_line: int = 1,
    source: str = "",
    submodel: str = "",
    diagnostics: DiagnosticCollector | None = None,
) -> list[UserRoutine]:
    """The routines of a ``$SUBROUTINES`` block, of ``submodel`` if it is not the main model's."""
    lines = logical_lines(text, first_line=first_line, source=source)
    routines: list[UserRoutine] = []
    i = 0
    while i < len(lines):
        head = _HEAD_RE.fullmatch(lines[i].text)
        if head is None:
            msg = f"expected SUBROUTINE or FUNCTION, found {lines[i].text!r}"
            raise OpsSyntaxError(msg, line=lines[i].line, source=source)
        end = next((j for j in range(i + 1, len(lines)) if lines[j].text.upper() == "END"), None)
        if end is None:
            msg = f"{head.group(3)} has no END"
            raise OpsSyntaxError(msg, line=lines[i].line, source=source)
        kind, name = head.group(2).upper(), head.group(3).upper()
        params = tuple(p.strip().upper() for p in (head.group(4) or "").split(",") if p.strip())
        type_word, _, length = re.sub(r"\s", "", (head.group(1) or "").upper()).partition("*")
        if type_word == "CHARACTER" and not length:
            length = "1"
        body = parse_lines(
            lines[i + 1 : end],
            name=name,
            source=source,
            submodel=submodel,
            diagnostics=diagnostics,
        )
        routines.append(
            UserRoutine(
                name,
                params,
                body,
                function=kind == "FUNCTION",
                result=_TYPES.get(type_word),
                fortran=(head.group(5) or "").upper() == "FORTRAN",
                line=lines[i].line,
                length=int(length) if length else None,
            )
        )
        i = end + 1
    return routines


def define(interpreter: Interpreter, routines: Sequence[UserRoutine]) -> None:
    """Add the model's routines to ``interpreter``'s library (they take precedence)."""
    for routine in routines:
        interpreter.library.register(
            Routine(
                routine.name,
                (Param.ANY,) * len(routine.params),
                _runner(interpreter, routine),
                result=routine.result_type(),
                doc="defined in $SUBROUTINES",
            ),
            replace=True,
        )


def _runner(
    interpreter: Interpreter, routine: UserRoutine
) -> Callable[[CallContext, Sequence[Ref | FArray | CName]], Value | None]:
    types, result_type = routine.param_types(), routine.result_type()

    def run(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value | None:
        if routine.fortran:
            raise OpsUnsupportedError(
                "LANG = FORTRAN routine",
                f"{routine.name} is written in Fortran, whose names are not the model's",
            )
        bindings: dict[str, Ref | FArray] = {}
        for i, (dummy, ftype, arg) in enumerate(zip(routine.params, types, args, strict=False)):
            if isinstance(arg, Ref):
                where = f"argument {i + 1} of {routine.name}"
                bindings[dummy] = interpreter.bind_argument(arg, ftype, where, context.line)
            elif isinstance(arg, FArray):
                bindings[dummy] = arg
            else:
                raise OpsUnsupportedError(
                    "submodel designator to a model routine",
                    f"{routine.name} is passed a submodel designator",
                )
        result = None
        if result_type is not None:
            result = Variable(routine.name, result_type, routine.length)
        return interpreter.call_user(routine.body, bindings, result)

    return run
