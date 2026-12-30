"""The extension point for ESATAN's library routines.

ESATAN's operations blocks call a library of several hundred routines --
solvers, interpolation, node groups, reports.  The interpreter knows none of
them by itself: it looks each ``CALL`` and each function reference it cannot
resolve otherwise up in a :class:`Library`, and an unknown name is an error,
as it is in ESATAN.

A routine is a :class:`Routine`: its name, whether it is a function (and of
which type) or a subroutine, the types of its parameters, and a Python
callable.  The callable gets a :class:`CallContext` and the actual arguments
as :class:`~.storage.Ref` objects -- Fortran passes by reference, so a routine
writes an output argument with ``args[i].set(value)`` -- or as a whole
:class:`~.storage.FArray`, or a :class:`~.storage.CName`.

The parameter types are checked before the call.  An INTEGER where a DOUBLE
PRECISION is declared, or a REAL literal such as ``12.0`` (single precision)
where the library expects double precision, is a mismatch: the compiled
program would read memory that holds another type, and ESATAN's manual warns
against it.  By default the interpreter refuses such a call by name; it can be
told to convert the value instead (``argument_mismatch="convert"``), with a
warning.  Converting gives the value the deck's author meant, not the one
ESATAN computes, which reads the REAL as a double precision number: for
``20.0``, practically zero.  So a constant zero is passed either way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from .errors import OpsRuntimeError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .ftypes import FType, Value
    from .model import ModelView
    from .output import Output
    from .storage import CName, FArray, Ref

__all__ = ["CallContext", "Library", "Param", "Routine"]


class Param(Enum):
    """What a routine parameter takes besides a scalar of a Fortran type."""

    ARRAY = "array"
    #: An array of x, y pairs, or a ``$TABLE`` of one variable.
    TABLE = "table"
    CNAME = "cname"
    ANY = "any"


@dataclass(frozen=True)
class Routine:
    """One library routine.

    ``result`` is the type a FUNCTION returns, ``None`` for a SUBROUTINE.
    ``params`` lists each parameter's type -- an :class:`~.ftypes.FType`, or
    a :class:`Param` -- and ``optional`` how many trailing ones may be left
    out.  ``run`` returns the function's value (``None`` for a subroutine).
    ``outputs`` are the places of the arguments the routine gives a value.
    """

    name: str
    params: tuple[FType | Param, ...]
    run: Callable[[CallContext, Sequence[Ref | FArray | CName]], Value | None]
    result: FType | None = None
    optional: int = 0
    doc: str = field(default="", compare=False)
    outputs: tuple[int, ...] = ()

    @property
    def is_function(self) -> bool:
        """True for a FUNCTION, false for a SUBROUTINE."""
        return self.result is not None

    def check_call(self, count: int, *, as_function: bool) -> None:
        """Raise unless the routine may be called so: its kind, and ``count`` arguments."""
        if self.is_function != as_function:
            kind = "a FUNCTION" if self.is_function else "a SUBROUTINE"
            raise OpsRuntimeError(f"{self.name} is {kind}", code="OPS_CALL")
        most = len(self.params)
        least = most - self.optional
        if not least <= count <= most:
            msg = f"{self.name} takes {least} to {most} arguments, got {count}"
            raise OpsRuntimeError(msg, code="OPS_CALL")


class Library:
    """Routines by upper-case name."""

    def __init__(self, routines: Iterable[Routine] = ()) -> None:
        self._routines: dict[str, Routine] = {}
        for routine in routines:
            self.register(routine)

    def register(self, routine: Routine, *, replace: bool = False) -> None:
        """Add ``routine``; a name already taken needs ``replace``."""
        key = routine.name.upper()
        if key in self._routines and not replace:
            msg = f"library routine {key} is already registered"
            raise ValueError(msg)
        self._routines[key] = routine

    def get(self, name: str) -> Routine | None:
        """The routine called ``name`` (any case), or ``None``."""
        return self._routines.get(name.upper())

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.upper() in self._routines

    def names(self) -> list[str]:
        """Registered names, sorted."""
        return sorted(self._routines)

    def copy(self) -> Library:
        """An independent library with the same routines."""
        return Library(self._routines.values())


@dataclass
class CallContext:
    """What a routine may use besides its arguments.

    ``model`` is the interpreter's model view (``None`` when the interpreter
    runs without a model); ``warn`` and ``note`` record a diagnostic of
    severity warning or info against the calling statement, once; ``output``
    is where reports and files go (:class:`~.output.Output`), ``None`` when
    the interpreter was given none.
    """

    name: str
    line: int
    source: str
    model: ModelView | None
    warn: Callable[[str, str], None]
    note: Callable[[str, str], None]
    output: Output | None = None
