"""Fortran 77's functions, and the time, in the expressions of an ESATAN analysis file.

ESATAN-TMS compiles the expressions of ``$NODES`` and ``$CONDUCTORS`` as
Fortran, so they may call its intrinsic functions, whose names it takes in
capitals only: ``GL(1, 2) = MAX(K * T1, 0.5);``. They may read ``TIMEM`` too,
the time at which the solution evaluates them.

:func:`for_the_core` writes such an expression for the formulas of
pycanha-core, which name the functions in small letters and the model's time
``time``. :func:`value` computes a call whose arguments are known.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = ["NAMES", "FunctionError", "for_the_core", "result_kind", "value"]


class FunctionError(ValueError):
    """An expression reads what a formula of the core cannot hold."""


def _same(name: str) -> Callable[[Sequence[str]], str]:
    return lambda args: f"{name}({', '.join(args)})"


def _remainder(args: Sequence[str]) -> str:
    value, period = args
    return f"(({value}) - ({period}) * truncate(({value}) / ({period})))"


def _templates() -> dict[str, tuple[int | None, Callable[[Sequence[str]], str]]]:
    """Name -> (number of arguments, None for two or more; the call for the core)."""
    found: dict[str, tuple[int | None, Callable[[Sequence[str]], str]]] = {}
    for name in ("SQRT", "EXP", "SIN", "COS", "TAN", "ASIN", "ACOS", "ATAN", "SINH", "COSH"):
        found[name] = found[f"D{name}"] = (1, _same(name.lower()))
    found["TANH"] = found["DTANH"] = (1, _same("tanh"))
    found["ATAN2"] = found["DATAN2"] = (2, _same("atan2"))
    found["ABS"] = found["DABS"] = (1, _same("abs"))
    for name in ("LOG", "ALOG", "DLOG"):
        found[name] = (1, _same("log"))
    for name in ("LOG10", "ALOG10", "DLOG10"):
        found[name] = (1, lambda args: f"(log({args[0]}) / {math.log(10.0)!r})")
    for name in ("MAX", "AMAX1", "DMAX1"):
        found[name] = (None, _same("max"))
    for name in ("MIN", "AMIN1", "DMIN1"):
        found[name] = (None, _same("min"))
    for name in ("MOD", "AMOD", "DMOD"):
        found[name] = (2, _remainder)
    for name in ("DIM", "DDIM"):
        found[name] = (2, lambda args: f"max(({args[0]}) - ({args[1]}), 0.0)")
    for name in ("FLOAT", "REAL", "DBLE", "SNGL"):
        found[name] = (1, lambda args: f"({args[0]})")
    return found


_FOR_THE_CORE: Final = _templates()
#: The functions that :func:`value` computes.
NAMES: Final[frozenset[str]] = frozenset(_FOR_THE_CORE) | {
    *("INT", "IFIX", "IDINT", "NINT", "IDNINT", "AINT", "DINT", "ANINT", "DNINT"),
    *("SIGN", "DSIGN", "ISIGN", "IABS", "IDIM", "MAX0", "MIN0"),
}
#: The ones whose value has a type of its own, whatever that of their arguments.
_KINDS: Final[dict[str, str]] = {
    **{name: "R8" for name in NAMES if name[0] == "D" and name != "DIM"},
    **dict.fromkeys(("REAL", "FLOAT", "SNGL", "ALOG", "ALOG10", "AMAX1", "AMIN1", "AMOD"), "R4"),
    **dict.fromkeys(("INT", "IFIX", "IDINT", "NINT", "IDNINT", "ISIGN", "IABS", "IDIM"), "I"),
    **dict.fromkeys(("MAX0", "MIN0"), "I"),
}
_PIECE_RE: Final = re.compile(r"(?<![\w.:])(?P<name>[A-Z][A-Z0-9]*)\s*\(|\(|\)|,")
_TIME_RE: Final = re.compile(r"(?<![\w.:])TIMEM(?![\w:]|\s*\()")
_STEP_RE: Final = re.compile(r"(?<![\w.:])TIMEO(?![\w:]|\s*\()")


def result_kind(name: str) -> str | None:
    """The type of what the function gives, ``I``, ``R4`` or ``R8``; None: that of its arguments."""
    return _KINDS.get(name)


def for_the_core(expr: str) -> str:
    """``expr`` with the functions it calls, and TIMEM, as the core's formulas name them.

    What has no counterpart there stays as it is written, and the formula is
    refused by that name: the functions that give an integer (``INT``,
    ``NINT``), whose quotients would truncate, and ``SIGN``.  Raises
    :class:`FunctionError` for ``TIMEO``, which has a value in ``$CONTROL``, the
    start time, and is the start of each step while the solution runs.
    """
    if _STEP_RE.search(expr):
        msg = "TIMEO is the start of each time step, which a formula cannot read"
        raise FunctionError(msg)
    expr = _TIME_RE.sub("time", expr)
    if not any(match.group("name") in _FOR_THE_CORE for match in _PIECE_RE.finditer(expr)):
        return expr
    out: list[str] = []
    # Of each open parenthesis: the function, the place in `out` where its
    # arguments start and those of the commas between them.
    under_way: list[tuple[str, int, list[int]]] = []
    position = 0
    for match in _PIECE_RE.finditer(expr):
        out.append(expr[position : match.start()])
        position = match.end()
        piece = match.group(0)
        if piece == "," and under_way:
            under_way[-1][2].append(len(out))
        if piece != ")" or not under_way:
            out.append(piece)
            if piece.endswith("("):
                under_way.append((match.group("name") or "", len(out), []))
            continue
        name, start, commas = under_way.pop()
        starts, ends = [start, *(comma + 1 for comma in commas)], [*commas, len(out)]
        args = ["".join(out[first:last]).strip() for first, last in zip(starts, ends, strict=True)]
        count, write = _FOR_THE_CORE.get(name, (0, _same(name)))
        if name in _FOR_THE_CORE and (len(args) == count if count is not None else len(args) > 1):
            out[start - 1 :] = [write(args)]
        else:
            out.append(piece)
    out.append(expr[position:])
    return "".join(out)


def value(name: str, args: Sequence[object]) -> object:
    """The value of a call, with the types of the operations blocks.

    An argument is an ``int`` (INTEGER), a ``numpy.float32`` (REAL) or a
    ``float`` (DOUBLE PRECISION), and so is the value. Raises ``ValueError``
    for arguments that Fortran refuses.
    """
    # The package of the operations blocks, which few files of data need.
    from .ops.errors import OpsRuntimeError  # noqa: PLC0415
    from .ops.fortran_intrinsics import call_intrinsic  # noqa: PLC0415

    try:
        return call_intrinsic(name, args)  # type: ignore[arg-type]
    except OpsRuntimeError as exc:
        raise ValueError(str(exc)) from exc
