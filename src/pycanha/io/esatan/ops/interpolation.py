"""ESATAN's interpolation routines: ``INTRP1``, ``INTERP``, ``INTCY1``, ``INTCYC``.

All four interpolate by a Lagrange polynomial of order ``N`` through
``N + 1`` consecutive points of a table with increasing ``x``, with the rules
a run of ESATAN-TMS 2026 shows (synthetic decks, values written by the
blocks; they differ from the manual in two places):

* the points are centred on the interval holding ``X``; when their count is
  odd, the extra point is the one **before** the interval; near either end
  the set shifts to stay inside the table;
* order 0 is a step: the value of the point at or before ``X``, and at the
  last point the value of the point before it;
* outside the table the nearest end value is taken, and an order outside
  ``0 .. n - 1`` is moved to the nearest valid one -- ESATAN writes no
  message for either; here they are diagnostics of severity info.

``INTRP1(X, ARRAY, N)`` takes a ``(2, n)`` real array ``x1, y1, x2, y2, ...``;
``INTERP(X, ARRX, ARRY, N)`` two one-dimensional arrays of one size.

``INTCY1(X, ARRAY, N, PERIOD, OFFSET)`` and
``INTCYC(X, ARRX, ARRY, N, PERIOD, OFFSET)`` are for data repeating with
``PERIOD``, at a point taken from ``X + OFFSET``:

* ``INTCYC`` keeps ``X + OFFSET`` when it lies in ``[0, PERIOD]`` -- at
  exactly one period it takes the table's end -- drops whole periods above
  (two periods give the start) and adds a period to the remainder below
  (``-PERIOD`` gives the end).  The bounds of ``[0, PERIOD]`` are taken with a
  relative tolerance of 1E-12, so a time that differs from a whole period in
  its last digits is not wrapped;
* ``INTCY1`` takes ``MOD(X + OFFSET, PERIOD)`` as the manual writes it: one and
  two periods both give the start.  A negative argument, not measured, is
  refused by name.

One-variable ``$TABLE`` arrays are refused until the reader provides them.
"""

from __future__ import annotations

import bisect
import itertools
import math
from typing import TYPE_CHECKING, NamedTuple

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .library import Param, Routine
from .storage import FArray, Ref

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ftypes import Value
    from .library import CallContext
    from .storage import CName

__all__ = ["ROUTINES", "cyclic_point", "lagrange"]

#: Relative tolerance of the bounds of [0, PERIOD] in INTCYC.
PERIOD_TOLERANCE = 1e-12


def lagrange(x: float, xs: Sequence[float], ys: Sequence[float], order: int) -> float:
    """Lagrange interpolation of ``order`` at ``x`` inside ``xs[0] .. xs[-1]``."""
    interval = min(max(bisect.bisect_right(xs, x) - 1, 0), len(xs) - 2)
    if order == 0:
        return ys[interval]
    count = order + 1
    start = interval - (count - 1) // 2
    start = min(max(start, 0), len(xs) - count)
    points = range(start, start + count)
    total = 0.0
    for i in points:
        term = ys[i]
        for j in points:
            if j != i:
                term *= (x - xs[j]) / (xs[i] - xs[j])
        total += term
    return total


def cyclic_point(x: float, period: float, *, keep_first_period: bool) -> float:
    """Where a cyclic routine interpolates: see the module's description."""
    tolerance = PERIOD_TOLERANCE * period
    if keep_first_period:
        if -tolerance <= x <= period + tolerance:
            return min(max(x, 0.0), period)
        remainder = math.fmod(x, period)
        return remainder + period if x < 0.0 else remainder
    return math.fmod(x, period)


class _Points(NamedTuple):
    """The x values of a table and whether they increase."""

    values: list[float]
    increasing: bool


def _points(values: list[float]) -> _Points:
    return _Points(values, not any(b <= a for a, b in itertools.pairwise(values)))


# What a table's arrays hold, read once and kept by the array until it changes
# (FArray.derived): a deck calls these routines for every load at every iteration.


def _reals(array: FArray) -> list[float]:
    return [float(v) for v in array.defined_values()]


def _abscissae(array: FArray) -> _Points:
    return _points(array.derived(_reals))


def _halves(array: FArray) -> tuple[_Points, list[float]]:
    """The x and the y values of a (2, n) table."""
    values = _reals(array)
    return _points(values[0::2]), values[1::2]


def _scalar(arg: Ref | FArray | CName) -> float:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a scalar argument")
    return float(arg.get())


def _interpolate(
    context: CallContext, x: float, points: _Points, ys: Sequence[float], order: int
) -> float:
    """The Lagrange value at ``x``, with ESATAN's order and range rules."""
    xs = points.values
    if len(xs) < 2:
        msg = f"{context.name}: a table needs two points at least"
        raise OpsRuntimeError(msg, code="OPS_INTERPOLATION")
    if not points.increasing:
        msg = f"{context.name}: the x values are not in increasing order"
        raise OpsRuntimeError(msg, code="OPS_INTERPOLATION")
    valid = min(max(order, 0), len(xs) - 1)
    if valid != order:
        context.note("OPS_INTERPOLATION_ORDER", f"order {order} taken as {valid}")
    if x < xs[0] or x > xs[-1]:
        context.note("OPS_INTERPOLATION_RANGE", f"{x} is outside {xs[0]} .. {xs[-1]}")
        return ys[0] if x < xs[0] else ys[-1]
    return lagrange(x, xs, ys, valid)


def _pairs(context: CallContext, table: Ref | FArray | CName) -> tuple[_Points, list[float]]:
    if not isinstance(table, FArray) or len(table.bounds) != 2 or table.shape[0] != 2:
        name = getattr(table, "name", "the argument")
        raise OpsUnsupportedError(
            f"{context.name} on an array that is not (2, n)",
            f"{context.name} interpolates a (2, n) real array; {name} is not one",
        )
    return table.derived(_halves)


def _columns(
    context: CallContext, arrx: Ref | FArray | CName, arry: Ref | FArray | CName
) -> tuple[_Points, list[float]]:
    if not (isinstance(arrx, FArray) and isinstance(arry, FArray)):  # pragma: no cover
        raise OpsRuntimeError(f"{context.name} takes two arrays")
    xs = arrx.derived(_abscissae)
    ys = arry.derived(_reals)
    if len(xs.values) != len(ys):
        msg = f"{context.name}: {arrx.name} has {len(xs.values)} values and {arry.name} {len(ys)}"
        raise OpsRuntimeError(msg, code="OPS_INTERPOLATION")
    return xs, ys


def _period(context: CallContext, period: float) -> float:
    if period <= 0.0:
        msg = f"{context.name}: the period must be positive, not {period}"
        raise OpsRuntimeError(msg, code="OPS_INTERPOLATION")
    return period


def _intrp1(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    xs, ys = _pairs(context, args[1])
    return _interpolate(context, _scalar(args[0]), xs, ys, int(_scalar(args[2])))


def _interp(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    xs, ys = _columns(context, args[1], args[2])
    return _interpolate(context, _scalar(args[0]), xs, ys, int(_scalar(args[3])))


def _intcy1(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    xs, ys = _pairs(context, args[1])
    shifted = _scalar(args[0]) + _scalar(args[4])
    if shifted < 0.0:
        raise OpsUnsupportedError(
            "INTCY1 of a negative argument",
            f"INTCY1 at {shifted}: what ESATAN does below 0 is not measured",
        )
    point = cyclic_point(shifted, _period(context, _scalar(args[3])), keep_first_period=False)
    return _interpolate(context, point, xs, ys, int(_scalar(args[2])))


def _intcyc(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    xs, ys = _columns(context, args[1], args[2])
    shifted = _scalar(args[0]) + _scalar(args[5])
    point = cyclic_point(shifted, _period(context, _scalar(args[4])), keep_first_period=True)
    return _interpolate(context, point, xs, ys, int(_scalar(args[3])))


_D, _I, _A = FType.DOUBLE, FType.INTEGER, Param.ARRAY

#: The interpolation routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("INTRP1", (_D, _A, _I), _intrp1, result=_D, doc="Lagrange interpolation"),
    Routine("INTERP", (_D, _A, _A, _I), _interp, result=_D, doc="Lagrange, two arrays"),
    Routine("INTCY1", (_D, _A, _I, _D, _D), _intcy1, result=_D, doc="Cyclic Lagrange"),
    Routine("INTCYC", (_D, _A, _A, _I, _D, _D), _intcyc, result=_D, doc="Cyclic, two arrays"),
)
