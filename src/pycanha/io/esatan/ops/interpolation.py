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

Of one table too, an array ``(2, n)`` or a ``$TABLE`` of one variable:

* ``NODFN1(T, A, N)`` is ``INTRP1(T, A, N)``, and ``CNDFN1(T1, T2, A, N)`` its value
  at the mean of the two temperatures;
* ``INTGL1(X1, X2, A)`` is the integral from ``X1`` to ``X2`` of the line through
  the points, level beyond them, negative when ``X2`` is below ``X1``;
* ``CNDFN3(T1, T2, A)`` is the mean of that line between the temperatures, its
  value when they are the same.
"""

from __future__ import annotations

import bisect
import itertools
import math
import operator
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .library import Param, Routine
from .storage import FArray, Ref

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from .ftypes import Value
    from .library import CallContext
    from .storage import CName

__all__ = ["ON_TABLES", "ROUTINES", "Tables", "cyclic_point", "lagrange"]

#: Relative tolerance of the bounds of [0, PERIOD] in INTCYC.
PERIOD_TOLERANCE = 1e-12


def lagrange(x: float, xs: Sequence[float], ys: Sequence[float], order: int) -> float:
    """Lagrange interpolation of ``order`` at ``x`` inside ``xs[0] .. xs[-1]``.

    With rows of numbers for ``ys`` (:class:`Tables`), the row of their values.
    """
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
                # Not in place: ys[i] may be a row of the tables.
                term = term * ((x - xs[j]) / (xs[i] - xs[j]))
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


class Tables(FArray):
    """The ``ARRY`` of several calls that differ in nothing else, passed as one.

    ``INTERP`` and ``INTCYC`` give for it the value of each table, in order.
    """

    def __init__(self, arrays: Sequence[FArray]) -> None:
        first = arrays[0]
        super().__init__(first.name, first.ftype, first.bounds)
        self.arrays = arrays
        self.values = []  # They are those of the arrays.
        self._read: list[list[float]] = []
        self._rows: NDArray[np.float64] = np.empty((0, 0))

    def rows(self) -> NDArray[np.float64]:
        """The values: a row for each point, a column for each table (all of the same size)."""
        read = [array.derived(_reals) for array in self.arrays]
        # An array gives the same list until one of its elements is set.
        if not self._read or not all(map(operator.is_, read, self._read)):
            self._read, self._rows = read, np.ascontiguousarray(np.array(read).T)
        return self._rows


def _scalar(arg: Ref | FArray | CName) -> float:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a scalar argument")
    return float(arg.get())


def _interpolate(
    context: CallContext, x: float, points: _Points, ys: Sequence[float], order: int
) -> float:
    """The Lagrange value at ``x``, with ESATAN's order and range rules."""
    xs = _checked(context, points)
    valid = min(max(order, 0), len(xs) - 1)
    if valid != order:
        context.note("OPS_INTERPOLATION_ORDER", f"order {order} taken as {valid}")
    if x < xs[0] or x > xs[-1]:
        context.note("OPS_INTERPOLATION_RANGE", f"{x} is outside {xs[0]} .. {xs[-1]}")
        return ys[0] if x < xs[0] else ys[-1]
    return lagrange(x, xs, ys, valid)


def _checked(context: CallContext, points: _Points) -> list[float]:
    """The x values of a table, two of them at least and increasing."""
    if len(points.values) < 2:
        msg = f"{context.name}: a table needs two points at least"
        raise OpsRuntimeError(msg, code="OPS_INTERPOLATION")
    if not points.increasing:
        msg = f"{context.name}: the x values are not in increasing order"
        raise OpsRuntimeError(msg, code="OPS_INTERPOLATION")
    return points.values


def _line_integral(xs: Sequence[float], ys: Sequence[float], low: float, high: float) -> float:
    """Of the line through the points, level beyond them, from ``low`` up to ``high``."""
    inside = range(bisect.bisect_right(xs, low), bisect.bisect_left(xs, high))
    at = [low, *(xs[i] for i in inside), high]
    values = [_on_line(xs, ys, low), *(ys[i] for i in inside), _on_line(xs, ys, high)]
    return sum(
        0.5 * (x2 - x1) * (y1 + y2)
        for (x1, x2), (y1, y2) in zip(
            itertools.pairwise(at), itertools.pairwise(values), strict=True
        )
    )


def _on_line(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    return lagrange(x, xs, ys, 1) if xs[0] < x < xs[-1] else ys[0] if x <= xs[0] else ys[-1]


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
) -> tuple[_Points, Sequence[float]]:
    if not (isinstance(arrx, FArray) and isinstance(arry, FArray)):  # pragma: no cover
        raise OpsRuntimeError(f"{context.name} takes two arrays")
    xs = arrx.derived(_abscissae)
    ys = cast("Sequence[float]", arry.rows()) if isinstance(arry, Tables) else arry.derived(_reals)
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


def _cndfn1(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    xs, ys = _pairs(context, args[2])
    mean = 0.5 * (_scalar(args[0]) + _scalar(args[1]))
    return _interpolate(context, mean, xs, ys, int(_scalar(args[3])))


def _intgl1(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    points, ys = _pairs(context, args[2])
    start, end = _scalar(args[0]), _scalar(args[1])
    total = _line_integral(_checked(context, points), ys, min(start, end), max(start, end))
    return total if start <= end else -total


def _cndfn3(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    points, ys = _pairs(context, args[2])
    xs = _checked(context, points)
    low, high = sorted((_scalar(args[0]), _scalar(args[1])))
    if low == high:
        return _on_line(xs, ys, low)
    return _line_integral(xs, ys, low, high) / (high - low)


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


_D, _I, _A, _T = FType.DOUBLE, FType.INTEGER, Param.ARRAY, Param.TABLE

#: The interpolation routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("INTRP1", (_D, _T, _I), _intrp1, result=_D, doc="Lagrange interpolation"),
    Routine("NODFN1", (_D, _T, _I), _intrp1, result=_D, doc="Lagrange, at a temperature"),
    Routine("CNDFN1", (_D, _D, _T, _I), _cndfn1, result=_D, doc="Lagrange, at the mean of two"),
    Routine("CNDFN3", (_D, _D, _T), _cndfn3, result=_D, doc="Mean between two temperatures"),
    Routine("INTGL1", (_D, _D, _T), _intgl1, result=_D, doc="Integral of a table"),
    Routine("INTERP", (_D, _A, _A, _I), _interp, result=_D, doc="Lagrange, two arrays"),
    Routine("INTCY1", (_D, _A, _I, _D, _D), _intcy1, result=_D, doc="Cyclic Lagrange"),
    Routine("INTCYC", (_D, _A, _A, _I, _D, _D), _intcyc, result=_D, doc="Cyclic, two arrays"),
)

#: Those that take :class:`Tables` for their third argument, ``ARRY``.
ON_TABLES = tuple(routine for routine in ROUTINES if routine.name in ("INTERP", "INTCYC"))
