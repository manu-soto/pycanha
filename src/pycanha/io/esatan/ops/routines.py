"""The first ESATAN library routines: ``INTRP1`` and ``THRMST``.

``INTRP1(X, ARRAY, N)`` interpolates a ``(2, n)`` real array, stored as
pairs ``x1, y1, x2, y2, ...`` with increasing ``x``, by a Lagrange polynomial
of order ``N`` through ``N + 1`` consecutive points, with the rules a run of
ESATAN-TMS 2026 shows (synthetic decks, values written by the blocks; they
differ from the manual in two places):

* the points are centred on the interval holding ``X``; when their count is
  odd, the extra point is the one **before** the interval; near either end
  the set shifts to stay inside the table;
* order 0 is a step: the value of the point at or before ``X``, and at the
  last point the value of the point before it;
* outside the table the nearest end value is taken, and an order outside
  ``0 .. n - 1`` is moved to the nearest valid one -- ESATAN writes no
  message for either; here they are diagnostics of severity info.

A one-variable ``$TABLE`` array is refused until the reader provides one.

``THRMST(T, TH, TL, STATE)`` is a thermostat: ``STATE`` becomes 1 when ``T``
is below ``TL``, 0 when it is above ``TH``, and keeps its value in between;
``TL > TH`` is an error.
"""

from __future__ import annotations

import bisect
import itertools
from typing import TYPE_CHECKING

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .library import Library, Param, Routine
from .storage import FArray, Ref

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ftypes import Value
    from .library import CallContext
    from .storage import CName

__all__ = ["default_library", "lagrange"]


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


def _scalar(arg: Ref | FArray | CName) -> Ref:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a scalar argument")
    return arg


def _intrp1(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    x = float(_scalar(args[0]).get())
    table = args[1]
    order = int(_scalar(args[2]).get())
    if not isinstance(table, FArray) or len(table.bounds) != 2 or table.shape[0] != 2:
        name = getattr(table, "name", "the argument")
        raise OpsUnsupportedError(
            "INTRP1 on an array that is not (2, n)",
            f"INTRP1 interpolates a (2, n) real array; {name} is not one",
        )
    values = [float(v) for v in table.defined_values()]
    xs, ys = values[0::2], values[1::2]
    if len(xs) < 2:
        msg = f"INTRP1: {table.name} needs two points at least"
        raise OpsRuntimeError(msg, code="OPS_INTERPOLATION")
    if any(b <= a for a, b in itertools.pairwise(xs)):
        msg = f"the x values of {table.name} are not in increasing order"
        raise OpsRuntimeError(msg, code="OPS_INTERPOLATION")
    valid = min(max(order, 0), len(xs) - 1)
    if valid != order:
        context.note("OPS_INTERPOLATION_ORDER", f"order {order} taken as {valid}")
    if x < xs[0] or x > xs[-1]:
        context.note("OPS_INTERPOLATION_RANGE", f"{x} is outside {xs[0]} .. {xs[-1]}")
        return ys[0] if x < xs[0] else ys[-1]
    return lagrange(x, xs, ys, valid)


def _thrmst(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    del context
    t, high, low = (float(_scalar(arg).get()) for arg in args[:3])
    state = _scalar(args[3])
    if low > high:
        msg = f"THRMST: the low limit {low} is above the high limit {high}"
        raise OpsRuntimeError(msg, code="OPS_THERMOSTAT")
    if t < low:
        state.set(1)
    elif t > high:
        state.set(0)


_D, _I = FType.DOUBLE, FType.INTEGER

_ROUTINES = (
    Routine("INTRP1", (_D, Param.ARRAY, _I), _intrp1, result=_D, doc="Lagrange interpolation"),
    Routine("THRMST", (_D, _D, _D, _I), _thrmst, doc="Thermostat"),
)


def default_library() -> Library:
    """A new :class:`~.library.Library` holding the routines implemented so far."""
    return Library(_ROUTINES)
