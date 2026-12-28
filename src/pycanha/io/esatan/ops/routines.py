"""The ESATAN library routines implemented so far, and ``THRMST``.

:func:`default_library` collects them: the interpolation routines of
:mod:`.interpolation`, the node-group routines of :mod:`.groups`, the heat
flows of :mod:`.fluxes`, the node status of :mod:`.status`, the internal
node numbers of :mod:`.nodes`, the conductors by node reference of
:mod:`.conductors`, the small functions of :mod:`.utilities`, the sink
temperatures of :mod:`.sink`, the nodal extremes of :mod:`.extremes`, the
listing reports of :mod:`.reports`, the files of :mod:`.files` and
:mod:`.tmd`, the thermostatic heaters of :mod:`.heaters`, and the thermostat
below.

``THRMST(T, TH, TL, STATE)`` is a thermostat: ``STATE`` becomes 1 when ``T``
is below ``TL``, 0 when it is above ``TH``, and keeps its value in between;
``TL > TH`` is an error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import (
    conductors,
    extremes,
    files,
    fluxes,
    groups,
    heaters,
    interpolation,
    nodes,
    reports,
    sink,
    status,
    tmd,
    utilities,
)
from .errors import OpsRuntimeError
from .ftypes import FType
from .interpolation import lagrange
from .library import Library, Routine
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .library import CallContext
    from .storage import CName, FArray

__all__ = ["default_library", "lagrange"]


def _scalar(arg: Ref | FArray | CName) -> Ref:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a scalar argument")
    return arg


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
    *interpolation.ROUTINES,
    *groups.ROUTINES,
    *fluxes.ROUTINES,
    *status.ROUTINES,
    *nodes.ROUTINES,
    *conductors.ROUTINES,
    *utilities.ROUTINES,
    *sink.ROUTINES,
    *extremes.ROUTINES,
    *reports.ROUTINES,
    *files.ROUTINES,
    *tmd.ROUTINES,
    *heaters.ROUTINES,
    Routine("THRMST", (_D, _D, _D, _I), _thrmst, doc="Thermostat", outputs=(3,)),
)


def default_library() -> Library:
    """A new :class:`~.library.Library` holding the routines implemented so far."""
    return Library(_ROUTINES)
