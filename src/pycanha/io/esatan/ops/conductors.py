"""Conductors by node reference: ``GETGL``, ``GETGR``, ``SETGL``, ``SETGR``.

``GETGL(CNAME, NODE1, NODE2)`` returns the linear conductor between two nodes
and ``SETGL(CNAME, NODE1, NODE2, VAL)`` sets it; ``GETGR`` and ``SETGR`` do
the same for the radiative conductor.  The nodes are given by their internal
numbers (:mod:`.nodes`: ``INTNOD(CURRENT, n)`` or the identifier ``Dn``), in
either order.  As in ESATAN-TMS, a pair with no conductor of the kind, or a
number that is not an internal node number, is not an error that stops the
block: ``GETGL`` returns the undefined value (NaN) and ``SETGL`` sets
nothing, each with a warning (ESATAN reports a failure and goes on).

The submodel designator is that of :mod:`.groups`.  Refused by name, as
the entities ``GL(n1, n2)`` and ``GR(n1, n2)`` are (:mod:`.entities`): a pair
defined more than once (pycanha holds their sum).  The sequence-number forms
(``GETGL2``...) and the other conductor kinds are not provided.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .errors import OpsRuntimeError
from .ftypes import FType
from .library import Param, Routine
from .nodes import node_places, node_table, user_number
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .ftypes import Value
    from .library import CallContext
    from .storage import CName, FArray

__all__ = ["ROUTINES"]


def _integer(arg: Ref | FArray | CName) -> int:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected an INTEGER argument")
    return int(arg.get())


def _conductor(context: CallContext, kind: str, args: Sequence[Ref | FArray | CName]) -> Ref | None:
    """The conductor the call names, or ``None`` (with a warning) when there is none."""
    numbers = node_places(node_table(context))
    model = context.model
    if model is None:  # pragma: no cover - node_table() refuses a call without a model
        raise OpsRuntimeError(f"{context.name} needs a model")
    first = user_number(numbers, _integer(args[1]))
    second = user_number(numbers, _integer(args[2]))
    if first is None or second is None:
        given = (_integer(args[1]), _integer(args[2]))
        context.warn("OPS_UNKNOWN_NODE", f"{given} are not both internal node numbers")
        return None
    try:
        found = model.lookup_applied(kind, [first, second])
    except OpsRuntimeError as error:
        if error.code != "OPS_UNKNOWN_CONDUCTOR":
            raise
        found = None
    if not isinstance(found, Ref):
        context.warn(
            "OPS_NO_CONDUCTOR",
            f"no {kind} conductor between nodes {first} and {second}",
        )
        return None
    return found


def _get(kind: str) -> Callable[..., Value]:
    def run(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
        found = _conductor(context, kind, args)
        return math.nan if found is None else float(found.get())

    return run


def _set(kind: str) -> Callable[..., None]:
    def run(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        value = args[3]
        if not isinstance(value, Ref):  # pragma: no cover - the parameter types are checked first
            raise OpsRuntimeError(f"{context.name} needs a value")
        found = _conductor(context, kind, args)
        if found is not None:
            found.set(value.get())

    return run


_N, _I, _D = Param.CNAME, FType.INTEGER, FType.DOUBLE

#: The conductor-access routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("GETGL", (_N, _I, _I), _get("GL"), result=_D, doc="Linear conductor"),
    Routine("GETGR", (_N, _I, _I), _get("GR"), result=_D, doc="Radiative conductor"),
    Routine("SETGL", (_N, _I, _I, _D), _set("GL"), doc="Set a linear conductor"),
    Routine("SETGR", (_N, _I, _I, _D), _set("GR"), doc="Set a radiative conductor"),
)
