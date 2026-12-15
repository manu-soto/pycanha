"""Sink temperatures: ``TSINK``.

``TSINK(ZLABEL1, CNAME1, ZLABEL2, CNAME2, TYPE, ZERROR)`` is the sink
temperature of the thermal item (the nodes of group ``ZLABEL1``) towards the
environment (group ``ZLABEL2``; a blank group is the rest of the model).
With ``I`` the item, ``E`` the environment, absolute temperatures
(``T + TABS``), ``STEFAN`` and ``Q = QS + QA + QE`` of the item's nodes,
each ``TYPE`` solves the manual's balance for ``Ts``:

1. black body: ``STEFAN * sum_I EPS*A * (Ti**4 - Ts**4)
   = sum_IE STEFAN*GR*(Ti**4 - Tj**4) - sum_I Q``;
2. grey body: ``sum_IE STEFAN*GR * (Ti**4 - Ts**4)`` on the left instead;
3. radiative: ``Ts**4 = sum_IE GR*Tj**4 / sum_IE GR``;
4. linear: ``Ts = sum_IE GL*Tj / sum_IE GL``.

The result is in the deck's units.  ``ZERROR`` is set to 0, or the sink
temperature is undefined (NaN, with a warning: ESATAN reports a failure and
goes on) and ``ZERROR`` says why, as ESATAN-TMS gives it: 1 a ``TYPE`` other
than 1 to 4; 2 a boundary node in the item; 3 groups that share a node (a
blank environment shares none); 4 a negative fourth power; 5 a zero
denominator of types 1 to 3 (no emissivity-area in the item for type 1, no
GR between the groups for 2 and 3, an empty group); 6 no GL between the
groups for type 4.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .errors import OpsRuntimeError
from .fluxes import DEFAULT_STEFAN, DEFAULT_TABS, control_value
from .ftypes import FType
from .groups import group_nodes
from .library import Param, Routine
from .model import Network, NodeStatus
from .nodes import node_table
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ftypes import Value
    from .library import CallContext
    from .model import ModelView
    from .storage import CName, FArray

__all__ = ["ROUTINES", "sink_temperature"]

_REASONS = {
    1: "TYPE must be 1 to 4",
    2: "a boundary node is in the thermal item",
    3: "the thermal item and the environment share nodes",
    4: "the fourth power is negative",
    5: "the radiative sum is zero",
    6: "the linear sum is zero",
}


def _scalar(arg: Ref | FArray | CName) -> Ref:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a scalar argument")
    return arg


def sink_temperature(
    view: ModelView, network: Network, item: set[int], environment: set[int], kind: int
) -> tuple[float, int]:
    """The sink temperature of ``item`` towards ``environment`` (deck units)
    and its error code (0, or 4 to 6 as :func:`TSINK <sink>` gives them)."""

    def entity(name: str, number: int) -> float:
        ref = view.lookup(f"{name}{number}")
        if not isinstance(ref, Ref):  # pragma: no cover - every node has these entities
            raise OpsRuntimeError(f"no {name} for node {number}")
        return float(ref.get())

    sigma = control_value(view, "STEFAN", DEFAULT_STEFAN)
    tabs = control_value(view, "TABS", DEFAULT_TABS)

    def absolute(number: int) -> float:
        return entity("T", number) + tabs

    pairs: list[tuple[int, int, float]] = []
    for a, b, value in network.couplings("GL" if kind == 4 else "GR"):
        if a in item and b in environment:
            pairs.append((a, b, value))
        if b in item and a in environment:
            pairs.append((b, a, value))
    weight = sum(value for _, _, value in pairs)
    if kind == 4:
        numerator = sum(value * absolute(j) for _, j, value in pairs)
        denominator, zero_code, power = weight, 6, 1
    else:
        load = sum(entity("QS", i) + entity("QA", i) + entity("QE", i) for i in item)
        exchange = sum(value * absolute(j) ** 4 for _, j, value in pairs)
        denominator, zero_code, power = weight, 5, 4
        if kind == 1:
            denominator = sum(entity("EPS", i) * entity("A", i) for i in item)
            emitted = sum(entity("EPS", i) * entity("A", i) * absolute(i) ** 4 for i in item)
            net = sum(value * (absolute(i) ** 4 - absolute(j) ** 4) for i, j, value in pairs)
            numerator = emitted - net + load / sigma
        else:
            numerator = exchange + (load / sigma if kind == 2 else 0.0)
    if denominator == 0.0:
        return math.nan, zero_code
    ratio = numerator / denominator
    if ratio < 0.0:
        return math.nan, 4
    return ratio ** (1 / power) - tabs, 0


def _tsink(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    table = node_table(context)
    model = context.model
    if not isinstance(model, Network):
        raise OpsRuntimeError(f"{context.name} needs a model view that lists its conductors")
    label1 = str(_scalar(args[0]).get())
    label2 = str(_scalar(args[2]).get())
    kind = int(_scalar(args[4]).get())
    error = _scalar(args[5])
    item = set(group_nodes(table, label1))
    environment = set(group_nodes(table, label2))
    if not label2.strip():
        environment -= item
    code = 0
    if kind not in (1, 2, 3, 4):
        code = 1
    elif isinstance(model, NodeStatus) and any(model.node_status(n) == "B" for n in item):
        code = 2
    elif item & environment:
        code = 3
    if code:
        value = math.nan
    else:
        value, code = sink_temperature(model, model, item, environment, kind)
    error.set(code)
    if code:
        context.warn("OPS_SINK_UNDEFINED", f"sink temperature undefined: {_REASONS[code]}")
    return value


_C, _I, _N = FType.CHARACTER, FType.INTEGER, Param.CNAME

#: The sink-temperature routine, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("TSINK", (_C, _N, _C, _N, _I, _I), _tsink, result=FType.DOUBLE, doc="Sink temperature"),
)
