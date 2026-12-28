"""Heat flows: ``FLUXGL``, ``FLUXGR``, ``FLUXGT`` between node groups and
``FLUXL``, ``FLUXR``, ``FLUXT`` between node bands.

``FLUXGL(ZLABEL1, CNAME1, ZLABEL2, CNAME2)`` is the heat flowing into the
first group from the second through the linear conductors,
``sum over i in the first, j in the second of GL(i, j) * (T(j) - T(i))``;
``FLUXGR`` the same through the radiative conductors,
``GR(i, j) * STEFAN * (T(j)**4 - T(i)**4)`` with absolute temperatures
(the deck's temperature plus ``TABS``); ``FLUXGT`` their sum (pycanha holds
no fluid conductors).  A blank second group gives the flow from the rest of
the model (a node in both groups adds nothing); otherwise the manual does not
allow groups that share nodes, and they are refused by name.  The groups are
those of :mod:`.groups`.  A run of ESATAN-TMS 2026 computes these sums.

``FLUXL(N1, N2, N3, N4)``, ``FLUXR`` and ``FLUXT`` (obsolescent in ESATAN,
still common in models) are the same flows into the band of nodes ``N1`` to
``N2`` from the band ``N3`` to ``N4``.  The four arguments are internal node
numbers (:mod:`.nodes`, usually written ``Dn``) and a band holds the nodes
whose internal numbers lie between its ends; as in ESATAN-TMS, a band given
from a higher to a lower number holds no node, and bands that share a node
give 0 with a warning (ESATAN reports a failure and goes on).

``STEFAN`` and ``TABS`` are read from the model's control constants; a deck
that sets neither takes ESATAN's documented defaults, 5.6686E-8 and 273.15.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .groups import group_nodes
from .library import Param, Routine
from .model import Network, NodeTable
from .network import conductors_between
from .nodes import node_name, node_places
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .ftypes import Value
    from .library import CallContext
    from .model import ModelView
    from .storage import CName, FArray

__all__ = ["DEFAULT_STEFAN", "DEFAULT_TABS", "ROUTINES", "control_value", "heat_flow"]

#: ESATAN's values of STEFAN and TABS for a deck that sets neither (user
#: manual, table of control constants).
DEFAULT_STEFAN = 5.6686e-8
DEFAULT_TABS = 273.15


def _text(arg: Ref | FArray | CName) -> str:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a CHARACTER argument")
    return str(arg.get())


def _integer(arg: Ref | FArray | CName) -> int:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected an INTEGER argument")
    return int(arg.get())


def control_value(model: ModelView, name: str, default: float) -> float:
    found = model.lookup(name)
    if not isinstance(found, Ref):
        return default
    try:
        return float(found.get())
    except OpsRuntimeError as error:
        if error.code != "OPS_UNDEFINED":
            raise
        return default


def _network(context: CallContext) -> tuple[ModelView, Network, NodeTable]:
    """The calling block's model view, as a view, a network and a node table."""
    model = context.model
    if not (isinstance(model, NodeTable) and isinstance(model, Network)):
        raise OpsUnsupportedError(
            "heat flows without a network",
            f"{context.name} needs a model view that lists its nodes and conductors",
        )
    return model, model, model


def heat_flow(
    view: ModelView, network: Network, first: set[int], second: set[int], kinds: Sequence[str]
) -> float:
    """The heat flowing into the nodes ``first`` from the nodes ``second``
    through the conductors of ``kinds`` (``"GL"``, ``"GR"``) of ``network``,
    with the temperatures, ``STEFAN`` and ``TABS`` of ``view``."""

    def temperature(number: int) -> float:
        ref = view.lookup(f"T{number}")
        if not isinstance(ref, Ref):  # pragma: no cover - every node has a T
            raise OpsRuntimeError(f"no temperature for node {number}")
        return float(ref.get())

    flows: list[float] = []
    for kind in kinds:
        i, j, value = conductors_between(network, kind, first, second)
        nodes, place = np.unique(np.concatenate([i, j]), return_inverse=True)
        t = np.array([temperature(n) for n in nodes.tolist()], dtype=np.float64)
        if kind == "GR":
            tabs = control_value(view, "TABS", DEFAULT_TABS)
            t = control_value(view, "STEFAN", DEFAULT_STEFAN) * (t + tabs) ** 4
        flows += (value * (t[place[len(i) :]] - t[place[: len(i)]])).tolist()
    return math.fsum(flows)


def _flow(kinds: tuple[str, ...]) -> Callable[..., Value]:
    def run(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
        view, network, table = _network(context)
        first = set(group_nodes(table, _text(args[0])))
        rest = _text(args[2])
        second = set(group_nodes(table, rest))
        if rest.strip() and first & second:
            # The manual allows a shared node only through ' ', the rest of
            # the model.
            raise OpsUnsupportedError(
                "overlapping node groups in a heat flow",
                f"{context.name}: the groups share nodes {_names(view, first & second)}",
            )
        return heat_flow(view, network, first, second, kinds)

    return run


def _names(view: object, numbers: set[int]) -> str:
    return ", ".join(node_name(view, number) for number in sorted(numbers))


def _band(numbers: Sequence[int], low: int, high: int) -> set[int]:
    """The nodes with internal numbers ``low`` to ``high`` (none when ``low > high``)."""
    return {numbers[i - 1] for i in range(max(low, 1), min(high, len(numbers)) + 1)}


def _band_flow(kinds: tuple[str, ...]) -> Callable[..., Value]:
    def run(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
        view, network, table = _network(context)
        numbers = node_places(table)  # An inactive node has its place, and no conductor.
        ends = [_integer(arg) for arg in args]
        first = _band(numbers, ends[0], ends[1])
        second = _band(numbers, ends[2], ends[3])
        if first & second:
            shared = _names(view, first & second)
            context.warn("OPS_OVERLAPPING_BANDS", f"the node bands share nodes {shared}: 0")
            return 0.0
        return heat_flow(view, network, first, second, kinds)

    return run


_C, _D, _I, _N = FType.CHARACTER, FType.DOUBLE, FType.INTEGER, Param.CNAME
_GL, _GR, _GT = ("GL",), ("GR",), ("GL", "GR")

#: The heat-flow routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("FLUXGL", (_C, _N, _C, _N), _flow(_GL), result=_D, doc="Linear heat flow"),
    Routine("FLUXGR", (_C, _N, _C, _N), _flow(_GR), result=_D, doc="Radiative heat flow"),
    Routine("FLUXGT", (_C, _N, _C, _N), _flow(_GT), result=_D, doc="Total heat flow"),
    Routine("FLUXL", (_I, _I, _I, _I), _band_flow(_GL), result=_D, doc="Linear flow, bands"),
    Routine("FLUXR", (_I, _I, _I, _I), _band_flow(_GR), result=_D, doc="Radiative flow, bands"),
    Routine("FLUXT", (_I, _I, _I, _I), _band_flow(_GT), result=_D, doc="Total flow, bands"),
)
