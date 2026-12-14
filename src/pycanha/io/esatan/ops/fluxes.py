"""Heat flows between node groups: ``FLUXGL``, ``FLUXGR`` and ``FLUXGT``.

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

``STEFAN`` and ``TABS`` are read from the model's control constants; a deck
that sets neither takes ESATAN's documented defaults, 5.6686E-8 and 273.15.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .groups import group_nodes
from .library import Param, Routine
from .model import Network, NodeTable
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .ftypes import Value
    from .library import CallContext
    from .model import ModelView
    from .storage import CName, FArray

__all__ = ["ROUTINES"]

#: ESATAN's values of STEFAN and TABS for a deck that sets neither (user
#: manual, table of control constants).
DEFAULT_STEFAN = 5.6686e-8
DEFAULT_TABS = 273.15


def _text(arg: Ref | FArray | CName) -> str:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a CHARACTER argument")
    return str(arg.get())


def _control(model: ModelView, name: str, default: float) -> float:
    found = model.lookup(name)
    if not isinstance(found, Ref):
        return default
    try:
        return float(found.get())
    except OpsRuntimeError as error:
        if error.code != "OPS_UNDEFINED":
            raise
        return default


def _flow(kinds: tuple[str, ...]) -> Callable[..., Value]:
    def run(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
        model = context.model
        if not (isinstance(model, NodeTable) and isinstance(model, Network)):
            raise OpsUnsupportedError(
                "heat flows without a network",
                f"{context.name} needs a model view that lists its nodes and conductors",
            )
        first = set(group_nodes(model, _text(args[0])))
        rest = _text(args[2])
        second = set(group_nodes(model, rest))
        if rest.strip() and first & second:
            # The manual allows a shared node only through ' ', the rest of
            # the model.
            raise OpsUnsupportedError(
                "overlapping node groups in a heat flow",
                f"{context.name}: the groups share nodes {sorted(first & second)}",
            )
        temperature: dict[int, float] = {}

        def t(number: int) -> float:
            if number not in temperature:
                ref = model.lookup(f"T{number}")
                if not isinstance(ref, Ref):  # pragma: no cover - every node has a T
                    raise OpsRuntimeError(f"no temperature for node {number}")
                temperature[number] = float(ref.get())
            return temperature[number]

        def linear(i: int, j: int) -> float:
            return t(j) - t(i)

        sigma = _control(model, "STEFAN", DEFAULT_STEFAN)
        tabs = _control(model, "TABS", DEFAULT_TABS)

        def radiative(i: int, j: int) -> float:
            return sigma * ((t(j) + tabs) ** 4 - (t(i) + tabs) ** 4)

        total = 0.0
        for kind in kinds:
            weight = linear if kind == "GL" else radiative
            for a, b, value in model.couplings(kind):
                if a in first and b in second:
                    total += value * weight(a, b)
                if b in first and a in second:
                    total += value * weight(b, a)
        return total

    return run


_C, _D, _N = FType.CHARACTER, FType.DOUBLE, Param.CNAME

#: The heat-flow routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("FLUXGL", (_C, _N, _C, _N), _flow(("GL",)), result=_D, doc="Linear heat flow"),
    Routine("FLUXGR", (_C, _N, _C, _N), _flow(("GR",)), result=_D, doc="Radiative heat flow"),
    Routine("FLUXGT", (_C, _N, _C, _N), _flow(("GL", "GR")), result=_D, doc="Total heat flow"),
)
