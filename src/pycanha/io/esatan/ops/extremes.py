"""Nodal extremes over a transient: ``STORMM``.

``STORMM(ZENT, ENTMIN, TIMMIN, ENTMAX, TIMMAX)`` compares, at every node of
the model (boundary nodes included), the entity ``ZENT`` with the user nodal
entities ``ENTMIN`` and ``ENTMAX``: a value below ``ENTMIN`` replaces it and
the solution time ``TIMEN`` goes to ``TIMMIN``; a value above ``ENTMAX``
likewise with ``TIMMAX``.  A value equal to the stored one changes nothing, so
the time of the first occurrence stays.  The four storage entities must be
user nodal entities of the view (:class:`~.entities.ThermalModelView`
``user_node_entities``) and ``ZENT`` a REAL or INTEGER nodal entity; as in
ESATAN-TMS, a call that breaks this is reported (a warning) and does nothing.
A model calls it from ``$VARIABLES2`` and ``$OUTPUTS`` after initialising
``ENTMIN`` and ``ENTMAX`` with ``SETNDR``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .errors import OpsRuntimeError
from .fluxes import control_value
from .ftypes import FType
from .library import Routine
from .nodes import node_table
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .library import CallContext
    from .model import ModelView
    from .storage import CName, FArray

__all__ = ["ROUTINES"]


def _text(arg: Ref | FArray | CName) -> str:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a CHARACTER argument")
    return str(arg.get()).strip()


def _place(model: ModelView, name: str) -> Ref:
    found = model.lookup(name)
    if not isinstance(found, Ref):  # pragma: no cover - the entities are checked first
        raise OpsRuntimeError(f"STORMM: no entity {name}")
    return found


def _stormm(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    table = node_table(context)
    model = context.model
    if model is None:  # pragma: no cover - node_table() refuses a call without a model
        raise OpsRuntimeError("STORMM needs a model")
    names = [_text(arg) for arg in args]
    user_entity = getattr(model, "user_entity", None)
    stores = [user_entity(name) if user_entity is not None else None for name in names[1:]]
    if any(store is None for store in stores):
        context.warn(
            "OPS_INVALID_ENTITY",
            f"arguments 2 to 5 must be user nodal entities, not {names[1:]}: nothing stored",
        )
        return
    numbers = table.node_numbers()
    if not numbers:
        return
    probe = model.lookup(f"{names[0]}{numbers[0]}")
    if not isinstance(probe, Ref) or probe.ftype not in (FType.DOUBLE, FType.INTEGER):
        context.warn(
            "OPS_INVALID_ENTITY",
            f"{names[0]!r} is not a REAL or INTEGER nodal entity: nothing stored",
        )
        return
    time = control_value(model, "TIMEN", 0.0)
    low, low_time, high, high_time = (str(store) for store in stores)
    for number in numbers:
        value, minimum, at_minimum, maximum, at_maximum = (
            _place(model, f"{name}{number}") for name in (names[0], low, low_time, high, high_time)
        )
        current = float(value.get())
        if current < float(minimum.get()):
            minimum.set(current)
            at_minimum.set(time)
        if current > float(maximum.get()):
            maximum.set(current)
            at_maximum.set(time)


_C = FType.CHARACTER

#: The extremes routine, for :func:`~.routines.default_library`.
ROUTINES = (Routine("STORMM", (_C, _C, _C, _C, _C), _stormm, doc="Store nodal min / max"),)
