"""ESATAN's thermostatic heaters as pycanha-core's native heaters.

``HEATER_DEFINE`` and ``HEATER_QR_DEFINE`` define a heater in the model's
:attr:`pycanha_core.tmm.ThermalMathematicalModel.heaters`.  Each evaluation
measures the sensor nodes, sets the state and overwrites the QI (QR) of the load
nodes; :mod:`.heater_states` says when, and keeps the totals that
``HEATER_STATUS`` reads and ``HEATER_RESET`` zeroes (a blank name: every heater).

Arguments as ESATAN-TMS takes them: temperatures in the deck's units (the
model's offset is added, as for every temperature of the view); a node list
selects nodes as node groups do, and the factors follow the load nodes in
ascending node number, as ESATAN-TMS 2026 applies them; ``0`` instead of the
factors array means equal shares, ``0`` instead of the load array a constant
load.  The load array is a (2, n) real array of (time or temperature, load)
pairs, read linearly (dependence 1-3) or stepwise (5-7: the value of the last
point at or below the argument); dependence 2 and 6 wrap the time into the
period, 3 and 7 read each load node's own temperature.  Each array becomes a
table of the model's parameters, ``HEATER_TABLE_<name>`` (with a number after
the name when two heaters' names differ only in characters a table's name does
not take).  An array may get its last values after the call: the heater is
defined once it has them, at the latest when a solution starts.  A table that a
running solver does not know waits for the time step to be started again.

Refused by name: a heater on a node whose QI (QR) the data blocks give by an
expression, dependence 4 and 8 (a table of time and temperature), mode
and method flags ESATAN does not define, a heater whose node lists select no
node, and a model view without native heaters (an older pycanha-core).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from itertools import chain, count
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

from pycanha.tmm import keys as node_keys

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .groups import group_nodes
from .library import Param, Routine
from .model import NodeTable
from .storage import ArraySection, FArray, Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .ftypes import Value
    from .library import CallContext
    from .storage import CName

__all__ = [
    "DEFINITIONS",
    "NODE_LISTS",
    "ROUTINES",
    "TABLE_PREFIX",
    "nodes_of",
    "power_follows_temperature",
    "read_arrays_again",
]

TABLE_PREFIX = "HEATER_TABLE_"
#: The routines that define a heater.
DEFINITIONS = frozenset({"HEATER_DEFINE", "HEATER_QR_DEFINE"})
#: Their arguments that select nodes: those measured and those heated.
NODE_LISTS = (1, 5)

_MEASURE = {1: "AVERAGE", 2: "MINIMUM", 3: "MAXIMUM"}
_TRANSIENT = {1: "ON_OFF", 2: "PROPORTIONAL"}
_STEADY = {1: "FIXED", 2: "PROPORTIONAL", 3: "SET_POINT"}
# Load dependence: (what the table reads, stepwise, cyclic).
_DEPENDENCE = {
    1: ("TIME", False, False),
    2: ("TIME", False, True),
    3: ("LOAD_TEMPERATURE", False, False),
    5: ("TIME", True, False),
    6: ("TIME", True, True),
    7: ("LOAD_TEMPERATURE", True, False),
}


def _ref(arg: Ref | FArray | CName) -> Ref:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a scalar argument")
    return arg


def _float(arg: Ref | FArray | CName) -> float:
    return float(_ref(arg).get())


def _int(arg: Ref | FArray | CName) -> int:
    return int(_ref(arg).get())


def _text(arg: Ref | FArray | CName) -> str:
    return str(_ref(arg).get())


def _view(context: CallContext) -> Any:
    model = context.model
    heaters = getattr(getattr(model, "tmm", None), "heaters", None)
    if heaters is None or not isinstance(model, NodeTable):
        raise OpsUnsupportedError(
            "thermostatic heaters without native heaters",
            f"{context.name} needs a pycanha model view on a pycanha-core with native heaters",
        )
    return model


def _flag(context: CallContext, what: str, value: int, choices: dict[int, Any]) -> Any:
    if value not in choices:
        msg = f"{context.name}: {what} {value} is not one of {sorted(choices)}"
        raise OpsRuntimeError(msg, code="OPS_HEATER")
    return choices[value]


def nodes_of(view: Any, routine: str, zlabel: str) -> list[int]:
    """The nodes a heater's list selects, all of them of the main model."""
    nodes = group_nodes(view, zlabel)
    if any(node_keys.submodel(node) != node_keys.ROOT for node in nodes):
        raise OpsUnsupportedError(
            "heater on the nodes of a submodel",
            f"{routine}: the list {zlabel!r} selects nodes of a submodel; pycanha's heaters "
            "measure and heat those of the main model",
        )
    return nodes


def _nodes(context: CallContext, view: Any, zlabel: str, what: str) -> list[int]:
    nodes = nodes_of(view, context.name, zlabel)
    if not nodes:
        msg = f"{context.name}: the {what} list {zlabel!r} selects no node"
        raise OpsRuntimeError(msg, code="OPS_HEATER")
    return nodes


def _factors(context: CallContext, arg: Ref | FArray | CName, count: int) -> list[float]:
    if isinstance(arg, FArray):
        values = [float(v) for v in arg.defined_values()]
        if len(values) < count:
            msg = f"{context.name}: {arg.name} has {len(values)} factors for {count} load nodes"
            raise OpsRuntimeError(msg, code="OPS_HEATER")
        return values[:count]
    if _float(arg) != 0.0:
        msg = f"{context.name}: the factors must be an array or 0, not {_ref(arg).get()}"
        raise OpsRuntimeError(msg, code="OPS_HEATER")
    return []


@dataclass(frozen=True)
class _Table:
    """The table of a heater's load in the model's parameters."""

    name: str
    stepwise: bool
    points: int


class _TableLater(Exception):  # noqa: N818 - control flow, not an error
    """A solver at work lets no table of the model come or go."""


def _table_name(view: Any, heater: str) -> str:
    """The name of a heater's table, no other heater's: a table's has letters, digits and _."""
    taken = {table.name for other, table in view.heater_tables.items() if other != heater}
    plain = TABLE_PREFIX + (re.sub(r"\W", "_", heater.strip()).upper() or "BLANK")
    names = chain([plain], (f"{plain}_{i}" for i in count(2)))
    return next(name for name in names if name not in taken)


def _load_table(
    context: CallContext,
    view: Any,
    name: str,
    arg: Ref | FArray | CName,
    *,
    stepwise: bool,
    x_offset: float,
) -> str:
    if not isinstance(arg, FArray) or len(arg.bounds) != 2 or arg.shape[0] != 2:
        msg = f"{context.name}: the load dependence needs a (2, n) real array"
        raise OpsRuntimeError(msg, code="OPS_HEATER")
    values = np.asarray([float(v) for v in arg.defined_values()], dtype=np.float64)
    x, loads = values[0::2] + x_offset, np.ascontiguousarray(values[1::2])
    table = pcc.tmm.LookupTable1D(
        x,
        loads,
        pcc.tmm.InterpolationMethod.NEAREST_LOWER
        if stepwise
        else pcc.tmm.InterpolationMethod.LINEAR,
        pcc.tmm.ExtrapolationMethod.CONSTANT,
    )
    parameters = view.tmm.parameters
    before = view.heater_tables.get(name)
    now = _Table(before.name if before else _table_name(view, name), stepwise, len(x))
    try:
        if now == before:  # Its values only: a solver at work lets no table go.
            parameters.set_table_x(now.name, x)
            parameters.set_table_values(now.name, loads)
            return now.name
        if view.heater_states.locked:
            raise _TableLater
        if parameters.has_table(now.name):
            parameters.remove_table(now.name)
        parameters.add_table(now.name, table)
        view.heater_tables[name] = now
    except (RuntimeError, ValueError) as exc:
        msg = f"{context.name}: the load table of heater {name!r} cannot be written: {exc}"
        raise OpsRuntimeError(msg, code="OPS_HEATER") from exc
    return now.name


@dataclass
class _Arrays:
    """The arrays a heater is defined with, their values then, and how to define it."""

    view: Any
    arrays: tuple[FArray, ...]
    define: Callable[[], None]
    values: list[list[Value | None]] | None = None
    """``None`` until the heater is defined."""

    def define_now(self) -> None:
        """Define it, or have the run stop its solver first when its table is another."""
        try:
            self.define()
        except _TableLater:
            self.view.heater_states.waiting = True
            return
        self.values = [list(array.values) for array in self.arrays]

    def complete(self) -> bool:
        return all(value is not None for array in self.arrays for value in array.values)

    def changed(self) -> bool:
        return self.values is None or any(
            array.values != values for array, values in zip(self.arrays, self.values, strict=True)
        )


def read_arrays_again(view: Any, *, solving: bool = False) -> None:
    """Define again the heaters of which a block changed the load or the factors array.

    ESATAN's heaters read their arrays at every evaluation, and keep the
    scalar arguments of the call; pycanha's keep both.  The state and the
    totals of a heater stay.  One whose arrays did not have all their values
    when it was defined is defined once they have, and at the latest when the
    model is solved (``solving``).
    """
    for heater in getattr(view, "heater_arrays", {}).values():
        if heater.changed() and (solving or heater.values is not None or heater.complete()):
            heater.define_now()


def power_follows_temperature(tmm: Any) -> bool:
    """Whether the power of some heater of the model is a function of a temperature.

    That of an on/off heater with a load that does not depend on its node's is not.
    """
    heaters = getattr(tmm, "heaters", None)
    if heaters is None:
        return False
    for name in heaters.names:
        heater = heaters.thermostat(name)
        if (
            heater is None  # PID
            or heater.transient_mode == pcc.tmm.TransientMode.PROPORTIONAL
            or heater.power_dependence == pcc.tmm.PowerDependence.LOAD_TEMPERATURE
        ):
            return True
    return False


def _model_arrays(context: CallContext, *args: Ref | FArray | CName | None) -> tuple[FArray, ...]:
    """The arrays among a heater's arguments, which ESATAN takes from the model only."""
    if any(isinstance(arg, ArraySection) for arg in args):
        raise OpsUnsupportedError(
            "a routine's own array passed to a library routine",
            f"{context.name}: ESATAN's heaters take an array of the model, named without "
            "subscripts",
        )
    return tuple(arg for arg in args if isinstance(arg, FArray))


def _load_nodes(context: CallContext, view: Any, name: str, load: str, nodes: str) -> list[int]:
    """The nodes a heater gives its power to, as QI or QR."""
    loads = _nodes(context, view, nodes, "heat-load")
    given = [node for node in loads if (load, node) in view.by_expression]
    if given:
        raise OpsUnsupportedError(
            "heater on a node whose load is an expression",
            f"{context.name}: heater {name!r} would write {load} of node "
            f"{view.node_name(given[0])}, which $NODES gives by an expression; ESATAN evaluates "
            "it after the heater, whose power is lost",
        )
    return loads


def _define(context: CallContext, args: Sequence[Ref | FArray | CName], load: str) -> None:
    view = _view(context)
    offset = float(view.temperature_offset)
    name = _text(args[0])
    heater = pcc.tmm.ThermostatHeater()
    nodes = heater.nodes
    nodes.sensors = _nodes(context, view, _text(args[1]), "temperature")
    nodes.measure = getattr(
        pcc.tmm.MeasureMethod, _flag(context, "MEASURE_METHOD", _int(args[4]), _MEASURE)
    )
    nodes.loads = _load_nodes(context, view, name, load, _text(args[5]))
    nodes.load = getattr(pcc.tmm.HeaterLoad, load)
    heater.on_temperature = _float(args[2]) + offset
    heater.off_temperature = _float(args[3]) + offset
    depend = _int(args[7])
    if depend in (4, 8):
        raise OpsUnsupportedError(
            "heater load of time and temperature",
            f"{context.name}: HL_DEPEND {depend}, a table of time and temperature, is not read",
        )
    table: Callable[..., str] | None = None
    if depend != 0:
        kind, stepwise, cyclic = _flag(context, "HL_DEPEND", depend, _DEPENDENCE)
        heater.power_dependence = getattr(pcc.tmm.PowerDependence, kind)
        x_offset = offset if kind == "LOAD_TEMPERATURE" else 0.0
        table = partial(
            _load_table, context, view, name, args[9], stepwise=stepwise, x_offset=x_offset
        )
        if cyclic:
            period = _float(args[10])
            if period <= 0.0:
                msg = f"{context.name}: a cyclic load needs a positive period, not {period}"
                raise OpsRuntimeError(msg, code="OPS_HEATER")
            heater.power_period = period
    heater.power = _float(args[8])
    heater.multiplier = _float(args[11])
    heater.transient_mode = getattr(
        pcc.tmm.TransientMode, _flag(context, "MODE_TRANSIENT", _int(args[12]), _TRANSIENT)
    )
    heater.initially_on = _flag(context, "INITIAL_STATE_TRANS", _int(args[13]), {0: False, 1: True})
    heater.steady_mode = getattr(
        pcc.tmm.SteadyMode, _flag(context, "MODE_STEADY", _int(args[14]), _STEADY)
    )
    heater.steady_fraction = _float(args[15])
    heater.steady_damping = _float(args[16])
    heater.steady_set_point = _float(args[17]) + offset

    def define() -> None:
        """Give the heater what its arrays hold now, and give it to the model."""
        nodes.factors = _factors(context, args[6], len(nodes.loads))
        heater.nodes = nodes
        if table is not None:
            heater.power_table = table()
        try:
            view.tmm.heaters.define(name, heater)
        except ValueError as exc:
            raise OpsRuntimeError(f"{context.name}: {exc}", code="OPS_HEATER") from exc

    arrays = _Arrays(view, _model_arrays(context, args[6], args[9] if depend else None), define)
    if arrays.complete():
        arrays.define_now()
    view.heater_arrays[name] = arrays
    view.heater_states.defined(name, initially_on=heater.initially_on)


def _heater_define(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    _define(context, args, "QI")


def _heater_qr_define(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    _define(context, args, "QR")


def _known(context: CallContext, view: Any, name: str) -> None:
    if name not in view.tmm.heaters and name not in view.heater_arrays:
        msg = f"{context.name}: no heater {name!r}"
        raise OpsRuntimeError(msg, code="OPS_HEATER")


def _heater_reset(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    view = _view(context)
    name = _text(args[0])
    if name.strip():
        _known(context, view, name)
    for one in [name] if name.strip() else {*view.tmm.heaters.names, *view.heater_arrays}:
        view.heater_states.reset(one)


def _heater_status(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    view = _view(context)
    name = _text(args[0])
    _known(context, view, name)
    status = view.heater_states.status(name)
    _ref(args[2]).set(status.measured - float(view.temperature_offset) if status.evaluated else 0.0)
    _ref(args[3]).set(1 if status.on else 0)
    _ref(args[4]).set(status.power)
    _ref(args[5]).set(status.switch_ons)
    _ref(args[6]).set(status.time_on)
    _ref(args[7]).set(status.duty_cycle)


_C, _D, _I, _N, _A = FType.CHARACTER, FType.DOUBLE, FType.INTEGER, Param.CNAME, Param.ANY
_DEFINE = (_C, _C, _D, _D, _I, _C, _A, _I, _D, _A, _D, _D, _I, _I, _I, _D, _D, _D)

#: The heater routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("HEATER_DEFINE", _DEFINE, _heater_define, doc="Thermostatic heater, load as QI"),
    Routine("HEATER_QR_DEFINE", _DEFINE, _heater_qr_define, doc="Thermostatic heater, load as QR"),
    Routine("HEATER_RESET", (_C, _N), _heater_reset, doc="Zero a heater's totals"),
    Routine(
        "HEATER_STATUS",
        (_C, _N, _D, _I, _D, _I, _D, _D),
        _heater_status,
        doc="A heater's status",
        outputs=(2, 3, 4, 5, 6, 7),
    ),
)
