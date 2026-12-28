"""ESATAN's thermostatic heaters as pycanha-core's native heaters.

``HEATER_DEFINE`` and ``HEATER_QR_DEFINE`` define a heater in the model's
:attr:`pycanha_core.tmm.ThermalMathematicalModel.heaters`; from then on the
solvers evaluate it themselves, with no callback of an operations block, as
ESATAN's generated calls at the start of ``$VARIABLES1`` and ``$VARIABLES2``
do: each evaluation measures the sensor nodes, sets the state and overwrites
the QI (QR) of the load nodes, and each time step's end adds the step to the
heater's totals.  ``HEATER_STATUS`` reads them, ``HEATER_RESET`` zeroes the
totals (a blank name: every heater).

Arguments as ESATAN-TMS takes them: temperatures in the deck's units (the
model's offset is added, as for every temperature of the view); a node list
selects nodes as node groups do, and the factors follow the load nodes in
ascending node number, as ESATAN-TMS 2026 applies them; ``0`` instead of the
factors array means equal shares, ``0`` instead of the load array a constant
load.  The load array is a (2, n) real array of (time or temperature, load)
pairs, read linearly (dependence 1-3) or stepwise (5-7: the value of the last
point at or below the argument); dependence 2 and 6 wrap the time into the
period, 3 and 7 read each load node's own temperature.  Each array becomes a
table of the model's parameters, ``HEATER_TABLE_<name>``.

Refused by name: dependence 4 and 8 (a table of time and temperature), mode
and method flags ESATAN does not define, a heater whose node lists select no
node, and a model view without native heaters (an older pycanha-core).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .groups import group_nodes
from .library import Param, Routine
from .model import NodeTable
from .storage import FArray, Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .ftypes import Value
    from .library import CallContext
    from .storage import CName

__all__ = ["ROUTINES", "TABLE_PREFIX", "power_follows_temperature", "read_arrays_again"]

TABLE_PREFIX = "HEATER_TABLE_"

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


def _nodes(context: CallContext, view: Any, zlabel: str, what: str) -> list[int]:
    nodes = group_nodes(view, zlabel)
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


def _table_name(name: str) -> str:
    return TABLE_PREFIX + (re.sub(r"\W", "_", name.strip()).upper() or "BLANK")


def _load_table(
    context: CallContext,
    view: Any,
    name: str,
    arg: Ref | FArray | CName,
    *,
    stepwise: bool,
    x_offset: float,
    again: bool = False,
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
    table_name = _table_name(name)
    try:
        if again:  # Its values: a solver at work lets no table go.
            parameters.set_table_x(table_name, x)
            parameters.set_table_values(table_name, loads)
            return table_name
        if parameters.has_table(table_name):
            parameters.remove_table(table_name)
        parameters.add_table(table_name, table)
    except (RuntimeError, ValueError) as exc:
        msg = f"{context.name}: the load table of heater {name!r} cannot be written: {exc}"
        raise OpsRuntimeError(msg, code="OPS_HEATER") from exc
    return table_name


@dataclass
class _Arrays:
    """The arrays a heater was defined with, their values then, and how to define it again."""

    arrays: tuple[FArray, ...]
    define: Callable[..., None]
    values: list[list[Value | None]] = field(init=False)

    def __post_init__(self) -> None:
        self.keep()

    def keep(self) -> None:
        self.values = [list(array.values) for array in self.arrays]

    def changed(self) -> bool:
        pairs = zip(self.arrays, self.values, strict=True)
        return any(array.values != values for array, values in pairs)


def read_arrays_again(view: Any) -> None:
    """Define again the heaters of which a block changed the load or the factors array.

    ESATAN's heaters read their arrays at every evaluation, and keep the
    scalar arguments of the call; pycanha's keep both.  The state and the
    totals of a heater stay.
    """
    for heater in getattr(view, "heater_arrays", {}).values():
        if heater.changed():
            heater.define(again=True)
            heater.keep()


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
    nodes.loads = _nodes(context, view, _text(args[5]), "heat-load")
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

    def define(*, again: bool = False) -> None:
        """Give the heater what its arrays hold now, and give it to the model."""
        nodes.factors = _factors(context, args[6], len(nodes.loads))
        heater.nodes = nodes
        if table is not None:
            heater.power_table = table(again=again)
        try:
            view.tmm.heaters.define(name, heater)
        except ValueError as exc:
            raise OpsRuntimeError(f"{context.name}: {exc}", code="OPS_HEATER") from exc

    define()
    read = (args[6], args[9] if table is not None else None)
    arrays = tuple(arg for arg in read if isinstance(arg, FArray))
    view.heater_arrays[name] = _Arrays(arrays, define)


def _heater_define(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    _define(context, args, "QI")


def _heater_qr_define(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    _define(context, args, "QR")


def _known(context: CallContext, view: Any, name: str) -> None:
    if name not in view.tmm.heaters:
        msg = f"{context.name}: no heater {name!r}"
        raise OpsRuntimeError(msg, code="OPS_HEATER")


def _time(view: Any) -> float:
    control = getattr(view, "control", {}) or {}
    return float(control.get("TIMEN", view.tmm.time))


def _heater_reset(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    view = _view(context)
    name = _text(args[0])
    if not name.strip():
        view.tmm.heaters.reset_all(_time(view))
        return
    _known(context, view, name)
    view.tmm.heaters.reset(name, _time(view))


def _heater_status(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    view = _view(context)
    name = _text(args[0])
    _known(context, view, name)
    status = view.tmm.heaters.status(name)
    measured = (
        status.measured_temperature - float(view.temperature_offset) if status.evaluated else 0.0
    )
    _ref(args[2]).set(measured)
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
        "HEATER_STATUS", (_C, _N, _D, _I, _D, _I, _D, _D), _heater_status, doc="A heater's status"
    ),
)
