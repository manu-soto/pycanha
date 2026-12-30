"""The heaters of a spacecraft, and their thermostats in a thermal model."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, Final, NamedTuple, cast

import pycanha_core as pcc

from ..tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

__all__ = ["Heater", "Thermostat"]

#: What the names of the thermostats in a model, and of their tables, begin with.
PREFIX: Final = "heater_"
_MEASURES: Final = ("average", "minimum", "maximum")


@dataclass(frozen=True)
class Heater:
    """Where a heater is: the nodes its thermostat reads and those it heats.

    The thermostat reads the ``average``, the ``minimum`` or the ``maximum`` of
    ``sensors``, as ``measure`` says. ``loads`` are the nodes that take the
    power, in equal parts, or by node the part of each, in any unit: areas do.
    None may be of a submodel, which the heaters of pycanha-core do not reach.
    The name is a word of letters, digits and underscores.

    ``steady_damping``, in (0, 1], is that of
    :class:`~pycanha.tmm.ThermostatHeater`: a steady state that does not
    converge with its heaters needs a lower one, and a lower ``tolerance`` of the
    solver with it.
    """

    name: str
    _: KW_ONLY
    sensors: Sequence[int | str]
    loads: Mapping[Any, float] | Sequence[int | str]
    measure: str = "average"
    steady_damping: float = 1.0

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_]+", self.name):
            msg = f"the name of a heater is letters, digits and underscores, got {self.name!r}"
            raise ValueError(msg)
        if self.measure not in _MEASURES:
            msg = f"heater {self.name} measures {self.measure!r}; expected {', '.join(_MEASURES)}"
            raise ValueError(msg)
        if not 0.0 < self.steady_damping <= 1.0:
            msg = f"heater {self.name}: steady_damping is in (0, 1], got {self.steady_damping}"
            raise ValueError(msg)
        for listed in (self.sensors, self.loads):
            if isinstance(listed, str) or not all(isinstance(n, str | Integral) for n in listed):
                msg = f"heater {self.name}: sensors and loads are lists of nodes, got {listed!r}"
                raise TypeError(msg)
        sensors = tuple(str(node) for node in self.sensors)
        nodes = [str(node) for node in self.loads]
        given: Any = self.loads if isinstance(self.loads, Mapping) else None
        parts = [1.0] * len(nodes) if given is None else [float(part) for part in given.values()]
        for what, listed in (("sensors", sensors), ("loads", nodes)):
            if not listed or len(set(listed)) != len(listed):
                msg = f"heater {self.name}: its {what} are none, or one of them is given twice"
                raise ValueError(msg)
        if not all(math.isfinite(part) and part >= 0.0 for part in parts) or not sum(parts) > 0.0:
            msg = (
                f"heater {self.name}: the parts of the power are numbers, not negative, got {parts}"
            )
            raise ValueError(msg)
        object.__setattr__(self, "sensors", sensors)
        object.__setattr__(self, "loads", dict(zip(nodes, parts, strict=True)))


@dataclass(frozen=True)
class Thermostat:
    """The power [W] of a heater, and the temperatures [K] its thermostat works between.

    It switches on at ``on`` or below and off at ``off`` or above. A steady
    state takes the part of the power that falls linearly from all of it at
    ``on`` to none at ``off``.
    """

    power: float
    _: KW_ONLY
    on: float
    off: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.power) and self.power >= 0.0):
            msg = f"the power of a thermostat is a number, not negative, got {self.power}"
            raise ValueError(msg)
        if not (0.0 < self.on <= self.off and math.isfinite(self.off)):
            msg = f"a thermostat switches on at or below where it goes off, in kelvin: {self}"
            raise ValueError(msg)


class ModelThermostat(NamedTuple):
    """One thermostat to write into a model: a heater in the modes with the same temperatures."""

    heater: str
    #: Of the thermostat and of its table of power.
    name: str
    #: The power [W] in each of its modes.
    power: dict[str, float]
    definition: pcc.tmm.ThermostatHeater


def model_thermostats(
    tmm: pcc.tmm.ThermalMathematicalModel,
    heaters: Iterable[Heater],
    settings: Mapping[str, Mapping[str, Thermostat]],
) -> list[ModelThermostat]:
    """The thermostats for ``settings``, by mode and heater; refuses what the model would."""
    found = []
    for heater in heaters:
        # One for the modes with the same temperatures: its switch and its totals go on
        # through them.
        groups: dict[tuple[float, float], dict[str, float]] = {}
        for mode, of_mode in settings.items():
            if heater.name in of_mode:
                given = of_mode[heater.name]
                groups.setdefault((given.on, given.off), {})[mode] = float(given.power)
        if not groups:
            continue
        nodes = _nodes(tmm, heater)
        for (on, off), power in groups.items():
            name = f"{PREFIX}{heater.name}" + (f"_{next(iter(power))}" if len(groups) > 1 else "")
            definition = pcc.tmm.ThermostatHeater()
            definition.nodes = nodes
            definition.on_temperature, definition.off_temperature = on, off
            definition.power_dependence = pcc.tmm.PowerDependence.TIME
            definition.power_table = name.lower()
            definition.steady_damping = heater.steady_damping
            found.append(ModelThermostat(heater.name, name.lower(), power, definition))
    return found


def _nodes(tmm: pcc.tmm.ThermalMathematicalModel, heater: Heater) -> pcc.tmm.HeaterNodes:
    if not hasattr(pcc.tmm, "HeaterNodes"):
        msg = f"heater {heater.name} needs a pycanha-core with thermostat heaters"
        raise NotImplementedError(msg)
    loads = cast("Mapping[str, float]", heater.loads)
    nodes = pcc.tmm.HeaterNodes()
    nodes.sensors = [node_of(tmm, node, f"heater {heater.name} reads") for node in heater.sensors]
    nodes.loads = [node_of(tmm, node, f"heater {heater.name} heats") for node in loads]
    for what, listed in (("reads", nodes.sensors), ("heats", nodes.loads)):
        if len(set(listed)) != len(listed):
            msg = f"heater {heater.name} {what} a node that is given in two ways"
            raise ValueError(msg)
        inside = [n for n in listed if node_keys.submodel(n) != node_keys.ROOT]
        if inside:
            msg = (
                f"heater {heater.name} {what} {node_keys.label(tmm, inside[0])}, and the heaters "
                "of pycanha-core do not reach the nodes of a submodel"
            )
            raise ValueError(msg)
    total = sum(loads.values())
    nodes.factors = [part / total for part in loads.values()]
    nodes.measure = getattr(pcc.tmm.MeasureMethod, heater.measure.upper())
    # Not the QI, which the modes give.
    nodes.load = pcc.tmm.HeaterLoad.QR
    for node_key in nodes.loads:
        load = other_load(tmm, node_key)
        if tmm.formulas.contains(load):
            msg = (
                f"{load.string_representation()} already has a formula, "
                f"and heater {heater.name} would write it"
            )
            raise ValueError(msg)
    return nodes


def other_load(tmm: pcc.tmm.ThermalMathematicalModel, node_key: int) -> pcc.parameters.Entity:
    """The QR of a node, which the heaters write."""
    number, submodel = node_keys.split(node_key)
    return pcc.parameters.Entity.qr(tmm.network, number, submodel=submodel)


def node_of(tmm: pcc.tmm.ThermalMathematicalModel, node: int | str, use: str) -> int:
    """The key of a node, or an error that says what the ``use`` of it is."""
    try:
        node_key = node_keys.parse(tmm, str(node))
    except ValueError:
        node_key = None
    if node_key is None or not node_keys.is_node(tmm, node_key):
        msg = f"the model has no node {node}, which {use}"
        raise ValueError(msg)
    return node_key
