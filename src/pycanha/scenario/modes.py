"""The operating modes of a spacecraft, and their dissipations in a thermal model."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pycanha_core as pcc

from .. import log
from ..orbit.eclipse import _EVENT_NAMES
from ..tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["EVENTS", "POWER_FACTOR", "ModeChange", "ModeTables", "OperatingMode", "remove_modes"]

#: The parameter that scales the dissipation of every mode.
POWER_FACTOR: Final = "modes_power_factor"
#: The parameter that keeps the names of the tables written, and what each begins with.
_WRITTEN: Final = "modes_written"
_PREFIX: Final = "mode_"
#: The kinds of event of a time line.
EVENTS: Final = tuple(kind for pair in _EVENT_NAMES.values() for kind in pair)


@dataclass(frozen=True)
class OperatingMode:
    """What each node dissipates while the mode is on; a node left out, nothing.

    ``power`` gives, by node (``12``, or ``"panel:5"`` for a node of a
    submodel), a number [W] or a formula of the model's parameters
    (``"p_radio / 2"``). The name is a word of letters, digits and underscores.
    """

    name: str
    power: Mapping[Any, float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_]+", self.name):
            msg = f"the name of a mode is letters, digits and underscores, got {self.name!r}"
            raise ValueError(msg)
        checked: dict[str, float | str] = {}
        for node, given in self.power.items():
            power = given if isinstance(given, str) else float(given)
            if isinstance(power, float) and not math.isfinite(power):
                msg = f"mode {self.name}: the power of node {node} is {power}"
                raise ValueError(msg)
            checked[str(node)] = power
        if len(checked) != len(self.power):
            msg = f"mode {self.name}: a node is given twice, as a number and as text"
            raise ValueError(msg)
        object.__setattr__(self, "power", checked)

    @property
    def table(self) -> str:
        """The table of the model that is 1 while the mode is on: ``mode_<name>``."""
        return _PREFIX + self.name.lower()


@dataclass(frozen=True)
class ModeChange:
    """A change to ``mode``, at a time or at every eclipse of the time line.

    Give ``time`` [s, on the mission clock] or ``event``, one of the kinds of
    :class:`~pycanha.orbit.Event`: ``eclipse_entry`` and ``eclipse_exit``, or
    with the penumbra model ``penumbra_entry``, ``umbra_entry``, ``umbra_exit``
    and ``penumbra_exit``. ``delay`` [s] counts from the event; a negative one
    anticipates it.
    """

    mode: str
    time: float | None = field(default=None, kw_only=True)
    event: str | None = field(default=None, kw_only=True)
    delay: float = field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        if (self.time is None) == (self.event is None):
            msg = f"the change to {self.mode} needs a time or an event, one of the two"
            raise ValueError(msg)
        if self.event is not None and self.event not in EVENTS:
            msg = f"unknown event {self.event!r}; expected one of {', '.join(EVENTS)}"
            raise ValueError(msg)
        if self.time is not None and self.delay != 0.0:
            msg = f"the change to {self.mode}: a delay counts from an event, not from a time"
            raise ValueError(msg)
        if not math.isfinite(self.delay) or not math.isfinite(self.time or 0.0):
            msg = f"the change to {self.mode} needs finite times"
            raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class ModeTables:
    """What :meth:`Scenario.write` did to a model.

    ``schedule`` is :meth:`Scenario.schedule`. ``nodes`` counts the nodes with a
    dissipation. ``removed`` are the tables of an earlier write that this one
    has not, and ``replaced`` the loads [W] that nodes held from elsewhere,
    which the modes now give.
    """

    schedule: tuple[tuple[float, str], ...]
    nodes: int
    removed: tuple[str, ...] = ()
    replaced: tuple[tuple[str, float], ...] = ()


def write_modes(
    model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel,
    modes: Sequence[OperatingMode],
    schedule: tuple[tuple[float, str], ...],
    end: float,
    *,
    periodic: bool,
) -> ModeTables:
    """Write ``modes`` into ``model``, each on from its times of ``schedule`` until the next one.

    See :meth:`Scenario.write`.
    """
    tmm = model.tmm if isinstance(model, pcc.tmm.ThermalModel) else model
    params, formulas = tmm.parameters, tmm.formulas
    targets = _targets(tmm, modes)
    old, driven = _written(tmm), _driven(tmm)
    taken = [m.table for m in modes if params.contains(m.table) or params.has_table(m.table)]
    taken = [name for name in taken if name not in old]
    if taken:
        msg = f"the model already has {', '.join(taken)}, which is no table of a mode"
        raise ValueError(msg)
    if params.contains(POWER_FACTOR) and not (
        isinstance(params.get_parameter(POWER_FACTOR), float) and not params.has_table(POWER_FACTOR)
    ):
        msg = f"the parameter {POWER_FACTOR} must hold a number with decimals, such as 1.0"
        raise ValueError(msg)
    others = {n: target for n, (target, _) in targets.items() if n not in driven}
    user = [name for name, target in others.items() if formulas.contains(target)]
    if user:
        msg = f"{', '.join(user[:5])} already has a formula, which the modes would replace"
        raise ValueError(msg)
    held = {name: float(target.get_value()) for name, target in others.items()}

    _clear(tmm)
    beyond = pcc.tmm.ExtrapolationMethod
    x = np.array([*(time for time, _ in schedule), end])
    for mode in modes:
        on = [float(name == mode.name) for _, name in schedule]
        table = pcc.tmm.LookupTable1D(
            x,
            np.array([*on, on[0] if periodic else on[-1]]),
            pcc.tmm.InterpolationMethod.STEP,
            beyond.PERIODIC if periodic else beyond.CONSTANT,
        )
        params.add_table(mode.table, table)
    if modes:
        params.add_parameter(_WRITTEN, " ".join(mode.table for mode in modes))
    if targets and not params.contains(POWER_FACTOR):
        params.add_parameter(POWER_FACTOR, 1.0)
    for target, expression in targets.values():
        formulas.add_formula(target, expression)

    replaced = tuple((name, load) for name, load in held.items() if load != 0.0)
    if replaced:
        log.warning(
            f"the operating modes give the load of {len(replaced)} node(s) that held another, "
            f"first {replaced[0][0]} = {replaced[0][1]:g} W"
        )
    now = {mode.table for mode in modes}
    return ModeTables(
        schedule=schedule,
        nodes=len(targets),
        removed=tuple(name for name in old if name not in now),
        replaced=replaced,
    )


def remove_modes(model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel) -> int:
    """Remove what :meth:`Scenario.write` put into a model and zero the loads it drove.

    ``modes_power_factor`` stays when a formula of the user reads it. Returns
    the number of modes removed.
    """
    tmm = model.tmm if isinstance(model, pcc.tmm.ThermalModel) else model
    count = len(_written(tmm))
    _clear(tmm)
    if count and tmm.parameters.contains(POWER_FACTOR) and not _factor_readers(tmm):
        tmm.parameters.remove_parameter(POWER_FACTOR)
    return count


def _targets(
    tmm: pcc.tmm.ThermalMathematicalModel, modes: Sequence[OperatingMode]
) -> dict[str, tuple[pcc.parameters.Entity, str]]:
    """The QI of each node of a mode and its formula, by text; refuses what the model would."""
    powers: dict[int, dict[str, str]] = {}
    for mode in modes:
        for node, power in mode.power.items():
            of_node = powers.setdefault(_node_key(tmm, node), {})
            if mode.table in of_node:
                msg = f"mode {mode.name}: node {node} is given twice"
                raise ValueError(msg)
            of_node[mode.table] = power if isinstance(power, str) else repr(power)
    targets = {}
    for node_key, of_node in powers.items():
        number, submodel = node_keys.split(node_key)
        target = pcc.parameters.Entity.qi(tmm.network, number, submodel=submodel)
        for table, power in of_node.items():
            _check_power(tmm, target, power, f"{table}, node {node_keys.label(tmm, node_key)}")
        total = " + ".join(f"{table}(time) * ({power})" for table, power in of_node.items())
        targets[target.string_representation()] = (target, f"{POWER_FACTOR} * ({total})")
    return targets


def _check_power(
    tmm: pcc.tmm.ThermalMathematicalModel, target: pcc.parameters.Entity, power: str, where: str
) -> None:
    try:
        formula = tmm.formulas.create_formula(target, power)
    except ValueError as error:
        msg = f"{where}: {error}"
        raise ValueError(msg) from error
    # Their tables may go with this write.
    modes = _called(formula).intersection(_written(tmm))
    if modes:
        msg = f"{where}: a power cannot depend on a mode, and it calls {', '.join(sorted(modes))}"
        raise ValueError(msg)


def _node_key(tmm: pcc.tmm.ThermalMathematicalModel, node: str) -> int:
    try:
        node_key = node_keys.parse(tmm, node)
    except ValueError:
        node_key = None
    if node_key is None or not node_keys.is_node(tmm, node_key):
        msg = f"the model has no node {node}, which has a power in a mode"
        raise ValueError(msg)
    return node_key


def _written(tmm: pcc.tmm.ThermalMathematicalModel) -> list[str]:
    """The tables of modes that the last write left in the model."""
    if not tmm.parameters.contains(_WRITTEN):
        return []
    return str(tmm.parameters.get_parameter(_WRITTEN)).split()


def _called(formula: pcc.parameters.Formula) -> set[str]:
    return {name.lower() for name in formula.table_dependencies}


def _factor_readers(tmm: pcc.tmm.ThermalMathematicalModel) -> list[pcc.parameters.Entity]:
    """The targets of the formulas that read the factor, whatever its case."""
    readers = tmm.formulas.dependencies().parameters
    return [e for name, found in readers.items() if name.lower() == POWER_FACTOR for e in found]


def _driven(tmm: pcc.tmm.ThermalMathematicalModel) -> dict[str, pcc.parameters.Entity]:
    """The loads that the formulas of the modes set, by their text form."""
    tables = set(_written(tmm))
    driven = {}
    for entity in _factor_readers(tmm) if tables else ():
        formula = tmm.formulas.find(entity)
        if (
            entity.type == pcc.parameters.EntityType.QI
            and formula is not None
            and _called(formula) & tables
        ):
            driven[entity.string_representation()] = entity
    return driven


def _clear(tmm: pcc.tmm.ThermalMathematicalModel) -> None:
    for entity in _driven(tmm).values():
        tmm.formulas.remove_formula(entity)
        entity.set_value(0.0)
    for name in _written(tmm):
        tmm.parameters.remove_table(name)
    if tmm.parameters.contains(_WRITTEN):
        tmm.parameters.remove_parameter(_WRITTEN)
