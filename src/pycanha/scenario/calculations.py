"""What to solve in a scenario: the kind of solve, its settings and what it stores."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import pycanha_core as pcc

from ..solvers import Settings, SolverType
from ..solvers.steady import SteadyState
from ..solvers.transient import CrankNicolson, PeriodicMethod, PeriodicSettings, PeriodicState
from ..tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["Calculation"]

_SOLVERS: Final[dict[str, type[SteadyState | CrankNicolson]]] = {
    "steady": SteadyState,
    "transient": CrankNicolson,
    "periodic": PeriodicState,
}
_METHODS: Final = dict(PeriodicMethod.__members__)
#: The names of the options of a periodic state.
_OPTIONS: Final = tuple(name for name in vars(PeriodicSettings) if not name.startswith("_"))
#: What a steady state may store: a value of each node.
_OF_NODES: Final = dict(pcc.tmm.NodeAttribute.__members__)


@dataclass(frozen=True)
class Calculation:
    """A steady state, a transient or a periodic state, with its settings and its outputs.

    ``kind`` is ``"steady"``, ``"transient"`` or ``"periodic"``, for
    :class:`~pycanha.solvers.steady.SteadyState`,
    :class:`~pycanha.solvers.transient.CrankNicolson` and
    :class:`~pycanha.solvers.transient.PeriodicState`. ``settings`` gives those
    of the solver by name, as ``solver.settings().to_dict()`` does:
    ``time_step`` [s], which a transient and a periodic state need, ``tolerance``
    [K], ``output_interval`` [s], ``output_attributes`` (``["T", "QR"]``)... One
    left out has the default of the solver, except these:

    * ``start_time`` is then the first instant of the scenario;
    * ``end_time`` is a period after the start, or the last position of a
      scenario that is not periodic;
    * ``output_name``, the name of the results in ``model.tmm.thermal_data.models``,
      is the ``name`` of the calculation, of letters, digits and underscores.

    A periodic state takes equal steps, so its ``time_step`` is the longest one,
    up to that given, that divides the period. ``periodic`` gives its options, a
    :class:`~pycanha.solvers.transient.PeriodicSettings` or some of its fields by
    name.

    ``time`` [s, on the mission clock] is the instant of a steady state, by
    default the first one of the scenario. Its ``output_attributes`` are of the
    nodes, not of the couplings.
    """

    name: str
    kind: str
    settings: Mapping[str, Any] = field(default_factory=dict)
    periodic: Mapping[str, Any] | PeriodicSettings = field(default_factory=dict, kw_only=True)
    time: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_]+", self.name):
            msg = f"the name of a calculation is letters, digits and underscores, got {self.name!r}"
            raise ValueError(msg)
        given = self.periodic
        if isinstance(given, PeriodicSettings):
            given = {name: getattr(given, name) for name in _OPTIONS}
        for by_name in (self.settings, given):
            if not isinstance(by_name, Mapping):
                msg = f"calculation {self.name}: settings are values by name, got {by_name!r}"
                raise TypeError(msg)
        if self.kind not in _SOLVERS:
            kinds = ", ".join(_SOLVERS)
            msg = f"calculation {self.name}: unknown kind {self.kind!r}; expected one of {kinds}"
            raise ValueError(msg)
        if self.time is not None and not (self.kind == "steady" and math.isfinite(self.time)):
            msg = f"calculation {self.name}: a time is finite and of a steady state"
            raise ValueError(msg)
        if given and self.kind != "periodic":
            msg = f"calculation {self.name}: only a periodic state has periodic options"
            raise ValueError(msg)
        try:
            settings = _settings(self.settings, self.kind)
            options = _options(given)
        except ValueError as error:
            msg = f"calculation {self.name}: {error}"
            raise ValueError(msg) from error
        object.__setattr__(self, "settings", settings)
        if self.kind == "periodic":
            given = {name: getattr(options, name) for name in _OPTIONS}
            given["method"] = options.method.name
        object.__setattr__(self, "periodic", dict(given))

    @property
    def output_name(self) -> str:
        """The name of the results in ``model.tmm.thermal_data.models``."""
        return str(self.settings.get("output_name", self.name))


def new_solver(
    calculation: Calculation, tmm: pcc.tmm.ThermalMathematicalModel, times: Mapping[str, float]
) -> SteadyState | CrankNicolson:
    """A solver of ``tmm`` with the settings of ``calculation`` and those ``times``.

    See :meth:`Scenario.solver`. It refuses the settings that its ``initialize()`` would.
    """
    solver = _SOLVERS[calculation.kind](tmm)
    settings: dict[str, Any] = {**calculation.settings}
    if calculation.kind == "steady":
        # They are of store_steady.
        for name in ("output_name", "output_attributes"):
            settings.pop(name, None)
    else:
        settings |= {"output_name": calculation.output_name, **times}
    if isinstance(solver, PeriodicState):
        options = _options(cast("Mapping[str, Any]", calculation.periodic))
        period = times["end_time"] - times["start_time"]
        if "time_step" in settings:
            settings["time_step"] = _dividing(period, settings["time_step"])
        if options.settling_time_step > 0.0:
            options.settling_time_step = _dividing(period, options.settling_time_step)
        solver.periodic = options
    solver.set_settings(Settings.from_dict(settings))
    try:
        solver.resolved_settings()
    except ValueError as error:
        msg = f"calculation {calculation.name}: {error}"
        raise ValueError(msg) from error
    return solver


def store_steady(calculation: Calculation, tmm: pcc.tmm.ThermalMathematicalModel) -> None:
    """Store a steady state just solved, as a solver stores one instant of a transient."""
    nodes = node_keys.keys(tmm)
    numbers, submodels = node_keys.split_arrays(nodes)
    names = [""] * (int(submodels.max(initial=0)) + 1)
    for submodel in np.unique(submodels).tolist():
        names[submodel] = tmm.submodel_name(submodel)
    data = pcc.tmm.DataModel(numbers.tolist(), submodels.tolist(), names)
    data.stefan_boltzmann = tmm.stefan_boltzmann
    for name in calculation.settings.get("output_attributes", ["T"]):
        series = data.get_dense_attribute(pcc.tmm.DataModelAttribute.__members__[name])
        series.resize(1, len(nodes))
        series.times[:] = tmm.time
        series.values[:] = tmm.nodes.get_values(_OF_NODES[name])
    tmm.thermal_data.models.add_model(calculation.output_name, data)


def _dividing(period: float, step: float) -> float:
    """The longest step, up to ``step``, that divides ``period``."""
    return period / math.ceil(period / step * (1.0 - 1e-9))


def _settings(given: Mapping[str, Any], kind: str) -> dict[str, Any]:
    """The settings of a solver ``given`` by name, of numbers and texts, or refused as it would."""
    iparm = given.get("pardiso.iparm")
    if isinstance(iparm, Mapping):
        # Its numbers are text in a file.
        numbers = {int(k) if str(k).isdecimal() else k: v for k, v in iparm.items()}
        given = {**given, "pardiso.iparm": numbers}
    settings = Settings()
    _assign(settings.set, given)
    of_kind = SolverType.STEADY_STATE if kind == "steady" else SolverType.CRANK_NICOLSON
    if settings.solver_type not in (None, of_kind):
        msg = f"the settings are of {given['solver_type']}, and the calculation is {kind}"
        raise ValueError(msg)
    settings.solver_type = None
    by_name: dict[str, Any] = settings.to_dict()
    stored = by_name.get("output_attributes", [])
    if kind == "steady" and not set(stored) <= set(_OF_NODES):
        msg = f"a steady state stores values of its nodes, {', '.join(_OF_NODES)}; got {stored}"
        raise ValueError(msg)
    if kind == "periodic" and by_name.get("time_step_mode") == "ADAPTIVE":
        msg = "a periodic state takes equal steps, and its time_step_mode is not ADAPTIVE"
        raise ValueError(msg)
    return by_name


def _options(given: Mapping[str, Any]) -> PeriodicSettings:
    """The options of a periodic state ``given`` by name, or refused as the solver would."""
    options = PeriodicSettings()
    _assign(partial(_set_option, options), given)
    # Their ranges are checked by a solver.
    PeriodicState(pcc.tmm.ThermalMathematicalModel("")).periodic = options
    return options


def _set_option(options: PeriodicSettings, name: str, value: Any) -> None:
    if name not in _OPTIONS:
        msg = f"unknown periodic option {name!r}; they are {', '.join(_OPTIONS)}"
        raise ValueError(msg)
    if name == "method":
        value = _METHODS.get(value) if isinstance(value, str) else value
        wrong = not isinstance(value, PeriodicMethod)
    else:
        # A file has no infinity, and there True would be a 1.
        wrong = isinstance(value, bool) or not math.isfinite(value)
    if wrong:
        raise TypeError
    setattr(options, name, value)


def _assign(assign: Callable[[str, Any], None], given: Mapping[str, Any]) -> None:
    for name, value in given.items():
        try:
            assign(name, value)
        except (RuntimeError, TypeError) as error:
            # What pycanha-core says then does not name the setting.
            msg = f"the setting {name} cannot be {value!r}"
            raise ValueError(msg) from error
