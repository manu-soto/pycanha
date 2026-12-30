"""The model solved for every case of a test, with the derivatives of what the sensors read."""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np

from pycanha.parameters import Origin
from pycanha.solvers import Settings, _derivatives
from pycanha.tmm import ModelState, NodeAttribute
from pycanha.tmm import keys as node_keys

from .measurements import SteadyCase, TransientCase

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from ..thermalmodel import ThermalModel
    from .measurements import Sensor

Derivatives = Literal["auto", "core", "finite-difference"]

#: Of a solver the user gives no settings for: far below what a sensor resolves,
#: so that the fit does not follow the last change of the solver's iterations.
_TOLERANCE = 1e-5
_MAX_ITERATIONS = 100
#: Settings of a transient that JacobianPropagation does not have. The plain
#: transient goes without them too, so that both take the same steps.
_NOT_OF_A_FIT = (
    "reuse_factors",
    "reuse_tolerance",
    "time_step_mode",
    "step_tolerance",
    "min_time_step",
    "max_time_step",
    "solver_type",
)
_COUNTER = itertools.count()


@dataclass(frozen=True)
class Rows:
    """The readings of one case, one per row, in the order of its sensors and times."""

    sensor: NDArray[np.int64]
    time: NDArray[np.float64]
    measured: NDArray[np.float64]

    @classmethod
    def of(cls, case: SteadyCase | TransientCase, sensors: Sequence[Sensor]) -> Rows:
        order = {s.name: i for i, s in enumerate(sensors)}
        unknown = [name for name in case.readings if name not in order]
        if unknown:
            msg = f"case {case.name!r}: readings of sensors that are not given: {unknown}"
            raise ValueError(msg)
        times = np.array([np.nan])
        if isinstance(case, TransientCase):
            times = np.asarray(case.times, dtype=float)
        table = case.table
        read = [(i, table[s.name]) for i, s in enumerate(sensors) if s.name in table]
        sensor = np.repeat([i for i, _ in read], len(times))
        measured = np.concatenate([values for _, values in read])
        kept = ~np.isnan(measured)
        return cls(sensor[kept], np.tile(times, len(read))[kept], measured[kept])


@dataclass(frozen=True)
class Answer:
    """The temperature of the model at every reading, and its derivatives (rows: readings).

    ``core`` has a column per parameter the core derives. ``converged`` is
    whether every step of the run did.
    """

    calculated: NDArray[np.float64]
    core: NDArray[np.float64]
    converged: bool


class _CaseRun(ABC):
    """A case set up on the model, to be solved at any values of the fitted parameters."""

    def __init__(self, runs: Runs, case: SteadyCase | TransientCase, rows: Rows) -> None:
        self._runs = runs
        self._rows = rows
        self._start = runs.set_up(case)
        # The solvers of the case alone, with and without derivatives.
        self._solvers: dict[bool, Any] = {}

    @abstractmethod
    def solve(self, values: Mapping[str, float], *, derive: bool) -> Answer | None:
        """The readings at ``values``, or None if the model did not solve."""

    def close(self) -> None:
        """Release the solvers and their results."""
        for solver in self._solvers.values():
            solver.deinitialize()
            self._runs.forget(solver.output_name)


class _SteadyRun(_CaseRun):
    _solved = False

    def solve(self, values: Mapping[str, float], *, derive: bool) -> Answer | None:
        runs, solver = self._runs, self._runs.steady
        runs.start_from(self._start, values)
        try:
            solver.solve()
        except RuntimeError as error:
            runs.failure = error
            return None
        if not solver.converged:
            return None
        rows = self._rows.sensor
        temperatures = node_keys.get_values(runs.model, NodeAttribute.T, runs.nodes)
        if not self._solved:
            # Closer to every other solution than what the case started from. Always the
            # same one: a thermostat keeps its switch from where a solve starts.
            self._start, self._solved = ModelState(runs.model.tmm), True
        core = np.empty((len(rows), 0))
        if derive and runs.core:
            try:
                full = np.asarray(solver.jacobian(), dtype=float)[runs.node_rows]
            except RuntimeError as error:
                runs.failure = error
                return None
            full = full[:, _columns(solver, runs.core)]
            core = (runs.weights @ full)[rows]
        return Answer((runs.weights @ temperatures)[rows], core, converged=True)


class _TransientRun(_CaseRun):
    def __init__(self, runs: Runs, case: TransientCase, rows: Rows) -> None:
        super().__init__(runs, case, rows)
        self._times = case.run_times

    def _solver(self, *, propagate: bool) -> Any:
        """The solver with or without derivatives, made when first needed."""
        if propagate not in self._solvers:
            self._solvers[propagate] = self._runs.transient_solver(self._times, propagate=propagate)
        solver = self._solvers[propagate]
        if not solver.is_initialized():
            solver.initialize()
        return solver

    def solve(self, values: Mapping[str, float], *, derive: bool) -> Answer | None:
        runs, rows = self._runs, self._rows
        propagate = derive and bool(runs.core)
        runs.start_from(self._start, values)
        solver = self._solver(propagate=propagate)
        try:
            solver.solve()
        except RuntimeError as error:
            runs.failure = error
            return None
        output = solver.output_model
        columns = {int(k): i for i, k in enumerate(node_keys.columns(output))}
        history = np.asarray(output.T.values, dtype=float)[:, [columns[k] for k in runs.nodes]]
        if not np.all(np.isfinite(history)):
            return None
        # Between the outputs around each reading, by a straight line.
        times = np.asarray(output.T.times, dtype=float)
        after = np.clip(np.searchsorted(times, rows.time), 1, len(times) - 1)
        share = (rows.time - times[after - 1]) / (times[after] - times[after - 1])

        def at_readings(sensed: NDArray[np.float64]) -> NDArray[np.float64]:
            low, high = sensed[after - 1, rows.sensor], sensed[after, rows.sensor]
            weight = share.reshape(-1, *[1] * (low.ndim - 1))
            return np.asarray(low + weight * (high - low), dtype=float)

        core = np.empty((len(rows.sensor), 0))
        if propagate:
            series = output.jacobian
            picked = np.ix_(runs.node_rows, _columns(solver, runs.core))
            sensed = [runs.weights @ np.asarray(series.at(k))[picked] for k in range(len(times))]
            core = at_readings(np.stack(sensed))
        return Answer(at_readings(history @ runs.weights.T), core, bool(solver.converged))


class Runs:
    """Every case of a test on one model, within a ``with`` block that leaves it as it was."""

    def __init__(
        self,
        model: ThermalModel,
        start: Mapping[str, float],
        sensors: Sequence[Sensor],
        cases: Sequence[tuple[SteadyCase | TransientCase, Rows]],
        settings: Settings | None,
        derivatives: Derivatives,
    ) -> None:
        self.model = model
        self._start = dict(start)
        self._names = list(start)
        self._cases = list(cases)
        self._derivatives = derivatives
        shares = [
            (row, node_key(model, node, s.name), weight)
            for row, s in enumerate(sensors)
            for node, weight in s.weights.items()
        ]
        self.nodes = sorted({key for _, key, _ in shares})
        # The temperature of a sensor from those of the nodes: a row per sensor.
        self.weights = np.zeros((len(sensors), len(self.nodes)))
        for row, key, weight in shares:
            self.weights[row, self.nodes.index(key)] += weight
        order = {k: i for i, k in enumerate(node_keys.diffusive(model))}
        self.node_rows = [order[k] for k in self.nodes]
        self._settings = Settings() if settings is None else Settings(settings)
        for field, value in (("tolerance", _TOLERANCE), ("max_iterations", _MAX_ITERATIONS)):
            if not self._settings.is_set(field):
                self._settings.set(field, value)
        #: The parameters the core derives.
        self.core: list[str] = []
        self.steady: Any = None
        #: Why the last solve() gave no answer, when a solver raised it.
        self.failure: RuntimeError | None = None
        self._runs: list[_CaseRun] = []

    def __enter__(self) -> Self:
        from pycanha.solvers.steady import SteadyState  # noqa: PLC0415

        tmm = self.model.tmm
        self._found = ModelState(tmm)
        self._selected = list(tmm.formulas.parameters_with_derivatives.parameter_names)
        try:
            for case, rows in self._cases:
                if isinstance(case, TransientCase):
                    self._runs.append(_TransientRun(self, case, rows))
                else:
                    self._runs.append(_SteadyRun(self, case, rows))
            if any(isinstance(case, SteadyCase) for case, _ in self._cases):
                self.steady = SteadyState(tmm)
                self.steady.set_settings(self._settings)
                self.steady.initialize()
            self.core = self._derived_by_the_core()
            _derivatives.select(self.model, self.core)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        for run in self._runs:
            run.close()
        self._runs = []
        if self.steady is not None:
            self.steady.deinitialize()
            self.steady = None
        _derivatives.select(self.model, self._selected)
        self._found.restore(self.model.tmm)

    def solve(self, values: Mapping[str, float], *, derive: bool) -> list[Answer] | None:
        """The answer of every case, or None if one of them did not solve."""
        self.failure = None
        answers = []
        for run in self._runs:
            answer = run.solve(values, derive=derive)
            if answer is None:
                return None
            answers.append(answer)
        return answers

    # -- for the runs of each case -----------------------------------------------

    def set_up(self, case: SteadyCase | TransientCase) -> Any:
        """The state of the model with what the case changes in it."""
        self._found.restore(self.model.tmm)
        nodes = self.model.tmm.nodes
        for attribute, given in (
            (NodeAttribute.T, case.temperatures),
            (NodeAttribute.QI, case.heat),
        ):
            for node, value in given.items():
                key = node_key(self.model, node, f"case {case.name!r}", boundary=True)
                number, submodel = node_keys.split(key)
                # As whoever made the value: restoring the state does not put its maker back.
                # One that nobody gave has to become the user's.
                maker = nodes.source(number, attribute, submodel=submodel)
                if maker is None or maker == Origin.NONE:
                    maker = Origin.USER
                nodes.set_values(
                    attribute,
                    np.array([number], dtype=np.int64),
                    np.array([value], dtype=float),
                    submodel=submodel,
                    source=maker,
                )
        for name, value in case.parameters.items():
            self.model.parameters.set_parameter(name, float(value))
        return ModelState(self.model.tmm)

    def start_from(self, state: Any, values: Mapping[str, float]) -> None:
        """Put the model in ``state`` with the fitted parameters at ``values``."""
        state.restore(self.model.tmm)
        for name, value in values.items():
            self.model.parameters.set_parameter(name, value)
        self.model.tmm.formulas.apply_formulas()

    def transient_solver(self, times: tuple[float, float, float, float], *, propagate: bool) -> Any:
        from pycanha.solvers.sensitivity import JacobianPropagation  # noqa: PLC0415
        from pycanha.solvers.transient import CrankNicolson  # noqa: PLC0415

        solver = (JacobianPropagation if propagate else CrankNicolson)(self.model.tmm)
        settings = Settings(self._settings)
        for field in _NOT_OF_A_FIT:
            if settings.is_set(field):
                settings.unset(field)
        solver.set_settings(settings)
        solver.set_simulation_time(*times)
        models = self.model.tmm.thermal_data.models
        solver.output_name = next(
            name for i in _COUNTER if not models.has_model(name := f"correlation_{i}")
        )
        return solver

    def forget(self, output_name: str) -> None:
        """Remove the results of a transient from the model."""
        models = self.model.tmm.thermal_data.models
        if models.has_model(output_name):
            models.remove_model(output_name)

    # -- derivatives -------------------------------------------------------------

    def _derived_by_the_core(self) -> list[str]:
        """The parameters the core derives in every case."""
        if self._derivatives == "finite-difference":
            return []
        only_core = self._derivatives == "core"
        code = _derivatives.python_code(self.model)
        if code:
            if only_core:
                msg = f"{code} is written in Python: pycanha-core does not derive what it does"
                raise RuntimeError(msg)
            return []
        names = self._names
        for probe in self._probes():

            def accepts(subset: Sequence[str], probe: Any = probe) -> bool:
                _derivatives.select(self.model, subset)
                try:
                    probe()
                except (ValueError, RuntimeError):
                    if only_core:
                        raise
                    return False
                return True

            names = _derivatives.accepted(self.model, names, accepts)
        if only_core and len(names) != len(self._names):
            refused = [name for name in self._names if name not in names]
            msg = f"pycanha-core gives no derivative for {refused}"
            raise RuntimeError(msg)
        return names

    def _probes(self) -> list[Any]:
        """What asks the core for derivatives, once for the steady cases and once for the rest."""
        probes = []
        steady = next((run for run in self._runs if isinstance(run, _SteadyRun)), None)
        if steady is not None and steady.solve(self._start, derive=False) is not None:
            probes.append(self.steady.jacobian)
        times = next(
            (case.run_times for case, _ in self._cases if isinstance(case, TransientCase)), None
        )
        if times is not None:
            solver = self.transient_solver(times, propagate=True)

            def initialize() -> None:
                try:
                    solver.initialize()
                finally:
                    solver.deinitialize()
                    self.forget(solver.output_name)

            probes.append(initialize)
        return probes


def _columns(solver: Any, names: Sequence[str]) -> list[int]:
    """The columns of the parameters ``names``, whose case of letters the core leaves aside."""
    columns = [name.casefold() for name in solver.derivative_parameter_names]
    return [columns.index(name.casefold()) for name in names]


def node_key(model: ThermalModel, node: int | str, owner: str, *, boundary: bool = False) -> int:
    """The key of a node given by its number or as ``"panel:12"``."""
    key = node_keys.parse(model, node) if isinstance(node, str) else int(node)
    if key is None or not node_keys.is_node(model, key):
        msg = f"{owner}: node {node} is not in the model"
        raise ValueError(msg)
    if not boundary and key not in set(node_keys.diffusive(model)):
        msg = f"{owner}: node {node} is a boundary node, whose temperature is an input"
        raise ValueError(msg)
    return key
