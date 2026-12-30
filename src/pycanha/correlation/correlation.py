"""The fit of a model to a test."""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from pycanha import log
from pycanha.tmm import HeaterLoad
from pycanha.tmm import keys as node_keys

from ._runs import Derivatives, Rows, Runs, node_key
from .identifiability import Identifiability, identify
from .measurements import SteadyCase
from .results import Comparison, CorrelationResult, FittedParameter

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from pycanha.solvers import Settings

    from ..thermalmodel import ThermalModel
    from .measurements import Sensor, TransientCase
    from .parameters import FitParameter

__all__ = ["Correlation"]

#: How close to a bound, in half-widths of the range, a parameter counts as at it.
_AT_BOUND = 1e-3
#: The share of the range left to a parameter that the test determines, at most.
_THRESHOLD = 0.25
#: Damping of each step of the fit, as the inverse of an uncertainty in half-widths of the
#: range: a hundred of them, which no parameter that the readings see can feel. It leaves a
#: parameter still where they see nothing of it; without it least_squares() takes a step as
#: long as it may there, and wanders. It is not a pull to the start, which would drag the fit
#: along the values that agree equally well.
_DAMPING = 0.01


class Correlation:
    """A model, the parameters to adjust in it, and the test it has to agree with.

    Every solve of a case starts from the same state, and every method leaves
    the model as it found it; :meth:`CorrelationResult.apply` writes the fitted
    values in it.

    ``settings`` (a :class:`pycanha.solvers.Settings`) are those of the solvers
    the correlation makes of its own. Without a ``tolerance`` or
    ``max_iterations`` among them, it takes tighter ones than the solvers'
    defaults. A transient takes steps of a fixed length, that of its case.

    ``derivatives`` chooses where the derivatives of the temperatures come from:
    ``"auto"`` (pycanha-core where it gives them, central differences of the
    solved model for the rest), ``"core"`` (an error where it does not) or
    ``"finite-difference"``. ``fd_step`` is the step of the differences as a
    fraction of the half-width of each parameter's range.
    """

    def __init__(
        self,
        model: ThermalModel,
        parameters: Sequence[FitParameter],
        sensors: Sequence[Sensor],
        cases: Sequence[SteadyCase | TransientCase],
        *,
        settings: Settings | None = None,
        derivatives: Derivatives = "auto",
        fd_step: float = 0.01,
    ) -> None:
        if derivatives not in ("auto", "core", "finite-difference"):
            msg = f"derivatives must be 'auto', 'core' or 'finite-difference', not {derivatives!r}"
            raise ValueError(msg)
        if not 0.0 < fd_step <= 1.0:
            msg = "fd_step must be above 0 and at most 1"
            raise ValueError(msg)
        for kind, given in (("parameter", parameters), ("sensor", sensors), ("case", cases)):
            # The parameters of a model are the same in capitals.
            names = [one.name.casefold() if kind == "parameter" else one.name for one in given]
            if not names:
                msg = f"a correlation needs at least one {kind}"
                raise ValueError(msg)
            if len(set(names)) != len(names):
                msg = f"a {kind} is given more than once: {sorted(names)}"
                raise ValueError(msg)
        self._model = model
        self._parameters = tuple(parameters)
        self._sensors = tuple(sensors)
        self._cases = tuple(cases)
        for sensor in self._sensors:
            for node in sensor.weights:
                node_key(model, node, f"sensor {sensor.name!r}")
        for case in self._cases:
            self._check(case)
        self._rows = [Rows.of(case, self._sensors) for case in self._cases]
        self._measured = np.concatenate([rows.measured for rows in self._rows])
        self._sensor = np.concatenate([rows.sensor for rows in self._rows])
        self._settings = settings
        self._derivatives: Derivatives = derivatives
        self._fd_step = fd_step

    def _check(self, case: SteadyCase | TransientCase) -> None:
        """Refuse a case that changes what the model does not have, or what is not its to change."""
        store, formulas = self._model.parameters, self._model.tmm.formulas
        fitted = {p.name.casefold() for p in self._parameters}
        for name in case.parameters:
            if not store.contains(name):
                msg = f"case {case.name!r}: parameter {name!r} is not in the model"
                raise ValueError(msg)
            if name.casefold() in fitted:
                msg = f"case {case.name!r}: parameter {name!r} is one of those to fit"
                raise ValueError(msg)
        steady, heated = isinstance(case, SteadyCase), self._heated()
        diffusive = set(node_keys.diffusive(self._model))
        for entity, given in (("T", case.temperatures), ("QI", case.heat)):
            for node in given:
                key = node_key(self._model, node, f"case {case.name!r}", boundary=True)
                if entity == "T" and steady and key in diffusive:
                    msg = (
                        f"case {case.name!r}: node {node} is not a boundary node; a steady state "
                        "finds its temperature"
                    )
                    raise ValueError(msg)
                if entity == "QI" and key not in diffusive:
                    msg = f"case {case.name!r}: node {node} is a boundary node; heat does nothing"
                    raise ValueError(msg)
                if entity == "QI" and key in heated:
                    msg = (
                        f"case {case.name!r}: heater {heated[key]!r} writes the heat of node {node}"
                    )
                    raise ValueError(msg)
                label = node_keys.label(self._model, key)
                target = f"{entity}:{label}" if ":" in label else f"{entity}{label}"
                if formulas.contains(target):
                    msg = (
                        f"case {case.name!r}: a formula of the model writes {target}; "
                        "give the parameters the formula reads instead"
                    )
                    raise ValueError(msg)

    def _heated(self) -> dict[int, str]:
        """The nodes whose QI a heater of the model writes, and the heater."""
        heaters = self._model.tmm.heaters
        found = {}
        for name in heaters.names if heaters.active else ():
            heater = heaters.thermostat(name) or heaters.pid(name)
            if heater is not None and heater.nodes.load == HeaterLoad.QI:
                found.update({int(node): name for node in heater.nodes.loads})
        return found

    # -- the parameters ----------------------------------------------------------

    def _start(self, values: Mapping[str, float] | None) -> NDArray[np.float64]:
        """The position in their ranges of ``values``, or of what the model holds."""
        store, given = self._model.parameters, dict(values or {})
        positions = []
        for p in self._parameters:
            if not store.contains(p.name):
                msg = f"parameter {p.name!r} is not in the model"
                raise ValueError(msg)
            value = given.pop(p.name, store.get_parameter(p.name))
            if isinstance(value, bool) or not isinstance(value, Real):
                msg = f"parameter {p.name!r} is not a real number ({type(value).__name__})"
                raise TypeError(msg)
            number = float(value)
            if not p.lower <= number <= p.upper:
                msg = f"parameter {p.name!r} is {number:g}, outside [{p.lower:g}, {p.upper:g}]"
                raise ValueError(msg)
            positions.append(p.position(number))
        if given:
            msg = f"values of parameters that are not fitted: {sorted(given)}"
            raise ValueError(msg)
        return np.clip(positions, -1.0, 1.0)

    def _named(self, positions: NDArray[np.float64]) -> dict[str, float]:
        return {p.name: p.value(float(u)) for p, u in zip(self._parameters, positions, strict=True)}

    # -- the analyses ------------------------------------------------------------

    def compare(self, values: Mapping[str, float] | None = None) -> Comparison:
        """The error of the model as it is, or with some of the parameters at ``values``."""
        start = self._start(values)
        with self._runs(start, "finite-difference") as runs:
            return self._comparison(_Problem(self, runs).at(start))

    def identifiability(
        self, values: Mapping[str, float] | None = None, *, threshold: float = _THRESHOLD
    ) -> Identifiability:
        """Which parameters these sensors determine, before any fit.

        The readings themselves do not enter, only which sensors were read, and
        when: with made-up readings it says what a test would determine.
        """
        start = self._start(values)
        with self._runs(start) as runs:
            problem = _Problem(self, runs)
            return identify(self._parameters, start, problem.jacobian(start), threshold)

    def fit(
        self,
        *,
        max_evaluations: int = 100,
        tolerance: float = 1e-6,
        threshold: float = _THRESHOLD,
    ) -> CorrelationResult:
        """Adjust the parameters to the least squares of the error over its uncertainty.

        It starts from the values the model holds and stops when the sum of
        squares or the parameters change by less than ``tolerance``, relative,
        or after ``max_evaluations`` solves of every case, those of the finite
        differences aside. ``threshold`` is that of :class:`Identifiability`.

        Where the readings do not tell parameters apart, many values agree with
        them equally well, and the fit gives one of them. A parameter that no
        reading sees stays where it was.
        """
        from scipy.optimize import least_squares  # noqa: PLC0415 - slow to import

        start = self._start(None)
        with self._runs(start) as runs:
            problem = _Problem(self, runs)
            before = self._comparison(problem.at(start))
            still, damping = np.zeros(len(start)), _DAMPING * np.eye(len(start))
            found = least_squares(
                lambda u: np.concatenate([problem.residuals(u), still]),
                start,
                jac=cast("Any", lambda u: np.vstack([problem.jacobian(u), damping])),
                bounds=(-1.0, 1.0),
                method="trf",
                ftol=tolerance,
                xtol=tolerance,
                gtol=tolerance,
                max_nfev=max_evaluations,
            )
            end = np.asarray(found.x, dtype=float)
            after = self._comparison(problem.at(end))
            known = identify(self._parameters, end, problem.jacobian(end), threshold)
            squares = float(np.sum(problem.residuals(end) ** 2))
            derived, unsettled = set(runs.core), problem.unsettled(end)
        fitted = tuple(
            FittedParameter(
                name=p.name,
                start=p.value(float(u0)),
                value=p.value(float(u)),
                sigma=float(sigma),
                lower=p.lower,
                upper=p.upper,
                at_bound=_bound(float(u0), float(u), seen=p.name not in known.unseen),
                derivatives="core" if p.name in derived else "finite-difference",
            )
            for p, u0, u, sigma in zip(self._parameters, start, end, known.sigma, strict=True)
        )
        # Readings that the parameters leave free. One the sensors do not see uses up none.
        freedom = len(self._measured) - float(np.sum(1.0 - known.range_left**2))
        return CorrelationResult(
            parameters=fitted,
            before=before,
            after=after,
            identifiability=known,
            misfit=math.sqrt(squares / freedom) if freedom > 0.5 else math.nan,
            converged=bool(found.success),
            message=str(found.message),
            evaluations=int(found.nfev),
            warnings=tuple(
                f"Case {name}: some time steps did not converge; see the log." for name in unsettled
            ),
        )

    def _runs(self, start: NDArray[np.float64], derivatives: Derivatives | None = None) -> Runs:
        cases = list(zip(self._cases, self._rows, strict=True))
        route = derivatives or self._derivatives
        named = self._named(start)
        return Runs(self._model, named, self._sensors, cases, self._settings, route)

    def _comparison(self, calculated: NDArray[np.float64]) -> Comparison:
        return Comparison(
            cases=tuple(case.name for case in self._cases),
            sensors=tuple(s.name for s in self._sensors),
            case=np.repeat(np.arange(len(self._cases)), [len(r.measured) for r in self._rows]),
            sensor=self._sensor,
            time=np.concatenate([rows.time for rows in self._rows]),
            measured=self._measured,
            calculated=calculated,
        )

    def _weigh(self, rows: NDArray[np.float64]) -> NDArray[np.float64]:
        """``rows`` times the inverse square root of the covariance of the readings.

        That of the ``n`` readings of a sensor is ``sigma^2 I + bias^2 1 1^T``,
        whose inverse square root takes away part of their mean and divides by
        ``sigma``.
        """
        out = rows.copy()
        for i, sensor in enumerate(self._sensors):
            mine = np.flatnonzero(self._sensor == i)
            if not mine.size:
                continue
            total = math.sqrt(sensor.sigma**2 + mine.size * sensor.bias**2)
            shared = 1.0 - sensor.sigma / total
            block = rows[mine]
            out[mine] = (block - shared * np.mean(block, axis=0)) / sensor.sigma
        return out


def _bound(start: float, position: float, *, seen: bool) -> str:
    """The bound that stopped a parameter, not the one where nobody has moved it from."""
    if abs(position) < 1.0 - _AT_BOUND or not (seen or abs(position - start) > _AT_BOUND):
        return ""
    return "lower" if position < 0.0 else "upper"


class _Problem:
    """The least squares problem: the weighed error and its derivatives, by position."""

    def __init__(self, correlation: Correlation, runs: Runs) -> None:
        self._of = correlation
        self._runs = runs
        self._last: tuple[bytes, list[Any]] | None = None

    def _solve(self, positions: NDArray[np.float64]) -> list[Any] | None:
        """The answers at ``positions``, kept: they are asked for the error, then for the rest."""
        key = np.asarray(positions, dtype=float).tobytes()
        if self._last is None or self._last[0] != key:
            answers = self._runs.solve(self._of._named(positions), derive=True)
            if answers is None:
                return None
            self._last = key, answers
        return self._last[1]

    def at(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        """What the sensors would read, or an error if the model does not solve there."""
        answers = self._solve(positions)
        if answers is None:
            msg = f"the model did not solve with {self._of._named(positions)}"
            raise RuntimeError(msg) from self._runs.failure
        return np.concatenate([answer.calculated for answer in answers])

    def unsettled(self, positions: NDArray[np.float64]) -> list[str]:
        """The cases with a time step that did not converge."""
        answers = self._solve(positions) or []
        return [c.name for c, a in zip(self._of._cases, answers, strict=True) if not a.converged]

    def residuals(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        """The weighed error; not finite where the model does not solve, which the fit avoids."""
        answers = self._solve(positions)
        measured = self._of._measured
        if answers is None:
            return np.full(len(measured), np.inf)
        calculated = np.concatenate([answer.calculated for answer in answers])
        error = self._of._weigh(calculated - measured)
        rms = np.sqrt(np.mean((calculated - measured) ** 2))
        log.info(f"correlation: rms error {rms:.4g} K")
        return error

    def jacobian(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        """The derivatives of :meth:`residuals` with respect to the positions."""
        nominal = self.at(positions)
        answers = self._solve(positions) or []
        parameters = self._of._parameters
        core = np.vstack([answer.core for answer in answers])
        jacobian = np.empty((len(nominal), len(parameters)))
        for i, p in enumerate(parameters):
            if p.name in self._runs.core:
                slope = p.slope(float(positions[i]))
                jacobian[:, i] = slope * core[:, self._runs.core.index(p.name)]
            else:
                jacobian[:, i] = self._difference(positions, i, nominal)
        return self._of._weigh(jacobian)

    def _difference(
        self, positions: NDArray[np.float64], i: int, nominal: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """A column by differences of the solved model, within the bounds."""
        ends = []
        for step in (self._of._fd_step, -self._of._fd_step):
            moved = positions.copy()
            moved[i] = np.clip(positions[i] + step, -1.0, 1.0)
            if moved[i] != positions[i]:
                answers = self._runs.solve(self._of._named(moved), derive=False)
                if answers is not None:
                    ends.append((moved[i], np.concatenate([a.calculated for a in answers])))
        if not ends:
            name = self._of._parameters[i].name
            msg = f"the model did not solve around {name} = {self._of._named(positions)[name]:g}"
            raise RuntimeError(msg) from self._runs.failure
        if len(ends) == 1:
            ends.append((positions[i], nominal))
        (high, above), (low, below) = ends
        return np.asarray((above - below) / (high - low), dtype=float)
