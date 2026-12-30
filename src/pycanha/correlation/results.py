"""What a correlation gives: the error of the model before and after, and the parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from ..thermalmodel import ThermalModel
    from .identifiability import Identifiability

__all__ = ["Comparison", "CorrelationResult", "Errors", "FittedParameter"]


class Errors(NamedTuple):
    """Statistics of the error of some readings, model minus test [K].

    ``std`` is around the mean, so that ``rms**2 = mean**2 + std**2``. ``worst``
    is the error furthest from zero, with its sign.
    """

    readings: int
    mean: float
    std: float
    rms: float
    worst: float


@dataclass(frozen=True)
class Comparison:
    """The model against the test, reading by reading.

    ``case`` and ``sensor`` are the position of each reading's in ``cases`` and
    ``sensors``. ``time`` is NaN in a steady case. Temperatures are in kelvin.
    """

    cases: tuple[str, ...]
    sensors: tuple[str, ...]
    case: NDArray[np.int64]
    sensor: NDArray[np.int64]
    time: NDArray[np.float64]
    measured: NDArray[np.float64]
    calculated: NDArray[np.float64]

    @property
    def error(self) -> NDArray[np.float64]:
        """Model minus test, per reading [K]."""
        return self.calculated - self.measured

    def errors(self, case: str | None = None, sensor: str | None = None) -> Errors:
        """The statistics of a case, of a sensor, of a sensor in a case, or of every reading."""
        chosen = np.ones(len(self.measured), dtype=bool)
        for name, names, index in (
            (case, self.cases, self.case),
            (sensor, self.sensors, self.sensor),
        ):
            if name is not None:
                if name not in names:
                    msg = f"no case or sensor {name!r}"
                    raise KeyError(msg)
                chosen &= index == names.index(name)
        error = self.error[chosen]
        if not error.size:
            return Errors(0, math.nan, math.nan, math.nan, math.nan)
        return Errors(
            readings=error.size,
            mean=float(np.mean(error)),
            std=float(np.std(error)),
            rms=float(np.sqrt(np.mean(error**2))),
            worst=float(error[np.argmax(np.abs(error))]),
        )

    def beyond(self, limit: float) -> list[tuple[str, str, float]]:
        """(case, sensor, worst error) where a reading is off by more than ``limit`` [K]."""
        found = []
        for case, sensor in self.pairs():
            worst = self.errors(case, sensor).worst
            if abs(worst) > limit:
                found.append((case, sensor, worst))
        return found

    def pairs(self) -> list[tuple[str, str]]:
        """Every (case, sensor) with a reading, in order."""
        pairs = sorted(set(zip(self.case.tolist(), self.sensor.tolist(), strict=True)))
        return [(self.cases[c], self.sensors[s]) for c, s in pairs]

    def __str__(self) -> str:
        return _error_table({"": self})


@dataclass(frozen=True)
class FittedParameter:
    """A parameter after the fit.

    ``sigma`` is the standard deviation it is known to (see
    :class:`Identifiability`) and ``at_bound`` is ``"lower"`` or ``"upper"``
    when the fit ended against a bound: the readings ask for a value beyond it.
    ``derivatives`` says where they came from, ``"core"`` or
    ``"finite-difference"``.
    """

    name: str
    start: float
    value: float
    sigma: float
    lower: float
    upper: float
    at_bound: str
    derivatives: str


@dataclass(frozen=True)
class CorrelationResult:
    """The outcome of :meth:`Correlation.fit`; ``print`` shows it as a report.

    ``misfit`` is what is left of the error over what the uncertainty of the
    sensors explains: near 1 for a model that agrees with the test, well above
    it when the model, the test or the choice of parameters misses something.
    It is NaN without more readings than it takes to find the parameters.
    """

    parameters: tuple[FittedParameter, ...]
    before: Comparison
    after: Comparison
    identifiability: Identifiability
    misfit: float
    converged: bool
    message: str
    evaluations: int
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def values(self) -> Mapping[str, float]:
        """The fitted value of each parameter."""
        return {p.name: p.value for p in self.parameters}

    def apply(self, model: ThermalModel) -> None:
        """Write the fitted values in the model, which :meth:`Correlation.fit` leaves as it was."""
        for name, value in self.values.items():
            model.parameters.set_parameter(name, value)
        model.tmm.formulas.apply_formulas()

    def __str__(self) -> str:
        done = "converged" if self.converged else "STOPPED BEFORE IT CONVERGED"
        count = len(self.after.measured)
        text = [
            f"{len(self.parameters)} parameters fitted to {count} readings of "
            f"{len(set(self.after.sensor.tolist()))} sensors in {len(self.after.cases)} cases: "
            f"{done} after {self.evaluations} evaluations",
            "",
            "Error, model minus test [K]",
            _error_table({"before": self.before, "after": self.after}),
            "",
            self._parameter_table(),
        ]
        notes = [*self.identifiability.notes(), *self._remarks(), *self.warnings]
        return "\n".join([*text, *(["", *notes] if notes else [])])

    def _parameter_table(self) -> str:
        width = max(len("Parameter"), *(len(p.name) for p in self.parameters))
        lines = [
            f"{'Parameter':<{width}} {'start':>11} {'fitted':>11} {'1 sigma':>9} "
            f"{'lower':>11} {'upper':>11} {'range left':>10}"
        ]
        known = set(self.identifiability.determined)
        for p, left in zip(self.parameters, self.identifiability.range_left, strict=True):
            verdict = "" if p.name in known else self.identifiability.verdict(p.name)
            if p.at_bound:
                verdict = "; ".join(filter(None, (f"at its {p.at_bound} bound", verdict)))
            sigma = f"{p.sigma:9.2g}" if p.name in known else f"{'-':>9}"
            lines.append(
                f"{p.name:<{width}} {p.start:11.5g} {p.value:11.5g} {sigma} "
                f"{p.lower:11.5g} {p.upper:11.5g} {left:10.1%}  {verdict}".rstrip()
            )
        return "\n".join(lines)

    def _remarks(self) -> list[str]:
        remarks = []
        if self.misfit > 2.0:
            remarks.append(
                f"What is left of the error is {self.misfit:.1f} times what the uncertainty of the "
                "sensors explains: the model or the test has something that these parameters do "
                "not cover, and their sigma does not count it."
            )
        by_steps = [p.name for p in self.parameters if p.derivatives != "core"]
        if by_steps:
            remarks.append(f"Derivatives by finite differences: {', '.join(by_steps)}.")
        return remarks


def _error_table(comparisons: Mapping[str, Comparison]) -> str:
    """The errors per sensor and case, those of each case, and those of all, side by side."""
    first = next(iter(comparisons.values()))
    rows: list[tuple[str | None, str | None]] = []
    for case in first.cases:
        rows += [(c, s) for c, s in first.pairs() if c == case]
        rows.append((case, None))
    if len(first.cases) > 1:
        rows.append((None, None))
    named = [(case or "(all)", sensor or "(all)") for case, sensor in rows]
    wide = [max(map(len, column)) for column in zip(("Case", "Sensor"), *named, strict=True)]
    lines = [
        f"{'':<{wide[0] + wide[1] + 10}}" + "".join(f"  {name:^31}" for name in comparisons),
        f"{'Case':<{wide[0]}} {'Sensor':<{wide[1]}} {'readings':>8}"
        + "".join(f"  {'mean':>7} {'std':>7} {'rms':>7} {'worst':>7}" for _ in comparisons),
    ]
    for (case, sensor), chosen in zip(named, rows, strict=True):
        line = f"{case:<{wide[0]}} {sensor:<{wide[1]}} {first.errors(*chosen).readings:8d}"
        for comparison in comparisons.values():
            _, mean, std, rms, worst = comparison.errors(*chosen)
            line += f"  {mean:+z7.2f} {std:7.2f} {rms:7.2f} {worst:+z7.2f}"
        lines.append(line)
    return "\n".join(line.rstrip() for line in lines if line.strip())
