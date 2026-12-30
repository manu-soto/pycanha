"""What a verification case is, how its results are judged and how they are reported.

A tolerance is never tuned to a result. It comes from one of these, fixed before
the case runs:

* the rounding of a published figure (:func:`published`);
* the tolerance the solver was asked for (:func:`exact`), where the discrete
  problem has the same answer as the continuous one;
* the change between the two finest meshes (:func:`converging`), which for a
  second-order method is three times the error left in the finest one;
* the number of rays (:func:`traced`): four standard errors, with at most the
  share of the area that a tessellated curved surface loses on top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from scipy.optimize import brentq

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

#: Standard errors a traced result may be away from its reference.
STANDARD_ERRORS = 4.0
#: How far the observed order of convergence may be from the theoretical one.
ORDER_TOLERANCE = 0.25


@dataclass(frozen=True)
class Check:
    """One number of a case against its reference, with the largest error accepted."""

    quantity: str
    value: float
    reference: float
    tolerance: float
    unit: str = ""
    basis: str = ""

    @property
    def error(self) -> float:
        return self.value - self.reference

    @property
    def passed(self) -> bool:
        return math.isfinite(self.value) and abs(self.error) <= self.tolerance


@dataclass(frozen=True)
class Case:
    """A problem with a known answer.

    ``run`` solves it, with the given rays per surface where it traces, and
    returns its checks.
    """

    name: str
    title: str
    source: str
    run: Callable[[int], list[Check]]
    needs_gpu: bool = False


@dataclass
class Outcome:
    """What came of running one case."""

    case: Case
    checks: list[Check] = field(default_factory=list)
    skipped: str = ""
    error: str = ""

    @property
    def status(self) -> str:
        if self.skipped:
            return "skipped"
        if self.error or not self.checks:
            return "error"
        return "passed" if all(check.passed for check in self.checks) else "FAILED"


def published(quantity: str, value: float, reference: float, half_digit: float, unit: str) -> Check:
    """Against a published figure, to half a unit of its last digit."""
    return Check(quantity, value, reference, half_digit, unit, "rounding of the published figure")


def exact(quantity: str, value: float, reference: float, tolerance: float, unit: str) -> Check:
    """Against an answer the discrete problem shares, to the tolerance of the solver."""
    return Check(quantity, value, reference, tolerance, unit, "tolerance of the solver")


def converging(
    quantity: str, values: Sequence[float], reference: float, unit: str, *, order: float = 2.0
) -> list[Check]:
    """Against an exact solution, on meshes (or time steps) each twice as fine as the last."""
    before, last = values[-2:]
    errors = abs(before - reference), abs(last - reference)
    observed = math.log2(errors[0] / errors[1]) if min(errors) > 0.0 else math.nan
    return [
        Check(quantity, last, reference, abs(last - before), unit, "change of the last refinement"),
        Check(f"{quantity}: order", observed, order, ORDER_TOLERANCE, "", "order of the method"),
    ]


def extrapolated(values: Sequence[float]) -> float:
    """Richardson's extrapolation of the last two values of a second-order method."""
    before, last = values[-2:]
    return last + (last - before) / 3.0


def traced(
    quantity: str,
    value: float,
    reference: float,
    standard_error: float,
    unit: str = "",
    *,
    tessellation: float = 0.0,
) -> Check:
    """Against an exact solution, to four standard errors of the rays.

    ``tessellation`` is the share of the area a curved surface loses when it is
    cut into flat triangles, 0 for flat geometry.
    """
    tolerance = STANDARD_ERRORS * standard_error + tessellation * abs(reference)
    basis = "4 standard errors" + (" + tessellation" if tessellation else "")
    return Check(quantity, value, reference, tolerance, unit, basis)


def root(function: Callable[[float], float], low: float, high: float) -> float:
    """Where ``function`` is zero between ``low`` and ``high``, to round-off."""
    return cast("float", brentq(function, low, high, xtol=1e-12))


def run_case(case: Case, rays: int, *, gpu: bool) -> Outcome:
    """Run one case; a case that raises is reported, so the others still run."""
    if case.needs_gpu and not gpu:
        return Outcome(case, skipped="no ray-tracing device")
    try:
        return Outcome(case, case.run(rays))
    except Exception as error:
        return Outcome(case, error=f"{type(error).__name__}: {error}")


def report(outcomes: Sequence[Outcome]) -> str:
    """The outcomes as a Markdown table, one row per check."""
    lines = [
        "| Case | Quantity | pycanha | Reference | Error | Accepted | |",
        "|---|---|---|---|---|---|---|",
    ]
    for outcome in outcomes:
        name = f"`{outcome.case.name}`"
        if outcome.skipped or outcome.error:
            lines.append(
                f"| {name} | {outcome.skipped or outcome.error} | | | | | {outcome.status} |"
            )
        for check in outcome.checks:
            unit = f" {check.unit}" if check.unit else ""
            lines.append(
                f"| {name} | {check.quantity} | {check.value:.6g}{unit} "
                f"| {check.reference:.6g}{unit} | {check.error:+.1e} | {check.tolerance:.1e} "
                f"| {'ok' if check.passed else '**no**'} |"
            )
    return "\n".join(lines)
