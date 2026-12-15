"""Uncertain parameters: the range of a model parameter and the law it is drawn from.

A range is an inaccuracy around the parameter's nominal value, given the way the
typical inaccuracies of ECSS-E-HB-31-03A section 6.5 are: ``plus`` above the
nominal value and ``minus`` below it, either absolute or as a fraction of the
nominal value.

Every law is written in a standardised variable ``t`` whose values -1 and +1
are the two ends of the range. One draw of ``t`` therefore moves every
parameter of a group to the same place in its own range, which is how the
parameters that rest on one physical hypothesis are varied together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np
from scipy import special

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

__all__ = ["Distribution", "Nature", "UncertainParameter"]


class Distribution(StrEnum):
    """The law a parameter is drawn from in a Monte Carlo analysis."""

    NORMAL = "normal"
    """Normal; the ends of the range lie ``sigma_level`` standard deviations away."""

    UNIFORM = "uniform"
    """Uniform over the range."""

    TRIANGULAR = "triangular"
    """Triangular over the range, peaked at the nominal value."""


class Nature(StrEnum):
    """How a specific uncertainty enters equation 6-1 of ECSS-E-HB-31-03A."""

    STATISTICAL = "statistical"
    """Combined in quadrature (root sum square) with the other statistical ones."""

    SYSTEMATIC = "systematic"
    """Added algebraically."""


@dataclass(frozen=True)
class UncertainParameter:
    """A parameter of the model (``ThermalModel.parameters``) and its range.

    The range is ``[nominal - minus, nominal + plus]``; with ``relative`` the two
    amounts are fractions of the nominal value (``plus=0.1`` is +10 %). The
    nominal value is the one the model holds when an analysis starts.

    ``distribution`` and ``sigma_level`` set the law of a Monte Carlo draw. For
    the normal law the ends of the range are ``sigma_level`` standard
    deviations from the nominal value: the typical values of Table 6-2 of
    ECSS-E-HB-31-03A are "roughly consistent with a 2-sigma confidence
    interval", hence the default of 2. A range with ``plus`` and ``minus``
    different is drawn from the law split at the nominal value, each side
    scaled to its own amount.

    ``nature`` says how the parameter's specific uncertainty is combined by
    equation 6-1. Parameters with the same ``group`` rest on one hypothesis
    (the same contact conductance by similarity on every unit, say): they are
    varied together, as one item of the sensitivity analysis, and drawn
    together in a Monte Carlo analysis. The members of a group must have the
    same nature.

    With ``reciprocal`` the range applies to ``1 / value``: a range given on a
    contact resistance, as Table 6-2 does, for a parameter that is the
    conductance. ``lower`` and ``upper`` bound the value itself (an
    emissivity stays in [0, 1]): a draw is taken from the law truncated there,
    and an end of the range beyond a bound is moved to the bound.
    """

    name: str
    plus: float
    minus: float | None = None
    relative: bool = False
    distribution: Distribution | str = Distribution.NORMAL
    sigma_level: float = 2.0
    nature: Nature | str = Nature.STATISTICAL
    group: str | None = None
    reciprocal: bool = False
    lower: float | None = None
    upper: float | None = None
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "distribution", Distribution(self.distribution))
        object.__setattr__(self, "nature", Nature(self.nature))
        if self.minus is None:
            object.__setattr__(self, "minus", self.plus)
        if not self.name:
            msg = "UncertainParameter: the parameter name is empty"
            raise ValueError(msg)
        for label, amount in (("plus", self.plus), ("minus", self.minus)):
            if amount is None or not math.isfinite(amount) or amount < 0.0:
                msg = f"UncertainParameter {self.name!r}: {label} must be a finite amount >= 0"
                raise ValueError(msg)
        if not (math.isfinite(self.sigma_level) and self.sigma_level > 0.0):
            msg = f"UncertainParameter {self.name!r}: sigma_level must be > 0"
            raise ValueError(msg)
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            msg = f"UncertainParameter {self.name!r}: lower is above upper"
            raise ValueError(msg)
        if self.group == "":
            msg = f"UncertainParameter {self.name!r}: the group name is empty (None for none)"
            raise ValueError(msg)

    @property
    def below(self) -> float:
        """The amount of the range below the nominal value (``minus``, or ``plus`` if unset)."""
        return self.plus if self.minus is None else self.minus

    @property
    def law(self) -> Distribution:
        """``distribution`` as a :class:`Distribution`."""
        return Distribution(self.distribution)

    @property
    def kind(self) -> Nature:
        """``nature`` as a :class:`Nature`."""
        return Nature(self.nature)

    def at(self, nominal: float) -> Range:
        """The range around the nominal value ``nominal``."""
        return Range.of(self, nominal)


def _cdf(law: Distribution, sigma_level: float, t: NDArray[np.float64]) -> NDArray[np.float64]:
    if law is Distribution.NORMAL:
        return np.asarray(special.ndtr(sigma_level * t), dtype=np.float64)
    c = np.clip(t, -1.0, 1.0)
    if law is Distribution.UNIFORM:
        return np.asarray(0.5 * (c + 1.0), dtype=np.float64)
    return np.asarray(
        np.where(c < 0.0, 0.5 * (c + 1.0) ** 2, 1.0 - 0.5 * (1.0 - c) ** 2), dtype=np.float64
    )


def _ppf(law: Distribution, sigma_level: float, u: NDArray[np.float64]) -> NDArray[np.float64]:
    if law is Distribution.NORMAL:
        return np.asarray(special.ndtri(u), dtype=np.float64) / sigma_level
    if law is Distribution.UNIFORM:
        return np.asarray(2.0 * u - 1.0, dtype=np.float64)
    low = np.sqrt(2.0 * np.clip(u, 0.0, 0.5)) - 1.0
    high = 1.0 - np.sqrt(2.0 * np.clip(1.0 - u, 0.0, 0.5))
    return np.asarray(np.where(u < 0.5, low, high), dtype=np.float64)


def _check_nominal(parameter: UncertainParameter, nominal: float) -> None:
    name = parameter.name
    if not math.isfinite(nominal):
        msg = f"parameter {name!r}: the nominal value {nominal} is not finite"
        raise ValueError(msg)
    if parameter.lower is not None and nominal < parameter.lower:
        msg = f"parameter {name!r}: the nominal value {nominal} is below lower={parameter.lower}"
        raise ValueError(msg)
    if parameter.upper is not None and nominal > parameter.upper:
        msg = f"parameter {name!r}: the nominal value {nominal} is above upper={parameter.upper}"
        raise ValueError(msg)
    if parameter.reciprocal and nominal <= 0.0:
        msg = f"parameter {name!r}: a reciprocal range needs a nominal value > 0"
        raise ValueError(msg)


@dataclass(frozen=True)
class Range:
    """A parameter's range at its nominal value, as an analysis uses it.

    ``center``, ``up`` and ``down`` are on the quantity the range is given on:
    the value itself, or its reciprocal. ``t_low`` and ``t_high`` are the
    limits the bounds (and, for a reciprocal, the sign) put on the
    standardised variable.
    """

    parameter: UncertainParameter
    nominal: float
    center: float
    up: float
    down: float
    t_low: float
    t_high: float

    @classmethod
    def of(cls, parameter: UncertainParameter, nominal: float) -> Range:
        _check_nominal(parameter, nominal)
        center = 1.0 / nominal if parameter.reciprocal else nominal
        scale = abs(center) if parameter.relative else 1.0
        up = parameter.plus * scale
        down = parameter.below * scale
        if parameter.reciprocal and down >= center:
            msg = (
                f"parameter {parameter.name!r}: the range of 1/value reaches zero "
                f"(minus is {down / center:.0%} of it)"
            )
            raise ValueError(msg)
        unbounded = cls(parameter, nominal, center, up, down, -math.inf, math.inf)
        t_low, t_high = unbounded.limits()
        return cls(parameter, nominal, center, up, down, t_low, t_high)

    def limits(self) -> tuple[float, float]:
        """The limits the bounds of the parameter put on the standardised variable."""
        p = self.parameter
        t_low, t_high = -math.inf, math.inf
        if not p.reciprocal:
            if p.lower is not None:
                t_low = self.t_of(p.lower)
            if p.upper is not None:
                t_high = self.t_of(p.upper)
            return t_low, t_high
        # The ranged quantity 1 / value stays > 0; the value falls as it rises, so
        # a lower bound on the value caps the standardised variable.
        if self.down > 0.0:
            t_low = -self.center / self.down
        if p.lower is not None and p.lower > 0.0:
            t_high = self.t_of(1.0 / p.lower)
        if p.upper is not None:
            t_low = max(t_low, self.t_of(1.0 / p.upper))
        return t_low, t_high

    def t_of(self, q: float) -> float:
        """The standardised variable at which the ranged quantity is ``q``."""
        d = q - self.center
        if d >= 0.0:
            return d / self.up if self.up > 0.0 else (0.0 if d == 0.0 else math.inf)
        return d / self.down if self.down > 0.0 else -math.inf

    def value(self, t: ArrayLike) -> NDArray[np.float64]:
        """The parameter's value at the standardised variable ``t``."""
        tt = np.asarray(t, dtype=np.float64)
        q = self.center + np.where(tt >= 0.0, tt * self.up, tt * self.down)
        if self.parameter.reciprocal:
            return np.asarray(1.0 / q, dtype=np.float64)
        return np.asarray(q, dtype=np.float64)

    def ends(self) -> tuple[float, float]:
        """The values at the two ends of the range, ``t = -1`` and ``t = +1``, within the bounds."""
        lo = float(self.value(np.clip(-1.0, self.t_low, self.t_high)))
        hi = float(self.value(np.clip(1.0, self.t_low, self.t_high)))
        return lo, hi

    def half_width(self) -> float:
        """Half the width of the range in the parameter's own units."""
        lo = float(self.value(-1.0))
        hi = float(self.value(1.0))
        return 0.5 * abs(hi - lo)

    def draw(self, u: ArrayLike) -> NDArray[np.float64]:
        """Values for probabilities ``u`` in [0, 1) of the law truncated at the bounds."""
        law = self.parameter.law
        k = self.parameter.sigma_level
        f_low = float(_cdf(law, k, np.asarray(self.t_low)))
        f_high = float(_cdf(law, k, np.asarray(self.t_high)))
        uu = f_low + np.asarray(u, dtype=np.float64) * (f_high - f_low)
        t = np.clip(_ppf(law, k, uu), self.t_low, self.t_high)
        return self.value(t)


@dataclass(frozen=True)
class Item:
    """One item of a sensitivity analysis: a parameter alone, or a group of them."""

    name: str
    members: tuple[int, ...]
    nature: Nature


def items_of(parameters: Sequence[UncertainParameter]) -> tuple[Item, ...]:
    """The items of a list of parameters, in the order they first appear."""
    names = [p.name for p in parameters]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        msg = f"parameters given more than once: {repeated}"
        raise ValueError(msg)
    members: dict[str, list[int]] = {}
    natures: dict[str, Nature] = {}
    for index, p in enumerate(parameters):
        key = p.group if p.group is not None else p.name
        if p.group is not None and p.group in names:
            msg = f"group {p.group!r} has the name of a parameter"
            raise ValueError(msg)
        if key in natures and natures[key] is not p.kind:
            msg = f"group {key!r} mixes statistical and systematic parameters"
            raise ValueError(msg)
        natures[key] = p.kind
        members.setdefault(key, []).append(index)
    return tuple(Item(key, tuple(idx), natures[key]) for key, idx in members.items())
