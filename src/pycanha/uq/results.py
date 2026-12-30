"""Results of the uncertainty analyses: sensitivity, classical (eq. 6-1), Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .ecss import combine
from .parameters import Nature

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

__all__ = ["Classical", "Kmo", "Linearity", "MonteCarlo", "Sensitivity", "SurrogateCheck"]


class Kmo(NamedTuple):
    """A key model output: a quantity of one node.

    ``quantity`` is ``"T"`` for a steady temperature, ``"T_max"`` and ``"T_min"``
    for the highest and lowest temperature of a transient over its window.
    ``node`` is the node's number, or ``"panel:12"`` for node 12 of submodel
    ``panel``.
    """

    quantity: str
    node: int | str


def _index(kmos: tuple[Kmo, ...], quantity: str, node: int | str) -> int:
    try:
        return kmos.index(Kmo(quantity, node))
    except ValueError:
        msg = f"no key model output {quantity} of node {node}"
        raise KeyError(msg) from None


@dataclass(frozen=True)
class Sensitivity:
    """Specific uncertainties: the change of each key model output when one
    item (a parameter, or a group varied together) is at an end of its range.

    ``plus[j]`` is the change with item ``j`` at the upper end of its range and
    ``minus[j]`` at the lower end (rows: items, columns: :attr:`kmos`).
    ``method`` is ``"derivative"`` (the first-order change from the
    derivatives, see :attr:`derivative_sources`) or ``"direct"`` (the model
    solved again at each end). ``minus_values`` and ``plus_values`` are the
    parameter values at the two ends.
    """

    kmos: tuple[Kmo, ...]
    items: tuple[str, ...]
    natures: tuple[Nature, ...]
    parameters: tuple[str, ...]
    nominal: NDArray[np.float64]
    plus: NDArray[np.float64]
    minus: NDArray[np.float64]
    method: str
    minus_values: NDArray[np.float64]
    plus_values: NDArray[np.float64]
    derivative_sources: Mapping[str, str] = field(default_factory=dict)

    def index(self, quantity: str, node: int | str) -> int:
        """Column of a key model output."""
        return _index(self.kmos, quantity, node)

    def increase(self) -> NDArray[np.float64]:
        """Per item and output, the largest rise of the two ends (0 if neither rises)."""
        return np.maximum(0.0, np.maximum(self.plus, self.minus))

    def decrease(self) -> NDArray[np.float64]:
        """Per item and output, the largest fall of the two ends, as a positive amount."""
        return np.maximum(0.0, -np.minimum(self.plus, self.minus))

    def magnitude(self) -> NDArray[np.float64]:
        """Per item and output, the largest change of the two ends in either direction."""
        return np.maximum(np.abs(self.plus), np.abs(self.minus))

    def ranking(self, quantity: str, node: int | str) -> list[tuple[str, float, float]]:
        """Items by decreasing effect on one output: (item, change at +, change at -)."""
        col = self.index(quantity, node)
        order = np.argsort(-self.magnitude()[:, col], kind="stable")
        return [(self.items[j], float(self.plus[j, col]), float(self.minus[j, col])) for j in order]


@dataclass(frozen=True)
class Classical:
    """Classical uncertainty analysis (ECSS-E-HB-31-03A section 6.3).

    Equation 6-1 per key model output: the statistical items in quadrature, the
    systematic ones added. ``symmetric`` takes each item's largest change in
    either direction, as the equation is written. Because the equation squares
    the contributions and so does not tell rises from falls, the handbook also
    names the approach of grouping the "positive" and the "negative"
    contributors: ``upper`` is the rise (each item's largest rise) and
    ``lower`` the fall, as a positive amount.
    """

    sensitivity: Sensitivity
    upper: NDArray[np.float64]
    lower: NDArray[np.float64]
    symmetric: NDArray[np.float64]

    @classmethod
    def from_sensitivity(cls, sensitivity: Sensitivity) -> Classical:
        stat = np.array([n is Nature.STATISTICAL for n in sensitivity.natures], dtype=bool)
        syst = ~stat
        up = sensitivity.increase()
        down = sensitivity.decrease()
        both = sensitivity.magnitude()
        return cls(
            sensitivity=sensitivity,
            upper=combine(up[stat], up[syst]),
            lower=combine(down[stat], down[syst]),
            symmetric=combine(both[stat], both[syst]),
        )

    @property
    def kmos(self) -> tuple[Kmo, ...]:
        return self.sensitivity.kmos

    @property
    def nominal(self) -> NDArray[np.float64]:
        return self.sensitivity.nominal

    def shares(self) -> NDArray[np.float64]:
        """Each statistical item's share of the root sum square (rows: items).

        The square of its largest change over the sum of the squares; 0 for a
        systematic item and for an output nothing moves.
        """
        s = self.sensitivity
        stat = np.array([n is Nature.STATISTICAL for n in s.natures], dtype=bool)
        sq = np.where(stat[:, None], s.magnitude() ** 2, 0.0)
        total = np.sum(sq, axis=0)
        shares = np.divide(sq, total, out=np.zeros_like(sq), where=total > 0.0)
        return np.asarray(shares, dtype=np.float64)

    def summary(self) -> str:
        """A text table: per output the nominal value, the rise, the fall and eq. 6-1."""
        lines = [f"{'output':>16} {'nominal':>12} {'+rise':>10} {'-fall':>10} {'eq 6-1':>10}"]
        for col, kmo in enumerate(self.kmos):
            name = f"{kmo.quantity}[{kmo.node}]"
            lines.append(
                f"{name:>16} {self.nominal[col]:12.4f} {self.upper[col]:10.4f} "
                f"{self.lower[col]:10.4f} {self.symmetric[col]:10.4f}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class Linearity:
    """The derivative route against direct solves at the ends of every range.

    ``error_plus`` and ``error_minus`` are first-order change minus direct change
    (rows: items, columns: outputs). A large error marks a parameter whose
    effect is not linear over its range (radiation at large changes, a
    thermostat that switches, a load that saturates), where the first-order
    sensitivity, and a Monte Carlo analysis on the linear response, do not
    hold.
    """

    derivative: Sensitivity
    direct: Sensitivity

    @property
    def error_plus(self) -> NDArray[np.float64]:
        return np.asarray(self.derivative.plus - self.direct.plus, dtype=np.float64)

    @property
    def error_minus(self) -> NDArray[np.float64]:
        return np.asarray(self.derivative.minus - self.direct.minus, dtype=np.float64)

    def max_error(self) -> NDArray[np.float64]:
        """Per item, the largest absolute error over both ends and every output."""
        e = np.maximum(np.abs(self.error_plus), np.abs(self.error_minus))
        return np.max(e, axis=1) if e.size else np.zeros(len(self.derivative.items))

    def nonlinear(self, tolerance: float) -> tuple[str, ...]:
        """The items whose largest error exceeds ``tolerance``."""
        worst = self.max_error()
        return tuple(
            name for name, e in zip(self.derivative.items, worst, strict=True) if e > tolerance
        )


@dataclass(frozen=True)
class SurrogateCheck:
    """Linear response against direct solves on some of the Monte Carlo samples."""

    samples: NDArray[np.int64]
    linear: NDArray[np.float64]
    direct: NDArray[np.float64]

    @property
    def error(self) -> NDArray[np.float64]:
        """Linear minus direct, per checked sample and output."""
        return np.asarray(self.linear - self.direct, dtype=np.float64)

    def max_error(self) -> NDArray[np.float64]:
        """Per output, the largest absolute error over the checked samples."""
        return np.asarray(np.nanmax(np.abs(self.error), axis=0), dtype=np.float64)


def _as_limits(limit: ArrayLike, m: int) -> NDArray[np.float64]:
    arr = np.asarray(limit, dtype=np.float64)
    return np.broadcast_to(arr, (m,)) if arr.ndim == 0 else arr


@dataclass(frozen=True)
class MonteCarlo:
    """Stochastic uncertainty analysis (ECSS-E-HB-31-03A section 6.4).

    ``samples`` holds the key model outputs of every draw (rows: draws,
    columns: :attr:`kmos`) and ``values`` the parameter values drawn. A draw
    the model could not solve is a row of NaN, counted in ``failed`` and left
    out of every statistic. ``evaluator`` is ``"linear"`` (the first-order
    response from the derivatives) or ``"direct"`` (the model solved for each
    draw); ``check`` compares the two on some draws of a linear analysis.
    """

    kmos: tuple[Kmo, ...]
    nominal: NDArray[np.float64]
    samples: NDArray[np.float64]
    parameters: tuple[str, ...]
    values: NDArray[np.float64]
    evaluator: str
    sampling: str
    seed: int | None
    failed: int = 0
    check: SurrogateCheck | None = None
    derivative_sources: Mapping[str, str] = field(default_factory=dict)

    def index(self, quantity: str, node: int | str) -> int:
        """Column of a key model output."""
        return _index(self.kmos, quantity, node)

    @property
    def _ok(self) -> NDArray[np.float64]:
        return self.samples[np.all(np.isfinite(self.samples), axis=1)]

    @property
    def count(self) -> int:
        """Draws solved."""
        return int(self._ok.shape[0])

    @property
    def mean(self) -> NDArray[np.float64]:
        return np.asarray(np.mean(self._ok, axis=0), dtype=np.float64)

    @property
    def std(self) -> NDArray[np.float64]:
        return np.asarray(np.std(self._ok, axis=0, ddof=1), dtype=np.float64)

    def percentile(self, q: float) -> NDArray[np.float64]:
        """The ``q``-th percentile (0 to 100) of every output."""
        return np.asarray(np.percentile(self._ok, q, axis=0), dtype=np.float64)

    def uncertainty(
        self, probability: float = 0.95
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(rise, fall) of every output against its nominal value at ``probability``.

        The rise is the ``probability`` percentile minus the nominal value; the
        fall is the nominal value minus the ``1 - probability`` percentile. For
        a transient, the rise of ``T_max`` is the hot uncertainty and the fall
        of ``T_min`` the cold one.
        """
        if not 0.5 < probability < 1.0:
            msg = "probability must be between 0.5 and 1"
            raise ValueError(msg)
        hi = self.percentile(100.0 * probability)
        lo = self.percentile(100.0 * (1.0 - probability))
        return hi - self.nominal, self.nominal - lo

    def percentile_interval(
        self, q: float, confidence: float = 0.95
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Distribution-free interval of the ``q``-th percentile at ``confidence``.

        From the order statistics of the draws (binomial), so it holds whatever
        the law of the output.  A side the draws are too few to bound at this
        confidence is infinite: for this two-sided interval at 95 % the 95th
        percentile needs 72 draws to have an upper end, the 99th 368.
        """
        from scipy import stats  # noqa: PLC0415 - scipy.stats is slow to import

        ok = np.sort(self._ok, axis=0)
        n = ok.shape[0]
        p = q / 100.0
        alpha = 1.0 - confidence
        lo_rank = int(stats.binom.ppf(alpha / 2.0, n, p))
        hi_rank = int(stats.binom.ppf(1.0 - alpha / 2.0, n, p)) + 1
        # Ranks 0 and n + 1: no draw is low, or high, enough.
        end = np.full((1, ok.shape[1]), np.inf)
        ranked = np.concatenate((-end, ok, end))
        return ranked[lo_rank], ranked[hi_rank]

    def probability_above(self, limit: ArrayLike) -> NDArray[np.float64]:
        """Share of the draws above ``limit`` (one value, or one per output)."""
        lim = _as_limits(limit, len(self.kmos))
        return np.asarray(np.mean(self._ok > lim, axis=0), dtype=np.float64)

    def probability_below(self, limit: ArrayLike) -> NDArray[np.float64]:
        """Share of the draws below ``limit`` (one value, or one per output)."""
        lim = _as_limits(limit, len(self.kmos))
        return np.asarray(np.mean(self._ok < lim, axis=0), dtype=np.float64)

    def summary(self, probability: float = 0.95) -> str:
        """A text table: per output the nominal value, mean, standard deviation, rise and fall."""
        rise, fall = self.uncertainty(probability)
        pct = f"P{round(100 * probability)}"
        head = (
            f"{'output':>16} {'nominal':>12} {'mean':>12} {'std':>9} "
            f"{pct + ' rise':>10} {'fall':>10}"
        )
        lines = [head]
        for col, kmo in enumerate(self.kmos):
            name = f"{kmo.quantity}[{kmo.node}]"
            lines.append(
                f"{name:>16} {self.nominal[col]:12.4f} {self.mean[col]:12.4f} "
                f"{self.std[col]:9.4f} {rise[col]:10.4f} {fall[col]:10.4f}"
            )
        tail = f"{self.count} draws ({self.evaluator}, {self.sampling}), {self.failed} failed"
        if self.check is not None and self.check.samples.size:
            worst = float(np.max(self.check.max_error()))
            tail += (
                f"; linear against direct on {self.check.samples.size} draws: max error {worst:.4g}"
            )
        lines.append(tail)
        return "\n".join(lines)
