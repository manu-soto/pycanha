"""Which parameters the readings of a test determine, and which they leave open.

The question is answered from the derivatives of the readings with respect to
the parameters, each reading weighed by the uncertainty of its sensor and each
parameter measured in half-widths of its range. The bounds count as knowledge
from before the test, that of a uniform law between them, whose standard
deviation is the half-width over the square root of 3. With ``S`` the weighed
derivatives, the covariance of what is known after the test is
``(S^T S + 3 I)^-1``: that of least squares where the readings speak, and that
of the bounds where they do not. It is first order, at one set of values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from .parameters import FitParameter

__all__ = ["Entangled", "Identifiability"]

#: The inverse variance of a uniform law on [-1, 1].
_RANGE = 3.0
#: A variance below it is the rounding of the covariance.
_NEGLIGIBLE = 1e-14
#: How much of the largest change that goes unnoticed an example of one has to be.
_MOST = 0.9


@dataclass(frozen=True)
class Entangled:
    """Parameters the readings only see together.

    Each of them moves the sensors, but what one does another undoes.
    ``trade_off`` is an example: changes of these parameters, and of any other
    that has to follow them, that made at once move the readings by less than
    their uncertainty, to first order. To tell the parameters apart, fix one of
    them, narrow its bounds or add a sensor between them.
    """

    parameters: tuple[str, ...]
    trade_off: Mapping[str, float]


@dataclass(frozen=True)
class Identifiability:
    """What the readings of a test say of each parameter, around ``values``.

    ``sigma`` is the standard deviation each parameter is known to after the
    test, and ``correlation`` the correlation between them. ``range_left`` is
    ``sigma`` over the standard deviation the bounds alone gave: near 0 for a
    parameter the test determines, 1 for one it says nothing of. A parameter
    counts as determined up to ``threshold``.

    Of the others, those in ``unseen`` would stay open even if every other one
    were known. The rest are in one of the groups of ``entangled``, together
    with the parameters that hide them.
    """

    parameters: tuple[str, ...]
    values: NDArray[np.float64]
    sigma: NDArray[np.float64]
    range_left: NDArray[np.float64]
    correlation: NDArray[np.float64]
    threshold: float
    unseen: tuple[str, ...]
    entangled: tuple[Entangled, ...]

    @property
    def determined(self) -> tuple[str, ...]:
        """The parameters the test determines."""
        return tuple(
            name
            for name, left in zip(self.parameters, self.range_left, strict=True)
            if left <= self.threshold
        )

    def verdict(self, name: str) -> str:
        """What the test says of one parameter, in words."""
        if name in self.determined:
            return "determined"
        if name in self.unseen:
            return "not seen by the sensors"
        others = [
            other
            for group in self.entangled
            if name in group.parameters
            for other in group.parameters
            if other != name
        ]
        return f"not told apart from {', '.join(others)}"

    def notes(self) -> list[str]:
        """An example of what goes unnoticed, for each group of ``entangled``."""
        return [
            "The sensors do not notice this change, made at once: "
            + ", ".join(f"{name} {change:+.3g}" for name, change in group.trade_off.items())
            + "."
            for group in self.entangled
        ]

    def __str__(self) -> str:
        width = max(len("parameter"), *map(len, self.parameters))
        lines = [f"{'parameter':<{width}} {'value':>11} {'1 sigma':>9} {'range left':>10}"]
        for i, name in enumerate(self.parameters):
            lines.append(
                f"{name:<{width}} {self.values[i]:11.5g} {self.sigma[i]:9.2g} "
                f"{self.range_left[i]:10.1%}  {self.verdict(name)}"
            )
        return "\n".join([*lines, *self.notes()])


def identify(
    parameters: Sequence[FitParameter],
    positions: NDArray[np.float64],
    weighed: NDArray[np.float64],
    threshold: float,
) -> Identifiability:
    """The answer from ``weighed``, the derivatives of the readings over their uncertainty
    with respect to the position of each parameter in its range."""
    # As many rows as parameters say the same as one per reading.
    weighed = np.linalg.qr(weighed, mode="r")
    covariance = _covariance(weighed)
    deviation = np.sqrt(np.diag(covariance))
    left = deviation * np.sqrt(_RANGE)
    # What would be left of the range of each one if all the others were known.
    alone = np.sqrt(_RANGE / (np.sum(weighed**2, axis=0) + _RANGE))
    names = [p.name for p in parameters]
    slopes = np.array([p.slope(u) for p, u in zip(parameters, positions, strict=True)])

    groups: list[set[int]] = []
    for i in np.flatnonzero((left > threshold) & (alone <= threshold)):
        group = {int(i), *_needed(int(i), covariance, threshold)}
        apart = [other for other in groups if not other & group]
        groups = [*apart, group.union(*(other for other in groups if other & group))]

    entangled = []
    for group in sorted(groups, key=min):
        members = sorted(group)
        change = slopes * _unnoticed(members, weighed, covariance)
        entangled.append(
            Entangled(
                tuple(names[i] for i in members),
                {names[i]: float(change[i]) for i in np.flatnonzero(change)},
            )
        )
    return Identifiability(
        parameters=tuple(names),
        values=np.array([p.value(u) for p, u in zip(parameters, positions, strict=True)]),
        sigma=deviation * np.abs(slopes),
        range_left=left,
        correlation=covariance / np.outer(deviation, deviation),
        threshold=threshold,
        unseen=tuple(names[i] for i in np.flatnonzero(alone > threshold)),
        entangled=tuple(entangled),
    )


def _covariance(weighed: NDArray[np.float64]) -> NDArray[np.float64]:
    """``(S^T S + 3 I)^-1``."""
    # From the singular values of S: S^T S would lose half of the digits.
    count = weighed.shape[1]
    square = np.vstack([weighed, np.zeros((count, count))])
    _, singular, directions = np.linalg.svd(square, full_matrices=False)
    return np.asarray((directions.T / (singular**2 + _RANGE)) @ directions, dtype=float)


def _unnoticed(
    members: list[int], weighed: NDArray[np.float64], covariance: NDArray[np.float64]
) -> NDArray[np.float64]:
    """A change of the positions of ``members`` that moves the readings by less than their
    uncertainty, with as few of the other parameters as it takes for it to be a large one."""
    lead = members[int(np.argmax(np.diag(covariance)[members]))]
    effect = np.linalg.norm(weighed, axis=0) * np.abs(covariance[lead])
    others = [int(i) for i in np.argsort(-effect) if i not in members]
    free = list(members)
    while True:
        # That of the members and the others taken so far, with the rest as they are.
        among = _covariance(weighed[:, free])[free.index(lead)]
        largest = np.sqrt(among[free.index(lead)])
        if not others or largest >= _MOST * np.sqrt(covariance[lead, lead]):
            break
        free.append(others.pop(0))
    change = np.zeros(len(covariance))
    change[free] = among / largest
    return change


def _needed(i: int, covariance: NDArray[np.float64], threshold: float) -> list[int]:
    """The parameters that have to be known for ``i`` to be determined, the most telling first."""
    rest = covariance.copy()
    known: list[int] = []
    while np.sqrt(_RANGE * rest[i, i]) > threshold and len(known) < len(rest) - 1:
        # How much of the variance of i goes away with each of the others known.
        variance = np.diag(rest).copy()
        variance[[i, *known]] = 0.0
        open_ones = variance > _NEGLIGIBLE
        gain = np.divide(rest[i] ** 2, variance, out=np.zeros(len(rest)), where=open_ones)
        best = int(np.argmax(gain))
        if gain[best] == 0.0:
            break
        known.append(best)
        rest = rest - np.outer(rest[:, best], rest[best]) / rest[best, best]
    return known
