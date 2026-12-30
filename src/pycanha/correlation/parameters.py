"""The parameters a correlation adjusts, each between two bounds."""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["FitParameter"]


@dataclass(frozen=True)
class FitParameter:
    """A parameter of the model (``ThermalModel.parameters``) and the bounds it is fitted between.

    The fit starts from the value the model holds. The bounds say what is known
    of the parameter without the test, and the answer uses them twice: the fit
    never leaves them, and a parameter counts as determined when the test leaves
    it much better known than its bounds do. Give a range you would defend, not
    one that is only wide enough.

    With ``log`` the fit works on the logarithm of the value, so that half and
    double are equally far: for a conductance known only to a factor. The lower
    bound must then be above zero.
    """

    name: str
    lower: float
    upper: float
    log: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            msg = "FitParameter: the parameter name is empty"
            raise ValueError(msg)
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            msg = f"FitParameter {self.name!r}: the bounds must be finite"
            raise ValueError(msg)
        if not self.lower < self.upper:
            msg = f"FitParameter {self.name!r}: lower must be below upper"
            raise ValueError(msg)
        if self.log and self.lower <= 0.0:
            msg = f"FitParameter {self.name!r}: a logarithmic range needs lower > 0"
            raise ValueError(msg)

    # The fit works on a position in the range: -1 at the lower bound, +1 at the upper.

    @property
    def _range(self) -> tuple[float, float]:
        """The centre and the half-width of the range, of the logarithm when ``log``."""
        low, high = self.lower, self.upper
        if self.log:
            low, high = math.log(low), math.log(high)
        return 0.5 * (low + high), 0.5 * (high - low)

    def position(self, value: float) -> float:
        """Where ``value`` is in the range: -1 at the lower bound, +1 at the upper."""
        center, half = self._range
        return ((math.log(value) if self.log else value) - center) / half

    def value(self, position: float) -> float:
        """The value at a position in the range, never outside the bounds."""
        center, half = self._range
        value = center + position * half
        return min(max(math.exp(value) if self.log else value, self.lower), self.upper)

    def slope(self, position: float) -> float:
        """The derivative of the value with respect to the position."""
        half = self._range[1]
        return half * self.value(position) if self.log else half
