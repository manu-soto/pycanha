"""What a test measured: the sensors, and their readings in each case.

Temperatures are in kelvin, as everywhere in pycanha.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = ["Sensor", "SteadyCase", "TransientCase"]


@dataclass(frozen=True)
class Sensor:
    """A temperature sensor and the node of the model it is compared with.

    ``node`` is a node number, ``"panel:12"`` for node 12 of submodel
    ``panel``, or a mapping of nodes to weights for a sensor that sits between
    nodes: it is compared with their weighted mean.

    ``sigma`` is one standard deviation [K] of the error each reading has on
    its own, independent of the others. ``bias`` is that of an error all the
    readings of the sensor share: its calibration, its mounting, its position.
    The difference matters in a long transient, where the first averages out
    over the readings and the second does not.
    """

    name: str
    node: int | str | Mapping[int | str, float]
    sigma: float
    bias: float = 0.0

    def __post_init__(self) -> None:
        if not self.name:
            msg = "Sensor: the name is empty"
            raise ValueError(msg)
        if not (math.isfinite(self.sigma) and self.sigma > 0.0):
            msg = f"sensor {self.name!r}: sigma must be > 0"
            raise ValueError(msg)
        if not (math.isfinite(self.bias) and self.bias >= 0.0):
            msg = f"sensor {self.name!r}: bias must be >= 0"
            raise ValueError(msg)
        given = [float(w) for w in self._given.values()]
        if not all(math.isfinite(w) and w >= 0.0 for w in given) or not sum(given) > 0.0:
            msg = f"sensor {self.name!r}: the weights must be >= 0, and one of them above"
            raise ValueError(msg)

    @property
    def _given(self) -> Mapping[int | str, float]:
        return self.node if isinstance(self.node, Mapping) else {self.node: 1.0}

    @property
    def weights(self) -> dict[int | str, float]:
        """The nodes and the share of each in the sensor's temperature; they add up to 1."""
        total = sum(self._given.values())
        return {node: weight / total for node, weight in self._given.items()}


@dataclass(frozen=True)
class SteadyCase:
    """A steady state of the test, such as a thermal balance phase.

    ``readings`` holds the temperature [K] of each sensor by name; a sensor
    left out, or NaN, was not read. The rest is what makes the case differ from
    the model as it is: values for ``parameters`` of the model, ``temperatures``
    [K] of boundary nodes (the shroud, an interface) and the ``heat`` [W]
    dissipated in nodes, in place of their QI. A value a formula of the model
    writes has to be given through a parameter of that formula.
    """

    name: str
    readings: Mapping[str, float]
    parameters: Mapping[str, float] = field(default_factory=dict)
    temperatures: Mapping[int | str, float] = field(default_factory=dict)
    heat: Mapping[int | str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_case(self)

    @property
    def table(self) -> dict[str, NDArray[np.float64]]:
        """The readings of each sensor as an array of one."""
        return {name: np.array([value], dtype=float) for name, value in self.readings.items()}


@dataclass(frozen=True)
class TransientCase:
    """A transient of the test, such as a cool-down or a transition between phases.

    ``readings`` holds an array per sensor with its temperature [K] at each of
    the ``times`` [s]; NaN where it was not read. The model runs from
    ``start_time`` (the first reading by default) to the last reading in steps
    of ``time_step``, and is compared at the times of the readings, between the
    outputs of the run by straight lines. The outputs are ``output_interval``
    apart; by default, the time between readings when they are evenly spaced,
    and ``time_step`` otherwise.

    The run starts from the temperatures the model holds, or from those in
    ``temperatures``, which here may be of any node. They are data of the case:
    the fit does not follow how a start temperature would change with the
    parameters. The rest is as in :class:`SteadyCase`.
    """

    name: str
    times: ArrayLike
    readings: Mapping[str, ArrayLike]
    time_step: float
    parameters: Mapping[str, float] = field(default_factory=dict)
    temperatures: Mapping[int | str, float] = field(default_factory=dict)
    heat: Mapping[int | str, float] = field(default_factory=dict)
    start_time: float | None = None
    output_interval: float | None = None

    def __post_init__(self) -> None:
        times = np.asarray(self.times, dtype=float)
        if times.ndim != 1 or not times.size or not np.all(np.isfinite(times)):
            msg = f"case {self.name!r}: times must be a list of finite times"
            raise ValueError(msg)
        if np.any(np.diff(times) <= 0.0):
            msg = f"case {self.name!r}: the times must increase"
            raise ValueError(msg)
        start = times[0] if self.start_time is None else self.start_time
        if not start <= times[0] or not start < times[-1]:
            msg = f"case {self.name!r}: start_time must be at or before the first reading, and "
            raise ValueError(msg + "before the last")
        for label, step in (
            ("time_step", self.time_step),
            ("output_interval", self.output_interval),
        ):
            if step is not None and not (math.isfinite(step) and step > 0.0):
                msg = f"case {self.name!r}: {label} must be > 0"
                raise ValueError(msg)
        for sensor, values in self.table.items():
            if values.shape != times.shape:
                msg = f"case {self.name!r}: {values.size} readings of {sensor!r} at {times.size} "
                raise ValueError(msg + "times")
        _check_case(self)

    @property
    def table(self) -> dict[str, NDArray[np.float64]]:
        """The readings of each sensor as an array, one per time."""
        return {name: np.asarray(values, dtype=float) for name, values in self.readings.items()}

    @property
    def run_times(self) -> tuple[float, float, float, float]:
        """Start, end, time step and output interval of the run."""
        times = np.asarray(self.times, dtype=float)
        start = float(times[0] if self.start_time is None else self.start_time)
        interval = self.output_interval
        if interval is None:
            interval = self.time_step
            gaps = np.diff(times, prepend=start)
            gaps = gaps[gaps > 0.0]
            step = float(gaps[0])
            steps = step / self.time_step
            # How far, in steps, the last output of whole steps would be from its reading.
            drift = abs(steps - round(steps)) * len(gaps)
            if np.allclose(gaps, step, rtol=1e-9) and drift < 0.01:
                # Of whole steps: the run would round a longer interval up to one more.
                interval = round(steps) * self.time_step
        return start, float(times[-1]), float(self.time_step), float(interval)


def _check_case(case: SteadyCase | TransientCase) -> None:
    if not case.name:
        msg = "a case needs a name"
        raise ValueError(msg)
    read = [values[~np.isnan(values)] for values in case.table.values()]
    if not any(values.size for values in read):
        msg = f"case {case.name!r}: it has no reading"
        raise ValueError(msg)
    given = [*read, np.array(list(case.temperatures.values()), dtype=float)]
    if not all(np.all(np.isfinite(values) & (values >= 0.0)) for values in given):
        msg = f"case {case.name!r}: a temperature is not one in kelvin"
        raise ValueError(msg)
    others = [*case.parameters.values(), *case.heat.values()]
    if not all(math.isfinite(value) for value in others):
        msg = f"case {case.name!r}: a parameter or a heat load is not finite"
        raise ValueError(msg)
