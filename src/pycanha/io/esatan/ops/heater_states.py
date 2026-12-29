"""When a run evaluates the heaters of the model, and what ESATAN keeps of each.

ESATAN evaluates its heaters at the start of every ``$VARIABLES1``, before a
statement of the user or an expression of the data blocks: a heater measures the
temperatures the last ``$VARIABLES1`` and the solution left.  pycanha-core's
solvers would evaluate them at other times too, so while a transient runs it is
:class:`HeaterStates` that does (:meth:`HeaterStates.update`).

An on/off heater starts an evaluation from the state it had, which counts while
its sensor is between the two temperatures.  Two things set that state, and
pycanha-core's heaters do not know them: ``HEATER_DEFINE`` for a heater that
exists gives it the initial state of the call, and a steady state leaves it on.

The totals of ``HEATER_STATUS`` are of all the time steps since the heater was
defined or ``HEATER_RESET``, also when the time is set back between two
solutions.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pycanha_core as pcc

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["HeaterStates"]

#: Beyond any temperature: a heater that switches there takes the state wanted.
_FAR = 1.0e30


@dataclass
class _Totals:
    """Of a heater: ``on`` at the end of the last step."""

    switch_ons: int = 0
    time_on: float = 0.0
    elapsed: float = 0.0
    on: bool = False
    steady: bool = True
    """No step since the last steady state, whose duty cycle is the one to give."""


@dataclass(frozen=True)
class HeaterStatus:
    """What ``HEATER_STATUS`` gives, the temperature in the model's units."""

    evaluated: bool
    measured: float
    on: bool
    power: float
    switch_ons: int
    time_on: float
    duty_cycle: float


class HeaterStates:
    """The heaters of ``tmm``, evaluated and counted as ESATAN does its own."""

    def __init__(self, tmm: Any) -> None:
        self._tmm = tmm
        self._heaters: Any = getattr(tmm, "heaters", None)
        self._steady = False
        # The state from which the next evaluation starts, where it is not the one it had.
        self._switches: dict[str, bool] = {}
        self._defined: set[str] = set()
        self._totals: dict[str, _Totals] = {}
        #: A solver runs, which lets no table of the model come or go.
        self.locked = False
        #: A heater waits for that solver to end, for its table.
        self.waiting = False
        #: The nodes without a temperature until the first ``$VARIABLES1`` has run:
        #: an on/off heater that measures one keeps its initial state.
        self.unmeasured: frozenset[int] = frozenset()

    def __len__(self) -> int:
        return 0 if self._heaters is None else len(self._heaters)

    # -- the routines -------------------------------------------------------------

    def defined(self, name: str, initially_on: bool) -> None:
        """``HEATER_DEFINE``: off until it is evaluated, which starts from its initial state."""
        self._switches[name] = initially_on
        self._defined.add(name)
        self._of(name).on = False

    def reset(self, name: str) -> None:
        """``HEATER_RESET`` of one heater."""
        self._totals[name] = _Totals(on=self._of(name).on, steady=False)

    def status(self, name: str) -> HeaterStatus:
        """The heater as it was last evaluated, and its totals."""
        totals = self._of(name)
        if self._heaters is None or name not in self._heaters:
            return HeaterStatus(False, 0.0, False, 0.0, 0, 0.0, 0.0)
        last = self._heaters.status(name)
        duty = totals.time_on / totals.elapsed if totals.elapsed else 0.0
        return HeaterStatus(
            evaluated=last.evaluated,
            measured=last.measured_temperature,
            on=last.on and name not in self._defined,
            power=last.power,
            switch_ons=totals.switch_ons,
            time_on=totals.time_on,
            duty_cycle=last.duty_cycle if totals.steady else duty,
        )

    # -- the run --------------------------------------------------------------------

    @contextmanager
    def alone(self) -> Iterator[None]:
        """While a transient solver runs: it leaves the heaters to these."""
        if self._heaters is None:
            yield
            return
        active = self._heaters.active
        self._heaters.active, self.locked = False, True
        try:
            yield
        finally:
            self._heaters.active, self.locked = active, False

    def begin(self, *, steady: bool) -> None:
        """Before a solution."""
        self._steady = steady
        if len(self):
            self._heaters.begin_solve(self._tmm, steady)

    def update(self) -> None:
        """Evaluate every heater at the temperatures and the time of the model."""
        if not len(self):
            return
        active = self._heaters.active
        self._heaters.active = True
        try:
            kept = [] if self._steady else self._set_switches()
            self._heaters.update(self._tmm)
            self._limit(kept)
        finally:
            self._heaters.active = active
        self._defined.clear()
        self.unmeasured = frozenset()

    def after_steady(self) -> None:
        """A steady state leaves every heater on for the evaluations after it."""
        for name in self._heaters.names if len(self) else ():
            self._switches[name] = True
            self._of(name).steady = True

    def end_step(self, length: float) -> None:
        """Add a time step to the totals."""
        for name in self._heaters.names if len(self) else ():
            totals = self._of(name)
            on = self._heaters.status(name).on and name not in self._defined
            if on:
                totals.switch_ons += not totals.on
                totals.time_on += length
            totals.elapsed += length
            totals.on, totals.steady = on, False

    def _of(self, name: str) -> _Totals:
        return self._totals.setdefault(name, _Totals())

    def _set_switches(self) -> list[tuple[str, Any, tuple[float, float]]]:
        """Have each heater of ``_switches`` in its state: it evaluates it at a time of its own.

        Gives those that are to stay in it whatever they measure, with their
        own temperatures.
        """
        found: list[tuple[str, Any, tuple[float, float]]] = []
        kept: list[tuple[str, Any, tuple[float, float]]] = []
        modes = pcc.tmm.TransientMode
        for name, on in self._switches.items():
            heater = self._heaters.thermostat(name)
            if heater is None or heater.transient_mode != modes.ON_OFF:
                continue
            limits = heater.on_temperature, heater.off_temperature
            heater.on_temperature = heater.off_temperature = _FAR if on else -_FAR
            self._heaters.define(name, heater)
            stays = not self.unmeasured.isdisjoint(heater.nodes.sensors)
            (kept if stays else found).append((name, heater, limits))
        self._switches.clear()
        if found:
            self._heaters.update(self._tmm)
            self._limit(found)
        return kept

    def _limit(self, heaters: list[tuple[str, Any, tuple[float, float]]]) -> None:
        """Give each heater its two temperatures."""
        for name, heater, limits in heaters:
            heater.on_temperature, heater.off_temperature = limits
            self._heaters.define(name, heater)
