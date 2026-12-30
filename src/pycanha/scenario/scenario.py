"""A mission, the operating modes and the calculations, in one object and one file."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from itertools import pairwise
from typing import TYPE_CHECKING, Final, Self

import numpy as np
import pycanha_core as pcc

from .. import log
from ..orbit.eclipse import _EVENT_NAMES, EclipseModel
from ..orbit.orbits import Keplerian
from . import _file, _model
from .calculations import Calculation, new_solver, store_steady
from .heaters import Heater
from .modes import EVENTS, ModeChange, ModeTables, OperatingMode, modes_are_in, write_modes

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import ArrayLike

    from ..orbit.timeline import Mission, Timeline
    from ..solvers.steady import SteadyState
    from ..solvers.transient import CrankNicolson
    from ..thermalmodel import ThermalModel

__all__ = ["Scenario", "load_model"]

#: Two instants closer than this [s] are the same.
_SAME_TIME: Final = 1e-6
#: How far from a whole number of orbits, in orbits, a time line that repeats may be.
_WHOLE_ORBITS: Final = 1e-3
#: How far from a whole number of periods, in periods, a periodic state may be.
_WHOLE_PERIODS: Final = 1e-6
#: How long [s] the last mode is on when nothing says when it ends.
_FOREVER: Final = 1e12


@dataclass(frozen=True, eq=False, kw_only=True)
class Scenario:
    """A mission, the positions to evaluate it at, the modes, their changes and what to calculate.

    ``anomalies``, ``times``, ``eclipse_offset`` and ``event_step`` are those of
    :meth:`Mission.timeline() <pycanha.orbit.Mission.timeline>`. Without a
    mission the clock starts at 0 and the changes have times.

    A ``periodic`` scenario repeats: every ``period`` [s], by default the span of
    the time line, which then has to be of whole orbits. What an eclipse changes
    is still so when the next period starts, so its first mode is that of the
    last change. One that is not periodic starts in the mode of the last change
    at or before its first position. Where no change says it, the first mode is
    ``start``.

    ``calculations`` are what :meth:`solve` solves, in that order.
    """

    name: str = ""
    mission: Mission | None = None
    anomalies: ArrayLike | None = None
    times: ArrayLike | None = None
    eclipse_offset: float | None = None
    event_step: float = 0.1
    periodic: bool = True
    period: float | None = None
    heaters: Sequence[Heater] = ()
    modes: Sequence[OperatingMode] = ()
    start: str | None = None
    changes: Sequence[ModeChange] = ()
    calculations: Sequence[Calculation] = ()

    def __post_init__(self) -> None:
        for name, kind in (
            ("heaters", Heater),
            ("modes", OperatingMode),
            ("changes", ModeChange),
            ("calculations", Calculation),
        ):
            listed = tuple(getattr(self, name))
            if not all(isinstance(item, kind) for item in listed):
                msg = f"the {name} of a scenario are each a {kind.__name__}, got {listed!r}"
                raise TypeError(msg)
            object.__setattr__(self, name, listed)
        for name in ("anomalies", "times"):
            given = getattr(self, name)
            if given is not None:
                values = np.array(given, dtype=np.float64)
                values.setflags(write=False)
                object.__setattr__(self, name, values)

        names = [mode.name for mode in self.modes]
        heaters = [heater.name for heater in self.heaters]
        calculations = [calculation.name for calculation in self.calculations]
        outputs = [calculation.output_name for calculation in self.calculations]
        # That of the periods it settles in, which the solver removes.
        outputs += [f"{c.output_name}_settling" for c in self.calculations if c.kind == "periodic"]
        for what, given in (
            ("modes", names),
            ("heaters", heaters),
            ("calculations", calculations),
            ("outputs", outputs),
        ):
            if len({name.lower() for name in given}) != len(given):
                msg = f"two {what} have the same name, whatever the case: {', '.join(given)}"
                raise ValueError(msg)
        unknown = sorted({name for mode in self.modes for name in mode.heaters} - {*heaters})
        if unknown:
            msg = (
                f"no heater is named {', '.join(unknown)}; they are {', '.join(heaters) or 'none'}"
            )
            raise ValueError(msg)
        used = [change.mode for change in self.changes]
        used += [] if self.start is None else [self.start]
        unknown = sorted({name for name in used if name not in names})
        if unknown:
            msg = f"no mode is named {', '.join(unknown)}; the modes are {', '.join(names)}"
            raise ValueError(msg)
        if names and self.start is None:
            msg = "a scenario with modes needs its start: the mode before any change"
            raise ValueError(msg)
        if not isinstance(self.periodic, bool):
            msg = f"periodic is True or False, got {self.periodic!r}"
            raise TypeError(msg)
        if self.period is not None and not (
            self.periodic and math.isfinite(self.period) and self.period > 0.0
        ):
            msg = f"a period is positive and of a periodic scenario, got {self.period}"
            raise ValueError(msg)
        if not self.periodic and any(given.kind == "periodic" for given in self.calculations):
            msg = "a periodic state needs a periodic scenario"
            raise ValueError(msg)
        self._check_events()

    def _check_events(self) -> None:
        """Refuse an event the time line would never have, which would leave a mode out."""
        events = {change.event for change in self.changes if change.event is not None}
        if self.mission is None:
            if events or self.anomalies is not None or self.times is not None:
                msg = "events, anomalies and times need a mission"
                raise ValueError(msg)
            return
        binary = self.mission.eclipse is not EclipseModel.PENUMBRA
        known = [kind for kind in EVENTS if kind.startswith("eclipse") == binary]
        absent = sorted(events.difference(known))
        if absent:
            msg = (
                f"the {self.mission.eclipse.value} eclipse model has no {', '.join(absent)}; "
                f"its events are {', '.join(known)}"
            )
            raise ValueError(msg)

    def timeline(self) -> Timeline:
        """The mission evaluated at the positions."""
        if self.mission is None:
            msg = "a scenario without a mission has no time line"
            raise ValueError(msg)
        return self.mission.timeline(
            anomalies=self.anomalies,
            times=self.times,
            eclipse_offset=self.eclipse_offset,
            event_step=self.event_step,
        )

    def schedule(self) -> tuple[tuple[float, str], ...]:
        """The time [s] each mode starts at, from the first position on.

        A periodic scenario gives one period.
        """
        return self._resolved()[0]

    def write(self, model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel) -> ModeTables:
        """Write the modes, their dissipations and their heaters into ``model``.

        Each mode is a table of time and the ``QI`` of each node of a mode a
        formula of them (see :mod:`pycanha.scenario`). A heater is a thermostat
        on the ``QR`` of its nodes, or one for each pair of temperatures its
        modes give it. They replace what an earlier write left, and a load the
        node held: ``replaced`` lists those.

        The orbital loads of :meth:`timeline` are written on their own, with
        :meth:`OrbitalLoads.write() <pycanha.orbit.OrbitalLoads.write>` and the
        same period.

        Nothing in the model changes when a node, a formula or a name is
        refused, or a load has a formula of the user.
        """
        schedule, end = self._schedule_to_write()
        by_time = bool(self.changes) and all(change.time is not None for change in self.changes)
        if self.periodic and by_time and self.start not in {mode for _, mode in schedule}:
            log.warning(
                f"the mode {self.start} is never on: a periodic scenario starts in the mode of "
                f"its last change, so it needs a change back to {self.start}"
            )
        return write_modes(model, self.modes, self.heaters, schedule, end, periodic=self.periodic)

    def save(
        self,
        filepath: str | Path,
        model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel | None = None,
    ) -> tuple[str, ...]:
        """Write the scenario to a JSON file, which :meth:`load` reads back whole.

        Every setting is in the file, those left at their defaults too, so it
        means the same to a later version, except the settings of a solver that a
        calculation leaves out. An attitude given as a Python function or as a
        class of the user cannot be saved.

        With ``model`` the thermal model is in the file too, as it is now, for
        :func:`load_model`, with its geometry. Returns what the model has and
        the file cannot keep, which is also a warning here and when it is read:
        the formulas that are Python functions, the callbacks, the tables of
        ``thermal_data``, the one-way couplings if a submodel has nodes, that a
        thermostat was left in another state than its ``initially_on``, the
        optical materials of faces that a thermal mesh no longer has and the
        classes of the user in the geometry. A model that could not be read back
        the same is refused with a ValueError.
        """
        saved = None if model is None else _model.encoded(model)
        _file.write(filepath, {f.name: getattr(self, f.name) for f in fields(self)}, saved)
        left_out = () if saved is None else tuple(saved["left_out"])
        if left_out:
            log.warning(f"{filepath!s} does not have these of the model: {'; '.join(left_out)}")
        return left_out

    @classmethod
    def load(cls, filepath: str | Path) -> Self:
        """Read a file written by :meth:`save`, without its thermal model."""
        return cls(**_file.read(filepath, cls))

    # ------------------------------------------------------------------ the calculations
    def solver(
        self, model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel, calculation: str
    ) -> SteadyState | CrankNicolson:
        """A new solver of ``model`` with the settings of the calculation of that name.

        It is ready for its ``initialize()``, and for what a scenario does not
        have, such as a retracer. The solvers of the model stay as they are. For
        a steady state the clock of the model, ``model.tmm.time``, is set here:
        solve it before another calculation changes it.

        The modes and their heaters have to be in the model as :meth:`write`
        leaves them, or it is refused: also when the scenario has no modes and the
        model has those of another. The orbital loads are those that the model has.
        """
        tmm = model.tmm if isinstance(model, pcc.tmm.ThermalModel) else model
        found = {given.name: given for given in self.calculations}
        if calculation not in found:
            msg = f"no calculation is named {calculation}; they are {', '.join(found) or 'none'}"
            raise ValueError(msg)
        self._check_written(tmm)
        asked = found[calculation]
        times = self._times_of(asked)
        solver = new_solver(asked, tmm, times)
        if asked.kind == "steady":
            tmm.time = times["start_time"]
        return solver

    def solve(
        self, model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel
    ) -> dict[str, SteadyState | CrankNicolson]:
        """Solve the calculations in ``model``, in their order, and return their solvers by name.

        Each one starts from the temperatures that the one before left, and its
        results are in ``model.tmm.thermal_data.models``, those of a steady state
        as a single instant. ``converged`` and ``report()`` of its solver tell
        how it went. The settings of all are checked before the first one is
        solved. See :meth:`solver`.
        """
        tmm = model.tmm if isinstance(model, pcc.tmm.ThermalModel) else model
        self._check_written(tmm)
        ready = []
        for calculation in self.calculations:
            times = self._times_of(calculation)
            ready.append((calculation, times["start_time"], new_solver(calculation, tmm, times)))
        for calculation, start, solver in ready:
            if calculation.kind == "steady":
                tmm.time = start
            solver.initialize()
            solver.solve()
            solver.deinitialize()
            if calculation.kind == "steady":
                store_steady(calculation, tmm)
        return {calculation.name: solver for calculation, _, solver in ready}

    def _check_written(self, tmm: pcc.tmm.ThermalMathematicalModel) -> None:
        """Refuse a model with other modes than those that :meth:`write` would leave, or none."""
        schedule, end = self._schedule_to_write()
        if not modes_are_in(tmm, self.modes, self.heaters, schedule, end, periodic=self.periodic):
            msg = "the modes in the model are not those of this scenario as it is: write it first"
            raise ValueError(msg)

    def _schedule_to_write(self) -> tuple[tuple[tuple[float, str], ...], float]:
        """That of :meth:`_resolved`; without modes there is none, and it needs no period."""
        return self._resolved() if self.modes else ((), 0.0)

    def _times_of(self, calculation: Calculation) -> dict[str, float]:
        """When a calculation starts and ends; a steady state is where it starts."""
        _, begin, span = self._positions()
        if calculation.kind == "steady":
            return {"start_time": begin if calculation.time is None else float(calculation.time)}
        start = float(calculation.settings.get("start_time", begin))
        end = calculation.settings.get("end_time")
        whole = calculation.kind == "periodic"
        if end is None or whole:
            length = self._period_of(span) if self.periodic else span
            if not length > 0.0:
                msg = f"calculation {calculation.name} needs an end_time: there is no time line"
                raise ValueError(msg)
            if end is None:
                end = (start if self.periodic else begin) + length
            periods = (end - start) / length
            if whole and abs(periods - max(round(periods), 1)) > _WHOLE_PERIODS:
                msg = (
                    f"calculation {calculation.name} lasts {periods:.7g} periods of the scenario, "
                    "and a periodic state is of whole ones: leave its end_time out for one"
                )
                raise ValueError(msg)
        return {"start_time": start, "end_time": end}

    # ------------------------------------------------------------------ the modes in time
    def _positions(self) -> tuple[Timeline | None, float, float]:
        """The time line, its first instant and its span [s], both 0 without a mission."""
        if self.mission is None:
            return None, 0.0, 0.0
        timeline = self.timeline()
        begin, last = map(float, timeline.time[[0, -1]])
        return timeline, begin, last - begin

    def _resolved(self) -> tuple[tuple[tuple[float, str], ...], float]:
        """The schedule and the time it ends at."""
        timeline, begin, span = self._positions()
        length = self._period_of(span) if self.periodic else span
        events = [] if timeline is None else self._events(timeline, length)
        found = self._changes_in(events, begin, length)
        for (first, mode), (second, other) in pairwise(found):
            if first == second and mode != other:
                msg = f"the changes to {mode} and to {other} are both at {begin + first:.6g} s"
                raise ValueError(msg)
        if self.start is None:
            return (), begin + length

        schedule = [(0.0, found[-1][1] if self.periodic and found else self.start)]
        for since, mode in found:
            if since <= schedule[-1][0] + _SAME_TIME:
                schedule[-1] = (schedule[-1][0], mode)
            elif mode != schedule[-1][1]:
                schedule.append((since, mode))
        if length <= schedule[-1][0]:
            length = schedule[-1][0] + _FOREVER
        return tuple((begin + since, mode) for since, mode in schedule), begin + length

    def _period_of(self, span: float) -> float:
        """The period of a periodic scenario whose positions last ``span``."""
        if self.period is not None:
            if self.period < span * (1.0 - 1e-9):
                msg = (
                    f"the time line spans {span:.6g} s, more than the period of {self.period:.6g} s"
                )
                raise ValueError(msg)
            return self.period
        if not span > 0.0:
            msg = "a periodic scenario needs a period, or a time line of one"
            raise ValueError(msg)
        if self.mission is not None and isinstance(self.mission.orbit, Keplerian):
            orbits = span / self.mission.period
            if abs(orbits - max(round(orbits), 1)) > _WHOLE_ORBITS:
                msg = (
                    f"the time line spans {orbits:.4g} orbits and would repeat out of step with "
                    "them: give a time line of whole orbits, the period, or periodic=False"
                )
                raise ValueError(msg)
        return span

    def _events(self, timeline: Timeline, length: float) -> list[tuple[float, str]]:
        """The edges of the shadow in ``length`` [s] from the first position: when and which."""
        begin, last = map(float, timeline.time[[0, -1]])
        mission = self.mission
        gap = length - (last - begin) > _SAME_TIME
        if gap and mission is not None and isinstance(mission.orbit, Keplerian):
            timeline = mission.timeline(times=(begin, begin + length), event_step=self.event_step)
            gap = False
        events = [(event.time - begin, event.kind) for event in timeline.events]
        if not self.periodic:
            return events
        # Around a period the edges of a shadow alternate. When the first and the last are of
        # the same kind, the one between them is where the period closes, which no position
        # shows. (If they are one edge, seen at both ends, the first comes after it and stands.)
        for entry, leave in _EVENT_NAMES.values():
            edges = [event for event in events if event[1] in (entry, leave)]
            if not edges or edges[0][1] != edges[-1][1]:
                continue
            if gap:
                msg = (
                    f"an eclipse starts or ends between the last position, at {last:.6g} s, and "
                    f"the end of the period, at {begin + length:.6g} s: add positions up to it"
                )
                raise ValueError(msg)
            events.append((-0.5 * _SAME_TIME, leave if edges[0][1] == entry else entry))
        return events

    def _changes_in(
        self, events: Sequence[tuple[float, str]], begin: float, length: float
    ) -> list[tuple[float, str]]:
        """Every change in time order, in seconds from ``begin``.

        Those of a periodic scenario are within its period, or just before it.
        """
        found: list[tuple[float, str]] = []
        for change in self.changes:
            if change.time is None:
                at = [since + change.delay for since, kind in events if kind == change.event]
                found += [(since, change.mode) for since in at]
            elif self.periodic and not 0.0 <= change.time - begin <= length:
                msg = f"the change to {change.mode} at {change.time:.6g} s is out of the period"
                raise ValueError(msg)
            else:
                found.append((change.time - begin, change.mode))
        if self.periodic:
            found = [(_wrapped(since, length), mode) for since, mode in found]
        return sorted(found, key=lambda change: change[0])


def _wrapped(since: float, length: float) -> float:
    """The instant of the first period that ``since`` repeats; just before it, for its end."""
    within = since % length
    return within - length if length - within <= _SAME_TIME else within


def load_model(filepath: str | Path) -> ThermalModel:
    """The thermal model of a file written by :meth:`Scenario.save`, as a new one.

    It has the name, the nodes, couplings, submodels, parameters, tables,
    formulas, heaters and geometry of the one saved, and each value the same
    maker, so that whoever wrote it can write it again. Results, the settings of
    its solvers and the totals of the heaters are not in the file.
    """
    return _model.decoded(_file.read_model(filepath), filepath)
