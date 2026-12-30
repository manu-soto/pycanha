"""A mission and its time line: every orbit position, computed at once.

A :class:`Mission` joins a planet, the Sun, an orbit, an attitude law and an
eclipse model. :meth:`Mission.timeline` evaluates it at a set of positions --
true anomalies or times on a Keplerian orbit, times or the rows on an ephemeris --
and returns a :class:`Timeline` of arrays: one row per position, everything a
thermal analysis needs from the orbit (where the Sun and the planet are in the
body frame, how much sunlight arrives, when the eclipses start and end).

One clock runs through a mission: ``Timeline.time`` is the time given
(``times=``, or an ephemeris's own times) or, for positions given by anomaly,
the time of the orbit's epoch clock (:class:`~pycanha.orbit.Keplerian`).
The Sun's precession, the Euler angles and the secular J2 drift all read that
clock, each from its own reference instant (``Sun.reference_time``,
``Euler.start_time``, ``Keplerian.epoch_time``), so arcs computed separately
join without restarting anything.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .. import log
from ._dates import Instant
from ._geometry import unit
from .attitude import OrbitState
from .bodies import STEFAN_BOLTZMANN
from .eclipse import (
    _EVENT_NAMES,
    EclipseModel,
    _crossing_functions,
    _find_crossings,
    _shadow_angles,
    _sunlit_fraction,
)
from .orbits import Ephemeris, Keplerian, _KeplerTrack

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from .attitude import AttitudeLaw
    from .bodies import Planet, Sun

__all__ = ["Event", "Mission", "Timeline"]

#: A position nearer to the planet's centre than this part of its radius is a
#: mistake, of units most often.
_INSIDE = 0.9


@dataclass(frozen=True, kw_only=True)
class Event:
    """A shadow boundary crossed within the time line.

    ``kind`` is ``eclipse_entry`` / ``eclipse_exit`` for the binary models and
    ``penumbra_entry``, ``umbra_entry``, ``umbra_exit``, ``penumbra_exit`` for
    the penumbra model. ``time`` is on the mission clock [s]; ``anomaly``
    [deg] is NaN on an ephemeris.
    """

    time: float
    anomaly: float
    kind: str


@dataclass(frozen=True, eq=False, kw_only=True)
class Timeline:
    """Arrays over the positions of a mission, one row each (read-only).

    Inertial-frame quantities: ``position``, ``velocity``, ``sun_position``
    (the Sun's centre from the planet's centre) and ``sun_direction`` (unit,
    from the spacecraft towards the arriving sunlight). ``attitude[k]`` turns
    body vectors into inertial ones. ``sunlit_fraction`` is 0 in full shadow
    and 1 in full Sun; ``solar_constant`` is the irradiance without shadow
    [W/m^2]. ``planet`` and ``stefan_boltzmann`` are the mission's.
    """

    time: NDArray[np.float64]
    anomaly: NDArray[np.float64]
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    sun_position: NDArray[np.float64]
    sun_direction: NDArray[np.float64]
    attitude: NDArray[np.float64]
    sunlit_fraction: NDArray[np.float64]
    solar_constant: NDArray[np.float64]
    planet: Planet
    stefan_boltzmann: float
    eclipse: EclipseModel
    events: tuple[Event, ...] = field(default=())

    def __post_init__(self) -> None:
        n = np.size(self.time)
        shapes = {
            "time": (n,),
            "anomaly": (n,),
            "position": (n, 3),
            "velocity": (n, 3),
            "sun_position": (n, 3),
            "sun_direction": (n, 3),
            "attitude": (n, 3, 3),
            "sunlit_fraction": (n,),
            "solar_constant": (n,),
        }
        for name, shape in shapes.items():
            arr = np.array(getattr(self, name), dtype=np.float64)
            if arr.shape != shape:
                msg = f"time line {name} must be {shape} for {n} positions, got {arr.shape}"
                raise ValueError(msg)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        # One that is not a number, or that is in kilometres, would read as a
        # position in the planet's shadow. One on the ground lies a little
        # inside the sphere where the planet is flattened.
        distance = self.distance
        outside = np.isfinite(distance) & (distance >= _INSIDE * self.planet.radius)
        if not np.all(outside):
            first = int(np.argmin(outside))
            msg = (
                f"position {first} is {distance[first]:.6g} m from the centre of a planet of "
                f"radius {self.planet.radius:.6g} m: give positions in metres, outside the planet"
            )
            raise ValueError(msg)

    def __len__(self) -> int:
        return int(self.time.size)

    def to_body(self, vectors: ArrayLike) -> NDArray[np.float64]:
        """Inertial vectors ``(n, 3)``, or one ``(3,)``, in the body frame of each position."""
        v = np.broadcast_to(np.asarray(vectors, dtype=np.float64), self.position.shape)
        return np.asarray(np.einsum("nji,nj->ni", self.attitude, v), dtype=np.float64)

    @property
    def elapsed(self) -> NDArray[np.float64]:
        """Seconds since the first position."""
        return np.asarray(self.time - self.time[0], dtype=np.float64)

    @property
    def sun_direction_body(self) -> NDArray[np.float64]:
        """Unit vectors from the spacecraft towards the arriving sunlight, in the body frame."""
        return self.to_body(self.sun_direction)

    @property
    def planet_centre_body(self) -> NDArray[np.float64]:
        """Vectors from the spacecraft to the planet's centre [m], in the body frame."""
        return self.to_body(-self.position)

    @property
    def distance(self) -> NDArray[np.float64]:
        """Distance from the planet's centre [m]."""
        return np.asarray(np.linalg.norm(self.position, axis=-1), dtype=np.float64)

    @property
    def altitude(self) -> NDArray[np.float64]:
        """Height above the planet's surface [m]."""
        return self.distance - self.planet.radius

    @property
    def in_shadow(self) -> NDArray[np.bool_]:
        """True where any part of the Sun is hidden by the planet."""
        return np.asarray(self.sunlit_fraction < 1.0)

    @property
    def beta_angle(self) -> NDArray[np.float64]:
        """Angle [deg] from the orbital plane to the planet-to-Sun line (+ on the normal side)."""
        normal = unit(np.cross(self.position, self.velocity))
        sine = np.clip(np.sum(normal * unit(self.sun_position), axis=-1), -1.0, 1.0)
        return np.asarray(np.degrees(np.arcsin(sine)), dtype=np.float64)


@dataclass(frozen=True, eq=False, kw_only=True)
class _SunView:
    """The Sun from each position: its centre, the rays, the shadow line and the pointing line.

    ``light``, ``shadow`` and ``pointing`` are unit vectors from the spacecraft
    (inertial frame); ``distance`` is from the spacecraft to the Sun's centre.
    """

    position: NDArray[np.float64]
    light: NDArray[np.float64]
    shadow: NDArray[np.float64]
    pointing: NDArray[np.float64]
    distance: NDArray[np.float64]


@dataclass(frozen=True, eq=False, kw_only=True)
class Mission:
    """A planet, the Sun, an orbit, an attitude law and an eclipse model.

    ``stefan_boltzmann`` [W m^-2 K^-4] is used for the Sun's irradiance and the
    planet's emission; it defaults to the CODATA value.
    """

    planet: Planet
    sun: Sun
    orbit: Keplerian | Ephemeris
    attitude: AttitudeLaw
    eclipse: EclipseModel = EclipseModel.SUN_CENTRE
    stefan_boltzmann: float = STEFAN_BOLTZMANN

    def __post_init__(self) -> None:
        try:
            model = EclipseModel(self.eclipse)
        except ValueError:
            names = ", ".join(m.value for m in EclipseModel)
            msg = f"eclipse model is one of {names}; got {self.eclipse!r}"
            raise ValueError(msg) from None
        object.__setattr__(self, "eclipse", model)
        if not self.stefan_boltzmann > 0.0:
            msg = f"stefan_boltzmann must be positive, got {self.stefan_boltzmann}"
            raise ValueError(msg)
        of_orbit = self.orbit.epoch if isinstance(self.orbit, Ephemeris) else None
        if of_orbit is None:
            return
        if self.sun.epoch is not None:
            apart = Instant.from_text(self.sun.epoch).seconds_since(Instant.from_text(of_orbit))
            if abs(apart) > 1.0:
                msg = (
                    f"the epoch of the Sun, {self.sun.epoch}, is not that of the orbit, {of_orbit}"
                )
                raise ValueError(msg)
        elif self.sun.right_ascension == self.sun.declination == 0.0:
            log.warning(
                f"mission: the orbit is of {of_orbit} and the Sun is at right ascension and "
                f'declination 0; Sun(epoch="{of_orbit}") puts it where it was'
            )

    @property
    def period(self) -> float:
        """Orbit period [s] of a Keplerian orbit (anomalistic, with its J2 correction if any)."""
        if not isinstance(self.orbit, Keplerian):
            msg = "an ephemeris has no period"
            raise TypeError(msg)
        return self.orbit.period(self.planet)

    def timeline(
        self,
        anomalies: ArrayLike | None = None,
        times: ArrayLike | None = None,
        *,
        eclipse_offset: float | None = None,
        event_step: float = 0.1,
    ) -> Timeline:
        """Evaluate the mission at its positions.

        On a Keplerian orbit give either ``anomalies`` (true anomalies [deg],
        increasing, may run past 360) or ``times`` (mission clock [s],
        increasing). On an ephemeris give ``times`` within its own, to interpolate
        between its rows, or nothing: its rows are then the positions.

        ``eclipse_offset`` [deg] adds, around every shadow event of the arc, two
        positions half that angle of anomaly before and after it (Keplerian
        orbits only), so that the transition spans the offset and a load table
        holds it. Events are searched on a sub-grid of ``event_step`` degrees of
        orbital arc (more than 0, at most 1) and refined to round-off; a shadow
        shorter than the step may be missed.
        """
        if not (math.isfinite(event_step) and 0.0 < event_step <= 1.0):
            msg = f"event_step must be in (0, 1] degrees, got {event_step}"
            raise ValueError(msg)
        if isinstance(self.orbit, Ephemeris):
            if anomalies is not None or eclipse_offset is not None:
                msg = (
                    "an ephemeris takes its positions from times or from its rows: "
                    "no anomalies or eclipse_offset"
                )
                raise ValueError(msg)
            return self._ephemeris_timeline(self.orbit, times, event_step)
        return self._kepler_timeline(self.orbit, anomalies, times, eclipse_offset, event_step)

    # ------------------------------------------------------------------ shared pieces
    def _sun(self, time: NDArray[np.float64], position: NDArray[np.float64]) -> _SunView:
        """Where the Sun is seen from each position, for the rays, the shadow and the pointing."""
        sun_pos = self.sun.position(time)
        to_centre = sun_pos - position
        dist = np.linalg.norm(to_centre, axis=-1)
        parallel = unit(sun_pos)
        if self.sun.infinitely_far:
            light = centre = parallel
        else:
            centre = to_centre / dist[:, None]
            light = centre
            if self.sun.light_distance is not None:
                light = unit(parallel * self.sun.light_distance - position)
        shadow = parallel if EclipseModel(self.eclipse) is EclipseModel.CYLINDRICAL else centre
        pointing = parallel if self.sun.pointing_line == "planet" else centre
        return _SunView(
            position=sun_pos, light=light, shadow=shadow, pointing=pointing, distance=dist
        )

    def _crossings(
        self, time: NDArray[np.float64], position: NDArray[np.float64]
    ) -> dict[str, NDArray[np.float64]]:
        view = self._sun(time, position)
        gamma, alpha, beta = _shadow_angles(
            position, view.shadow, view.distance, self.planet.radius, self.sun.radius
        )
        return _crossing_functions(EclipseModel(self.eclipse), gamma, alpha, beta)

    # ------------------------------------------------------------------ Keplerian
    def _kepler_timeline(
        self,
        orbit: Keplerian,
        anomalies: ArrayLike | None,
        times: ArrayLike | None,
        eclipse_offset: float | None,
        event_step: float,
    ) -> Timeline:
        if (anomalies is None) == (times is None):
            msg = "give exactly one of anomalies and times on a Keplerian orbit"
            raise ValueError(msg)
        track = _KeplerTrack(orbit, self.planet)
        if anomalies is not None:
            nu = _increasing(anomalies, "anomalies")
            time = track.time_at(nu)
        else:
            assert times is not None  # noqa: S101 - one of the two is given, checked above
            time = _increasing(times, "times")
            nu = track.anomaly_at(time)

        def crossings(nu_deg: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
            t = track.time_at(nu_deg)
            pos, _ = track.states(nu_deg, t)
            return self._crossings(t, pos)

        n_sub = max(2, math.ceil((nu[-1] - nu[0]) / event_step) + 1)
        found = _find_crossings(crossings, np.linspace(nu[0], nu[-1], n_sub)) if nu.size > 1 else []

        if eclipse_offset is not None:
            if not eclipse_offset > 0.0:
                msg = f"eclipse_offset must be a positive angle, got {eclipse_offset}"
                raise ValueError(msg)
            extra = [x + s * eclipse_offset / 2.0 for x, _, _ in found for s in (-1.0, 1.0)]
            extra_nu = np.array([x for x in extra if nu[0] <= x <= nu[-1]])
            if extra_nu.size:
                all_nu = np.concatenate([nu, extra_nu])
                all_t = np.concatenate([time, track.time_at(extra_nu)])
                order = np.argsort(all_nu, kind="stable")
                all_nu, all_t = all_nu[order], all_t[order]
                keep = np.concatenate([[True], np.diff(all_nu) > 1e-9])
                nu, time = all_nu[keep], all_t[keep]

        position, velocity = track.states(nu, time)
        event_times = track.time_at(np.array([x for x, _, _ in found]))
        events = tuple(
            Event(time=float(t), anomaly=x, kind=_EVENT_NAMES[name][0 if d < 0 else 1])
            for t, (x, name, d) in zip(event_times, found, strict=True)
        )
        return self._assemble(time, nu, position, velocity, events)

    # ------------------------------------------------------------------ ephemeris
    def _ephemeris_timeline(
        self, eph: Ephemeris, times: ArrayLike | None, event_step: float
    ) -> Timeline:
        time, position, velocity = eph.time, eph.position, eph.velocity
        rows, at_rows = time, position
        if times is not None:
            time = _increasing(times, "times")
            position, velocity = eph.interpolate(time)
            # Events are searched from row to row, however far apart the times are.
            within = (rows > time[0]) & (rows < time[-1])
            rows = np.unique(np.concatenate([time[:1], rows[within], time[-1:]]))
            at_rows, _ = eph.interpolate(rows)

        def crossings(t: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
            pos, _ = eph.interpolate(t)
            return self._crossings(t, pos)

        r = unit(at_rows)
        arc = np.degrees(np.arccos(np.clip(np.sum(r[:-1] * r[1:], axis=-1), -1.0, 1.0)))
        # sub-samples per row interval, all built at once
        pieces = np.maximum(1, np.ceil(arc / event_step).astype(np.int64))
        start = np.repeat(rows[:-1], pieces)
        span = np.repeat(np.diff(rows), pieces)
        first = np.repeat(np.cumsum(pieces) - pieces, pieces)
        frac = (np.arange(int(pieces.sum())) - first) / np.repeat(pieces, pieces)
        samples = np.concatenate([start + frac * span, rows[-1:]])
        found = _find_crossings(crossings, samples)
        events = tuple(
            Event(time=x, anomaly=math.nan, kind=_EVENT_NAMES[name][0 if d < 0 else 1])
            for x, name, d in found
        )
        nu = np.full(time.shape, math.nan)
        return self._assemble(time, nu, position, velocity, events)

    # ------------------------------------------------------------------ common
    def _assemble(
        self,
        time: NDArray[np.float64],
        nu: NDArray[np.float64],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64],
        events: tuple[Event, ...],
    ) -> Timeline:
        view = self._sun(time, position)
        model = EclipseModel(self.eclipse)
        gamma, alpha, beta = _shadow_angles(
            position, view.shadow, view.distance, self.planet.radius, self.sun.radius
        )
        state = OrbitState(
            time=time,
            position=position,
            velocity=velocity,
            sun_position=view.position,
            sun_pointing=view.pointing,
        )
        attitude = np.asarray(self.attitude.body_to_inertial(state), dtype=np.float64)
        irradiance = self.sun.irradiance(view.distance, stefan_boltzmann=self.stefan_boltzmann)
        return Timeline(
            time=time,
            anomaly=nu,
            position=position,
            velocity=velocity,
            sun_position=view.position,
            sun_direction=view.light,
            attitude=attitude,
            sunlit_fraction=_sunlit_fraction(model, gamma, alpha, beta),
            solar_constant=irradiance,
            planet=self.planet,
            stefan_boltzmann=self.stefan_boltzmann,
            eclipse=model,
            events=events,
        )


def _increasing(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.atleast_1d(np.asarray(values, dtype=np.float64)).reshape(-1)
    if arr.size == 0:
        msg = f"{name} is empty"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must be finite, and entry {np.argmin(np.isfinite(arr))} is not"
        raise ValueError(msg)
    if np.any(np.diff(arr) <= 0.0):
        msg = f"{name} must increase strictly"
        raise ValueError(msg)
    return arr
