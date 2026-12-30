"""Orbits: a Keplerian ellipse or an ephemeris table, and the mission clock.

A :class:`Keplerian` orbit is stated by perigee and apogee altitudes above the
planet's surface, inclination, right ascension of the ascending node and
argument of periapsis, all angles in degrees. Its clock is fixed by an epoch:
at time ``epoch_time`` [s] the spacecraft is at true anomaly
``anomaly_at_epoch``. Positions are picked by true anomaly (measured in the
orbital plane from the periapsis) or by time on that clock; the time between
two anomalies is exact (Kepler's equation, solved to round-off), and anomalies
keep counting past 360 degrees for multi-revolution arcs.

An :class:`Ephemeris` gives the positions and velocities directly, one row per
time of the clock, in the inertial frame of :mod:`pycanha.orbit.bodies`; those
of a real mission are read by :mod:`pycanha.orbit.oem` and
:mod:`pycanha.orbit.tle`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ._dates import Instant
from ._geometry import rotation_x, rotation_z

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from .bodies import Planet

__all__ = ["Ephemeris", "Keplerian", "grid", "sun_synchronous_inclination"]

_TWO_PI = 2.0 * math.pi
#: Tropical year [s] (365.24219 days): the default turn time of a sun-synchronous node.
_TROPICAL_YEAR_S = 365.24219 * 86400.0
#: The most values a step may give: beyond it, it is a slip and not a grid.
_MOST_VALUES = 1_000_000


def grid(
    start: float, stop: float, *, step: float | None = None, count: int | None = None
) -> NDArray[np.float64]:
    """Values from ``start`` to ``stop``, both always included.

    Give either ``step`` -- values ``step`` apart from ``start``, and ``stop``
    added as the last one when the step does not divide the span -- or
    ``count``, the number of evenly spaced values.  A step that gives more than
    a million values is refused.
    """
    if (step is None) == (count is None):
        msg = "give exactly one of step and count"
        raise ValueError(msg)
    if count is not None:
        if count < 1:
            msg = f"count must be at least 1, got {count}"
            raise ValueError(msg)
        return np.linspace(start, stop, count)
    assert step is not None  # noqa: S101 - narrowed by the check above
    if not step > 0.0 or stop < start:
        msg = f"need step > 0 and stop >= start, got step={step}, start={start}, stop={stop}"
        raise ValueError(msg)
    steps = (stop - start) / step
    if not steps < _MOST_VALUES:
        msg = f"a step of {step:g} from {start:g} to {stop:g} gives more than {_MOST_VALUES} values"
        raise ValueError(msg)
    n = math.floor(steps * (1.0 + 1e-12) + 1e-9)
    values = start + step * np.arange(n + 1)
    if stop - values[-1] > 1e-9 * max(1.0, abs(stop)):
        values = np.append(values, stop)
    else:
        values[-1] = stop
    return np.asarray(values, dtype=np.float64)


def _mean_from_true_rad(true_anomaly_rad: ArrayLike, eccentricity: float) -> NDArray[np.float64]:
    """Mean anomaly from true anomaly [rad], continuous across revolutions.

    Whole turns are counted explicitly (``nu = 2 pi k + nu'`` with ``nu'`` in
    ``[-pi, pi)``), so the result grows monotonically with ``nu``.
    """
    nu = np.asarray(true_anomaly_rad, dtype=np.float64)
    turns = np.floor((nu + math.pi) / _TWO_PI)
    local = nu - turns * _TWO_PI
    e = eccentricity
    ecc = 2.0 * np.arctan2(
        math.sqrt(1.0 - e) * np.sin(local / 2), math.sqrt(1.0 + e) * np.cos(local / 2)
    )
    return np.asarray(turns * _TWO_PI + ecc - e * np.sin(ecc), dtype=np.float64)


def _eccentric_from_mean_rad(
    mean_anomaly_rad: ArrayLike, eccentricity: float
) -> NDArray[np.float64]:
    """Eccentric anomaly [rad] solving Kepler's equation ``M = E - e sin E`` by Newton steps."""
    m = np.asarray(mean_anomaly_rad, dtype=np.float64)
    e = eccentricity
    if e == 0.0:
        return m.copy()
    turns = np.floor((m + math.pi) / _TWO_PI)
    local = m - turns * _TWO_PI
    # Newton from M + e sin M, or from +-pi for very eccentric orbits
    ecc = local + e * np.sin(local) if e < 0.8 else np.where(local >= 0, math.pi, -math.pi)
    for _ in range(50):
        step = (ecc - e * np.sin(ecc) - local) / (1.0 - e * np.cos(ecc))
        ecc = ecc - step
        if np.all(np.abs(step) < 1e-15):
            break
    return np.asarray(turns * _TWO_PI + ecc, dtype=np.float64)


def _true_from_mean_rad(mean_anomaly_rad: ArrayLike, eccentricity: float) -> NDArray[np.float64]:
    """True anomaly from mean anomaly [rad], continuous across revolutions."""
    ecc = _eccentric_from_mean_rad(mean_anomaly_rad, eccentricity)
    turns = np.floor((ecc + math.pi) / _TWO_PI)
    local = ecc - turns * _TWO_PI
    e = eccentricity
    nu = 2.0 * np.arctan2(
        math.sqrt(1.0 + e) * np.sin(local / 2), math.sqrt(1.0 - e) * np.cos(local / 2)
    )
    return np.asarray(turns * _TWO_PI + nu, dtype=np.float64)


def sun_synchronous_inclination(
    planet: Planet, *, altitude: float, eccentricity: float = 0.0, year: float = _TROPICAL_YEAR_S
) -> float:
    """Inclination [deg] whose secular J2 node drift is one turn per ``year`` [s].

    ``altitude`` [m] is that of a circular orbit, or the semi-major axis minus
    the planet radius for an eccentric one. Raises :class:`ValueError` when the
    planet's J2 cannot turn the node that fast at this altitude.
    """
    if planet.j2 <= 0.0:
        msg = "a sun-synchronous orbit needs a planet with a positive j2"
        raise ValueError(msg)
    a = planet.radius + altitude
    p = a * (1.0 - eccentricity**2)
    n = math.sqrt(planet.mu / a**3)
    rate = _TWO_PI / year
    cos_i = -rate / (1.5 * n * planet.j2 * (planet.radius / p) ** 2)
    if abs(cos_i) > 1.0:
        msg = f"no sun-synchronous inclination at altitude {altitude} m"
        raise ValueError(msg)
    return math.degrees(math.acos(cos_i))


@dataclass(frozen=True, kw_only=True)
class Keplerian:
    """An elliptic orbit about the planet.

    Altitudes [m] are above the planet's surface; ``apogee_altitude`` defaults
    to ``perigee_altitude`` (a circular orbit). Angles [deg]: ``inclination``,
    ``raan`` (right ascension of the ascending node), ``argument_of_periapsis``
    and ``anomaly_at_epoch``, the true anomaly at time ``epoch_time`` [s] of the
    mission clock. With ``secular_j2`` the node and the periapsis drift at
    their mean J2 rates from the epoch and the mean motion takes its J2
    correction; otherwise the ellipse is fixed in the inertial frame.
    """

    perigee_altitude: float
    apogee_altitude: float | None = None
    inclination: float = 0.0
    raan: float = 0.0
    argument_of_periapsis: float = 0.0
    anomaly_at_epoch: float = 0.0
    epoch_time: float = 0.0
    secular_j2: bool = False

    def __post_init__(self) -> None:
        apogee = self.perigee_altitude if self.apogee_altitude is None else self.apogee_altitude
        values = [self.perigee_altitude, apogee, self.inclination, self.raan]
        values += [self.argument_of_periapsis, self.anomaly_at_epoch, self.epoch_time]
        if not all(math.isfinite(v) for v in values):
            msg = f"orbit elements must be finite numbers, got {values}"
            raise ValueError(msg)
        if not self.perigee_altitude > 0.0 or apogee < self.perigee_altitude:
            msg = (
                "orbit needs 0 < perigee altitude <= apogee altitude, "
                f"got {self.perigee_altitude} and {apogee} m"
            )
            raise ValueError(msg)

    @classmethod
    def from_elements(
        cls,
        planet: Planet,
        *,
        semi_major_axis: float,
        eccentricity: float,
        inclination: float = 0.0,
        raan: float = 0.0,
        argument_of_periapsis: float = 0.0,
        anomaly_at_epoch: float = 0.0,
        epoch_time: float = 0.0,
        secular_j2: bool = False,
    ) -> Keplerian:
        """An orbit from its semi-major axis [m] and eccentricity."""
        rp = semi_major_axis * (1.0 - eccentricity)
        ra = semi_major_axis * (1.0 + eccentricity)
        return cls(
            perigee_altitude=rp - planet.radius,
            apogee_altitude=ra - planet.radius,
            inclination=inclination,
            raan=raan,
            argument_of_periapsis=argument_of_periapsis,
            anomaly_at_epoch=anomaly_at_epoch,
            epoch_time=epoch_time,
            secular_j2=secular_j2,
        )

    def period(self, planet: Planet) -> float:
        """Anomalistic period [s], from one periapsis passage to the next."""
        return _TWO_PI / _KeplerTrack(self, planet).mean_motion_rad

    def time_at(self, planet: Planet, anomaly: ArrayLike) -> NDArray[np.float64]:
        """Clock times [s] at the given true anomalies [deg], counted from the epoch."""
        track = _KeplerTrack(self, planet)
        return track.time_at(np.atleast_1d(np.asarray(anomaly, dtype=np.float64)))

    def anomaly_at(self, planet: Planet, time: ArrayLike) -> NDArray[np.float64]:
        """Continuous true anomalies [deg] at the given clock times [s]."""
        track = _KeplerTrack(self, planet)
        return track.anomaly_at(np.atleast_1d(np.asarray(time, dtype=np.float64)))

    def state(
        self, planet: Planet, anomaly: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Position [m] and velocity [m/s], ``(n, 3)``, at the given true anomalies [deg]."""
        track = _KeplerTrack(self, planet)
        nu = np.atleast_1d(np.asarray(anomaly, dtype=np.float64))
        return track.states(nu, track.time_at(nu))


@dataclass(frozen=True)
class _KeplerTrack:
    """A Keplerian orbit about a given planet: sizes and rates (radians, seconds)."""

    orbit: Keplerian
    planet: Planet
    semi_major_axis: float = field(init=False)
    eccentricity: float = field(init=False)
    semi_latus_rectum: float = field(init=False)
    mean_motion_rad: float = field(init=False)
    raan_rate_rad: float = field(init=False)
    periapsis_rate_rad: float = field(init=False)

    def __post_init__(self) -> None:
        o, pl = self.orbit, self.planet
        apogee = o.perigee_altitude if o.apogee_altitude is None else o.apogee_altitude
        if not o.perigee_altitude > 0.0 or apogee < o.perigee_altitude:
            msg = (
                "orbit needs 0 < perigee altitude <= apogee altitude, "
                f"got {o.perigee_altitude} and {apogee} m"
            )
            raise ValueError(msg)
        rp, ra = pl.radius + o.perigee_altitude, pl.radius + apogee
        a = 0.5 * (rp + ra)
        e = (ra - rp) / (ra + rp)
        p = a * (1.0 - e * e)
        n0 = math.sqrt(pl.mu / a**3)
        raan_rate = periapsis_rate = 0.0
        n = n0
        if o.secular_j2:
            k = 1.5 * n0 * pl.j2 * (pl.radius / p) ** 2
            ci = math.cos(math.radians(o.inclination))
            raan_rate = -k * ci
            periapsis_rate = 0.5 * k * (5.0 * ci * ci - 1.0)
            n = n0 + 0.5 * k * math.sqrt(1.0 - e * e) * (3.0 * ci * ci - 1.0)
        for name, value in (
            ("semi_major_axis", a),
            ("eccentricity", e),
            ("semi_latus_rectum", p),
            ("mean_motion_rad", n),
            ("raan_rate_rad", raan_rate),
            ("periapsis_rate_rad", periapsis_rate),
        ):
            object.__setattr__(self, name, value)

    def mean_anomaly_rad(self, true_anomaly: NDArray[np.float64]) -> NDArray[np.float64]:
        return _mean_from_true_rad(np.radians(true_anomaly), self.eccentricity)

    def time_at(self, true_anomaly: NDArray[np.float64]) -> NDArray[np.float64]:
        m_epoch = float(self.mean_anomaly_rad(np.array(self.orbit.anomaly_at_epoch)))
        delta = (self.mean_anomaly_rad(true_anomaly) - m_epoch) / self.mean_motion_rad
        return np.asarray(self.orbit.epoch_time + delta, dtype=np.float64)

    def anomaly_at(self, time: NDArray[np.float64]) -> NDArray[np.float64]:
        m_epoch = float(self.mean_anomaly_rad(np.array(self.orbit.anomaly_at_epoch)))
        mean = m_epoch + self.mean_motion_rad * (time - self.orbit.epoch_time)
        return np.degrees(_true_from_mean_rad(mean, self.eccentricity))

    def states(
        self, true_anomaly: NDArray[np.float64], time: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Position and velocity at true anomalies [deg]; ``time`` [s] sets the drift."""
        nu = np.radians(true_anomaly)
        since = np.broadcast_to(
            np.asarray(time, dtype=np.float64) - self.orbit.epoch_time, nu.shape
        )
        o = self.orbit
        e, p = self.eccentricity, self.semi_latus_rectum
        raan = math.radians(o.raan) + self.raan_rate_rad * since
        aop = math.radians(o.argument_of_periapsis) + self.periapsis_rate_rad * since
        rot = rotation_z(raan) @ rotation_x(math.radians(o.inclination)) @ rotation_z(aop)
        radius = p / (1.0 + e * np.cos(nu))
        r_pf = np.stack([radius * np.cos(nu), radius * np.sin(nu), np.zeros_like(nu)], axis=-1)
        # in-plane speed of the anomaly's motion; J2 scales it with the mean motion
        n0 = math.sqrt(self.planet.mu / self.semi_major_axis**3)
        speed = math.sqrt(self.planet.mu / p) * self.mean_motion_rad / n0
        v_pf = np.stack([-speed * np.sin(nu), speed * (e + np.cos(nu)), np.zeros_like(nu)], axis=-1)
        position = np.einsum("nij,nj->ni", rot, r_pf)
        velocity = np.einsum("nij,nj->ni", rot, v_pf)
        if o.secular_j2:
            # the frame turns: the node about Z and the periapsis in the plane
            velocity = velocity + self.raan_rate_rad * np.cross([0.0, 0.0, 1.0], position)
            velocity = velocity + self.periapsis_rate_rad * np.cross(rot[:, :, 2], position)
        return position, velocity


def _frozen(values: ArrayLike, shape_text: str, *, columns: int | None) -> NDArray[np.float64]:
    arr = np.array(values, dtype=np.float64)
    if columns is None:
        if arr.ndim != 1:
            msg = f"expected {shape_text}, got shape {arr.shape}"
            raise ValueError(msg)
    elif arr.ndim != 2 or arr.shape[1] != columns:
        msg = f"expected {shape_text}, got shape {arr.shape}"
        raise ValueError(msg)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, eq=False, kw_only=True)
class Ephemeris:
    """Positions [m] and velocities [m/s] in the inertial frame at increasing clock times [s].

    ``time`` is ``(n,)``, ``position`` and ``velocity`` are ``(n, 3)``; the
    arrays are copied and kept read-only. ``epoch`` is the UTC date of time 0,
    such as ``"2026-12-28T12:00:00"``, when the orbit has one; given to
    :class:`~pycanha.orbit.Sun` too, it puts the Sun where it is on that date.
    """

    time: NDArray[np.float64]
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    epoch: str | None = None

    def __post_init__(self) -> None:
        if self.epoch is not None:
            Instant.from_text(self.epoch)
        t = _frozen(self.time, "time (n,)", columns=None)
        r = _frozen(self.position, "position (n, 3)", columns=3)
        v = _frozen(self.velocity, "velocity (n, 3)", columns=3)
        if not (t.size == r.shape[0] == v.shape[0]) or t.size < 2:
            msg = "an ephemeris needs at least two rows of time, position and velocity"
            raise ValueError(msg)
        whole = np.isfinite(np.column_stack((t, r, v))).all(axis=1)
        if not whole.all():
            msg = (
                f"the time, position or velocity in row {np.argmin(whole)} of the ephemeris "
                "is not finite"
            )
            raise ValueError(msg)
        if np.any(np.diff(t) <= 0.0):
            msg = "ephemeris times must increase strictly"
            raise ValueError(msg)
        object.__setattr__(self, "time", t)
        object.__setattr__(self, "position", r)
        object.__setattr__(self, "velocity", v)

    @classmethod
    def from_table(cls, table: ArrayLike) -> Ephemeris:
        """An ephemeris from an ``(n, 7)`` table of ``t, x, y, z, vx, vy, vz``."""
        tab = np.asarray(table, dtype=np.float64)
        if tab.ndim != 2 or tab.shape[1] != 7:
            msg = f"an ephemeris table is (n, 7): t, x, y, z, vx, vy, vz; got {tab.shape}"
            raise ValueError(msg)
        return cls(time=tab[:, 0], position=tab[:, 1:4], velocity=tab[:, 4:7])

    def interpolate(self, time: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Position and velocity at any time within the table, by cubic Hermite interpolation.

        Each interval uses the positions and velocities at both ends, so the
        path is continuous in position and velocity.
        """
        t = np.atleast_1d(np.asarray(time, dtype=np.float64))
        if np.any(t < self.time[0]) or np.any(t > self.time[-1]):
            msg = "ephemeris interpolation outside the table's time span"
            raise ValueError(msg)
        k = np.clip(np.searchsorted(self.time, t, side="right") - 1, 0, self.time.size - 2)
        h = (self.time[k + 1] - self.time[k])[:, None]
        s = ((t - self.time[k]) / h[:, 0])[:, None]
        p0, p1 = self.position[k], self.position[k + 1]
        m0, m1 = self.velocity[k] * h, self.velocity[k + 1] * h
        s2, s3 = s * s, s * s * s
        pos = (
            (2 * s3 - 3 * s2 + 1) * p0
            + (s3 - 2 * s2 + s) * m0
            + (-2 * s3 + 3 * s2) * p1
            + (s3 - s2) * m1
        )
        dpos = (
            (6 * s2 - 6 * s) * p0
            + (3 * s2 - 4 * s + 1) * m0
            + (-6 * s2 + 6 * s) * p1
            + (3 * s2 - 2 * s) * m1
        )
        return pos, dpos / h
