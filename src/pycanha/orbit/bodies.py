"""The central planet and the Sun, in the planet-centred inertial frame.

The inertial frame has its origin at the planet's centre, its XY plane on the
planet's equator and its X axis along a fixed reference direction (for the
Earth, the vernal equinox); Z is the planet's rotation axis. Throughout the
package angles are in degrees, angular rates in degrees per second, lengths in
metres and times in seconds; a name ending in ``_rad`` is in radians.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._dates import CENTURY, Instant
from ._frames import sun_in_j2000
from ._geometry import rotation_y, rotation_z, unit

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ASTRONOMICAL_UNIT",
    "STEFAN_BOLTZMANN",
    "SUN_RADIUS",
    "SUN_TEMPERATURE",
    "Planet",
    "Sun",
    "SurfaceMap",
]

#: Stefan-Boltzmann constant [W m^-2 K^-4] (CODATA 2018, exact).
STEFAN_BOLTZMANN = 5.670374419e-8
#: Astronomical unit [m] (IAU 2012 Resolution B2).
ASTRONOMICAL_UNIT = 1.495978707e11
#: Nominal solar radius [m] (IAU 2015 Resolution B3).
SUN_RADIUS = 6.957e8
#: Nominal effective temperature of the Sun [K] (IAU 2015 Resolution B3).
SUN_TEMPERATURE = 5772.0


@dataclass(frozen=True, eq=False, kw_only=True)
class SurfaceMap:
    """A planet property on a latitude-longitude matrix tied to the Sun.

    Rows are latitudes in equal steps from +90 degrees in the first row down
    to -90 in the last, as a map is drawn with north at the top; columns are
    longitudes in equal steps from ``-180 + 360 / n`` to +180 degrees (the
    -180 column would repeat +180). Latitude and longitude are measured on a
    frame fixed to the Sun: (0, 0) is the sub-solar point, the prime meridian
    contains the planet's axis, latitude grows towards the north pole and
    longitude towards the east. ``latitude_offset`` and ``longitude_offset``
    [deg] turn the matrix on the sphere so that its (0, 0) sits at that
    position of the Sun frame instead: with ``latitude_offset`` equal to minus
    the Sun's declination the matrix latitudes are the planet's own. Values are
    read by bilinear interpolation or from the nearest matrix point.
    """

    values: NDArray[np.float64]
    latitude_offset: float = 0.0
    longitude_offset: float = 0.0
    interpolate: bool = True

    def __post_init__(self) -> None:
        v = np.array(self.values, dtype=np.float64)
        if v.ndim != 2 or v.shape[0] < 2 or v.shape[1] < 1:
            msg = f"a surface map is a matrix of at least 2 latitudes x 1 longitude, got {v.shape}"
            raise ValueError(msg)
        v.setflags(write=False)
        object.__setattr__(self, "values", v)

    def frame(self, sun_direction: ArrayLike) -> NDArray[np.float64]:
        """The matrix frame in inertial axes, ``(n, 3, 3)``.

        ``sun_direction`` points from the planet's centre to the Sun, ``(n, 3)``.
        The columns are the directions of (0, 0), of (0, 90 east) and of the
        matrix's north pole.
        """
        x = unit(np.atleast_2d(np.asarray(sun_direction, dtype=np.float64)))
        north = np.array([0.0, 0.0, 1.0])
        z = north - np.sum(x * north, axis=-1, keepdims=True) * x
        if np.any(np.linalg.norm(z, axis=-1) < 1e-12):
            msg = "a surface map needs the Sun off the planet's poles"
            raise ValueError(msg)
        z = unit(z)
        sun_frame = np.stack([x, np.cross(z, x), z], axis=-1)
        turn = rotation_z(math.radians(self.longitude_offset)) @ rotation_y(
            -math.radians(self.latitude_offset)
        )
        return np.asarray(sun_frame @ turn, dtype=np.float64)

    def evaluate(self, points: ArrayLike, *, power: int = 1) -> NDArray[np.float64]:
        """Values at unit points ``(m, 3)`` written in the matrix frame.

        The matrix is raised to ``power`` before it is read: ``power=4`` reads a
        temperature map as emitted flux.
        """
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        lat = np.degrees(np.arcsin(np.clip(p[:, 2], -1.0, 1.0)))
        lon = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
        return self.read(lat, lon, power=power)

    def read(
        self, latitude: NDArray[np.float64], longitude: NDArray[np.float64], *, power: int = 1
    ) -> NDArray[np.float64]:
        """Values at matrix-frame latitudes and longitudes [deg]; see :meth:`evaluate`."""
        v = self.values**power
        n_lat, n_lon = v.shape
        lat, lon = latitude, longitude
        u = (90.0 - lat) / (180.0 / (n_lat - 1))  # row index: 0 at the north end
        w = ((lon + 180.0) / (360.0 / n_lon) - 1.0) % n_lon
        if not self.interpolate:
            i = np.clip(np.rint(u).astype(np.int64), 0, n_lat - 1)
            j = np.rint(w).astype(np.int64) % n_lon
            return np.asarray(v[i, j], dtype=np.float64)
        i0 = np.clip(np.floor(u).astype(np.int64), 0, n_lat - 2)
        fu = np.clip(u - i0, 0.0, 1.0)
        j0 = np.floor(w).astype(np.int64) % n_lon
        j1 = (j0 + 1) % n_lon
        fw = w - np.floor(w)
        top = v[i0, j0] * (1.0 - fw) + v[i0, j1] * fw
        bottom = v[i0 + 1, j0] * (1.0 - fw) + v[i0 + 1, j1] * fw
        return np.asarray(top * (1.0 - fu) + bottom * fu, dtype=np.float64)


@dataclass(frozen=True, eq=False, kw_only=True)
class Planet:
    """A spherical central body and what it radiates.

    ``mu`` is the gravitational parameter G M [m^3/s^2]; ``j2`` the second
    zonal harmonic, used only by an orbit that asks for its secular drift.
    The planet emits as a grey diffuse body at ``ir_temperature`` [K] with
    ``ir_emissivity`` and reflects sunlight diffusely with ``albedo``; each of
    the two is a constant or a :class:`SurfaceMap`. Both default to zero: a
    planet without them gives no planet loads.
    """

    radius: float
    mu: float
    j2: float = 0.0
    albedo: float | SurfaceMap = 0.0
    ir_temperature: float | SurfaceMap = 0.0
    ir_emissivity: float = 1.0

    def __post_init__(self) -> None:
        if not self.radius > 0.0:
            msg = f"planet radius must be positive, got {self.radius}"
            raise ValueError(msg)
        if not self.mu > 0.0:
            msg = f"planet mu must be positive, got {self.mu}"
            raise ValueError(msg)

    @classmethod
    def from_surface_gravity(cls, *, radius: float, gravity: float, j2: float = 0.0) -> Planet:
        """A planet given its radius and the gravitational acceleration at its surface.

        The two are related by ``mu = gravity * radius ** 2``.
        """
        return cls(radius=radius, mu=gravity * radius * radius, j2=j2)

    @classmethod
    def earth(cls) -> Planet:
        """The Earth: WGS 84 equatorial radius and mu, EGM2008 J2; no albedo or emission set."""
        return cls(radius=6.378137e6, mu=3.986004418e14, j2=1.08262668e-3)


@dataclass(frozen=True, eq=False, kw_only=True)
class Sun:
    """Where the Sun is and how strongly it shines.

    The Sun's centre is at ``distance`` from the planet's centre, in the
    direction given by its right ascension (from the X axis, in the equatorial
    plane) and declination (from the equatorial plane), both in degrees. The
    right ascension is the one at ``reference_time`` [s] of the mission's
    clock; ``precession_rate`` [deg/s] turns it from there: a Sun that moves
    relative to the orbit, as for a sun-synchronous orbit seen in a frame fixed
    to the stars.

    ``epoch``, the UTC date of time 0 of the clock (``"2026-12-28T12:00:00"``),
    replaces all of these: the Sun is then where the Earth sees it at each
    time, within 0.015 degrees from 1972 to 2100, on the mean equator and
    equinox of J2000, the axes of an orbit read from a file.

    The irradiance at a point is ``sigma T^4 (R / d)^2``, ``d`` the point's
    distance from the Sun's centre and ``sigma`` the mission's
    Stefan-Boltzmann constant, unless ``constant`` gives a fixed value [W/m^2]
    for every position. The planet's shadow is cast by the Sun at its
    position.

    The sunlight reaching the spacecraft travels from the Sun's centre to it.
    ``light_distance`` [m], when given, moves only the source of those rays to
    another distance along the same planet-to-Sun line (the shadow and the
    irradiance keep the Sun's position), so that the rays can match a tool that
    draws them from a fixed distance. With ``infinitely_far`` the rays and the
    shadow are parallel to the planet-to-Sun line at every position.

    ``pointing_line`` is the line a body vector pointed at the Sun follows:
    ``"planet"`` (default) parallel to the planet-to-Sun line, the same for
    every position of an orbit, or ``"craft"`` from the spacecraft to the Sun's
    centre, which turns with the orbit's parallax.
    """

    right_ascension: float = 0.0
    declination: float = 0.0
    distance: float = ASTRONOMICAL_UNIT
    precession_rate: float = 0.0
    reference_time: float = 0.0
    radius: float = SUN_RADIUS
    temperature: float = SUN_TEMPERATURE
    constant: float | None = None
    light_distance: float | None = None
    infinitely_far: bool = False
    pointing_line: Literal["craft", "planet"] = "planet"
    epoch: str | None = None

    def __post_init__(self) -> None:
        if self.epoch is not None:
            Instant.from_text(self.epoch)
            placed = (self.right_ascension, self.declination, self.precession_rate)
            if any(placed) or self.reference_time or self.distance != ASTRONOMICAL_UNIT:
                msg = (
                    "epoch gives the place of the Sun: no right_ascension, declination, "
                    "distance, precession_rate or reference_time with it"
                )
                raise ValueError(msg)
        if not (math.isfinite(self.distance) and self.distance > 0.0):
            msg = (
                "sun distance must be positive and finite (use infinitely_far=True "
                f"for parallel rays from the planet's centre), got {self.distance}"
            )
            raise ValueError(msg)
        if self.constant is not None and not self.constant > 0.0:
            msg = f"solar constant must be positive when given, got {self.constant}"
            raise ValueError(msg)
        if self.light_distance is not None and not (
            math.isfinite(self.light_distance) and self.light_distance > 0.0
        ):
            msg = (
                f"light_distance must be positive and finite when given, got {self.light_distance}"
            )
            raise ValueError(msg)
        if self.pointing_line not in ("craft", "planet"):
            msg = f"pointing_line is 'craft' or 'planet', got {self.pointing_line!r}"
            raise ValueError(msg)

    def position(self, time: ArrayLike) -> NDArray[np.float64]:
        """The Sun's centre in the inertial frame [m], ``(n, 3)``, at clock times [s]."""
        t = np.atleast_1d(np.asarray(time, dtype=np.float64))
        if self.epoch is not None:
            start = Instant.from_text(self.epoch).centuries
            return sun_in_j2000(start + t / CENTURY) * ASTRONOMICAL_UNIT
        ra = np.radians(self.right_ascension + self.precession_rate * (t - self.reference_time))
        dec = math.radians(self.declination)
        out = np.empty((t.size, 3))
        out[:, 0] = math.cos(dec) * np.cos(ra)
        out[:, 1] = math.cos(dec) * np.sin(ra)
        out[:, 2] = math.sin(dec)
        return out * self.distance

    def irradiance(
        self, distance: ArrayLike, *, stefan_boltzmann: float = STEFAN_BOLTZMANN
    ) -> NDArray[np.float64]:
        """Solar irradiance [W/m^2] at the given distances [m] from the Sun's centre."""
        d = np.asarray(distance, dtype=np.float64)
        if self.constant is not None:
            return np.full(d.shape, self.constant)
        emitted = stefan_boltzmann * self.temperature**4
        return np.asarray(emitted * (self.radius / d) ** 2, dtype=np.float64)
