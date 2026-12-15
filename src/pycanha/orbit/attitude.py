"""Attitude laws: how the spacecraft's body frame is turned at each orbit position.

A law returns, for every position, the rotation matrix that takes a vector
from the body frame (the frame the geometry is modelled in) to the inertial
frame: its columns are the body X, Y and Z axes written in inertial
coordinates.

* :class:`Pointing` lines a body vector up with a direction (the primary
  pair), then turns about it until a second body vector comes as close as it
  can to a second direction.
* :class:`LocalFrame` uses one of the classic local orbital frames.
* :class:`Euler` angles may follow either of them, to offset or to spin the
  body about its own axes.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from .. import log
from ._geometry import rotation_x, rotation_y, rotation_z, unit

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = ["DIRECTIONS", "AttitudeLaw", "Euler", "LocalFrame", "OrbitState", "Pointing"]

#: A body vector: a signed axis name or three components in the body frame.
type BodyVector = str | tuple[float, float, float] | NDArray[np.float64]
#: A pointing direction: a named direction or three components in the inertial frame.
type Direction = str | tuple[float, float, float] | NDArray[np.float64]
#: An angle [deg]: a constant, an ``(m, 2)`` table of (time, angle), or a function of time.
type AngleSpec = (
    float
    | np.floating[Any]
    | np.integer[Any]
    | NDArray[np.float64]
    | Sequence[Sequence[float]]
    | Callable[[NDArray[np.float64]], ArrayLike]
)

_AXES = {
    "+X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
    "+Z": (0.0, 0.0, 1.0),
    "-Z": (0.0, 0.0, -1.0),
}

#: Other spellings accepted for the named directions.
_DIRECTION_ALIASES = {
    "true_sun": "sun",
    "anti_true_sun": "anti_sun",
    "normal_to_orbit": "orbit_normal",
    "anti_normal_to_orbit": "anti_orbit_normal",
}

#: The named pointing directions.
DIRECTIONS = (
    "nadir",
    "zenith",
    "sun",
    "anti_sun",
    "velocity",
    "anti_velocity",
    "orbit_normal",
    "anti_orbit_normal",
)


@dataclass(frozen=True, eq=False, kw_only=True)
class OrbitState:
    """What an attitude law is given at each of ``n`` positions (inertial frame).

    ``time`` is the mission clock [s]. ``sun_pointing`` is the unit vector a
    body vector pointed at the Sun follows (see :attr:`Sun.pointing_line
    <pycanha.orbit.Sun.pointing_line>`); ``sun_position`` is the Sun's centre
    seen from the planet's centre [m].
    """

    time: NDArray[np.float64]
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    sun_position: NDArray[np.float64]
    sun_pointing: NDArray[np.float64]

    def direction(self, name: str) -> NDArray[np.float64]:
        """A named direction at every position, ``(n, 3)``, not normalised."""
        key = _DIRECTION_ALIASES.get(name.lower(), name.lower())
        r, v = self.position, self.velocity
        table: dict[str, Callable[[], NDArray[np.float64]]] = {
            "nadir": lambda: -r,
            "zenith": lambda: r,
            "sun": lambda: self.sun_pointing,
            "anti_sun": lambda: -self.sun_pointing,
            "velocity": lambda: v,
            "anti_velocity": lambda: -v,
            "orbit_normal": lambda: np.cross(r, v),
            "anti_orbit_normal": lambda: -np.cross(r, v),
        }
        if key not in table:
            msg = f"unknown pointing direction {name!r}; expected one of {DIRECTIONS} or a vector"
            raise ValueError(msg)
        return np.asarray(table[key](), dtype=np.float64)


class AttitudeLaw(Protocol):
    """Anything that turns orbit states into body-to-inertial rotation matrices."""

    def body_to_inertial(self, state: OrbitState) -> NDArray[np.float64]:
        """``(n, 3, 3)`` rotations; column ``k`` is body axis ``k`` in the inertial frame."""
        ...


def _body_vector(spec: BodyVector) -> NDArray[np.float64]:
    if isinstance(spec, str):
        key = spec.upper() if spec[:1] in "+-" else "+" + spec.upper()
        if key not in _AXES:
            msg = f"unknown body axis {spec!r}; expected one of {tuple(_AXES)} or a vector"
            raise ValueError(msg)
        return np.array(_AXES[key])
    v = np.asarray(spec, dtype=np.float64)
    if v.shape != (3,) or not np.all(np.isfinite(v)) or not np.any(v):
        msg = f"a body vector is three finite numbers, not all zero; got {spec!r}"
        raise ValueError(msg)
    return unit(v)


def _check_direction(spec: Direction) -> None:
    """Refuse an unknown direction name or a vector that is not three finite, non-zero numbers."""
    if isinstance(spec, str):
        key = _DIRECTION_ALIASES.get(spec.lower(), spec.lower())
        if key not in DIRECTIONS:
            msg = f"unknown pointing direction {spec!r}; expected one of {DIRECTIONS} or a vector"
            raise ValueError(msg)
        return
    v = np.asarray(spec, dtype=np.float64)
    if v.shape != (3,) or not np.all(np.isfinite(v)) or not np.any(v):
        msg = f"a pointing direction vector is three finite numbers, not all zero; got {spec!r}"
        raise ValueError(msg)


def _direction(spec: Direction, state: OrbitState) -> NDArray[np.float64]:
    n = state.position.shape[0]
    if isinstance(spec, str):
        return state.direction(spec)
    return np.broadcast_to(np.asarray(spec, dtype=np.float64).reshape(3), (n, 3))


def _parallel(first: NDArray[np.float64], second: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Where ``second`` has no component across ``first`` (relative to its length)."""
    e1 = unit(first)
    rest = second - np.sum(second * e1, axis=-1, keepdims=True) * e1
    scale = np.maximum(np.linalg.norm(second, axis=-1), np.finfo(float).tiny)
    return np.asarray(np.linalg.norm(rest, axis=-1) <= 1e-12 * scale)


def _triad(first: NDArray[np.float64], second: NDArray[np.float64]) -> NDArray[np.float64]:
    """Orthonormal frames ``(n, 3, 3)``.

    Column 0 lies along ``first``, column 1 in the plane of ``first`` and ``second``.
    """
    e1 = unit(first)
    rest = second - np.sum(second * e1, axis=-1, keepdims=True) * e1
    e2 = unit(rest)
    return np.asarray(np.stack([e1, e2, np.cross(e1, e2)], axis=-1), dtype=np.float64)


def _angle_values(
    spec: AngleSpec, time: NDArray[np.float64], *, unwrap: bool
) -> NDArray[np.float64]:
    if isinstance(spec, float | int | np.floating | np.integer | numbers.Real):
        return np.full(time.shape, float(spec))
    if not isinstance(spec, np.ndarray | Sequence):
        values = np.asarray(spec(time), dtype=np.float64)
        return np.broadcast_to(values, time.shape).copy()
    arr = np.asarray(spec, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(time.shape, float(arr))
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
        msg = f"an angle table is (m, 2) rows of (time, angle); got shape {arr.shape}"
        raise ValueError(msg)
    times, values = arr[:, 0], arr[:, 1]
    if np.any(np.diff(times) <= 0.0):
        msg = "angle table times must increase strictly"
        raise ValueError(msg)
    if unwrap:
        values = np.unwrap(values, period=360.0)
    return np.interp(time, times, values)


@dataclass(frozen=True, eq=False, kw_only=True)
class Euler:
    """Three rotations of the body about its own axes, applied after a pointing law.

    * ``phi`` turns the body's Y axis towards its X axis, about Z;
    * ``psi`` turns X towards Z, about Y;
    * ``omega`` turns Y towards Z, about X.

    Each rotation is about the axes as left by the ones before it, taken in
    ``order`` (default ``phi, psi, omega``). An angle [deg] is a constant, an
    ``(m, 2)`` table of (time [s], angle) on the mission clock read linearly
    and held beyond its ends, or a function of the clock time; the matching
    ``*_rate`` [deg/s] adds ``rate * (time - start_time)``. A table is read as
    written, so a step between rows larger than 180 degrees turns the long
    way; with ``unwrap`` such steps are read the short way round instead.
    """

    phi: AngleSpec = 0.0
    psi: AngleSpec = 0.0
    omega: AngleSpec = 0.0
    phi_rate: float = 0.0
    psi_rate: float = 0.0
    omega_rate: float = 0.0
    order: tuple[str, str, str] = ("phi", "psi", "omega")
    start_time: float = 0.0
    unwrap: bool = False

    def __post_init__(self) -> None:
        if sorted(self.order) != ["omega", "phi", "psi"]:
            msg = f"euler order must name phi, psi and omega once each, got {self.order}"
            raise ValueError(msg)
        for name in ("phi", "psi", "omega"):
            spec = getattr(self, name)
            kinds = float | int | np.floating | np.integer | numbers.Real | np.ndarray | Sequence
            if isinstance(spec, str) or not (isinstance(spec, kinds) or callable(spec)):
                msg = f"euler {name} is a number, an (m, 2) table or a function, got {spec!r}"
                raise TypeError(msg)
            if not callable(spec):
                _angle_values(spec, np.zeros(1), unwrap=False)  # a table's shape and order
            rate = getattr(self, f"{name}_rate")
            if not math.isfinite(rate):
                msg = f"euler {name}_rate must be finite, got {rate}"
                raise ValueError(msg)

    def angles(self, time: ArrayLike) -> dict[str, NDArray[np.float64]]:
        """The three angles [deg] at the given clock times [s]."""
        t = np.atleast_1d(np.asarray(time, dtype=np.float64))
        tau = t - self.start_time
        specs = {
            "phi": (self.phi, self.phi_rate),
            "psi": (self.psi, self.psi_rate),
            "omega": (self.omega, self.omega_rate),
        }
        return {
            k: _angle_values(s, t, unwrap=self.unwrap) + rate * tau
            for k, (s, rate) in specs.items()
        }

    def matrix(self, time: ArrayLike) -> NDArray[np.float64]:
        """``(n, 3, 3)``: turned body axes (columns) in the frame before the rotations."""
        ang = {k: np.radians(v) for k, v in self.angles(time).items()}
        make = {
            "phi": lambda a: rotation_z(-a),
            "psi": lambda a: rotation_y(-a),
            "omega": rotation_x,
        }
        n = next(iter(ang.values())).shape[0]
        out = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        for name in self.order:
            out = out @ make[name](ang[name])
        return out


def _apply_euler(
    base: NDArray[np.float64], euler: Euler | None, state: OrbitState
) -> NDArray[np.float64]:
    if euler is None:
        return base
    return np.asarray(base @ euler.matrix(state.time), dtype=np.float64)


@dataclass(frozen=True, eq=False, kw_only=True)
class Pointing:
    """Primary and secondary pointing, then optional Euler rotations.

    Each pair is ``(body_vector, direction)``. A body vector is ``"+X"`` ...
    ``"-Z"`` or three components in the body frame. A direction is one of
    ``nadir``, ``zenith``, ``sun``, ``anti_sun``, ``velocity``,
    ``anti_velocity``, ``orbit_normal`` (along position x velocity) and
    ``anti_orbit_normal`` -- also spelled ``true_sun``, ``anti_true_sun``,
    ``normal_to_orbit`` and ``anti_normal_to_orbit`` -- or three components in
    the inertial frame (a fixed direction among the stars).

    The primary body vector is put exactly on the primary direction; the body
    is then turned about it so that the secondary body vector lies in the
    plane of the two directions, on the side of the secondary one. Where the
    two directions are parallel that plane is undefined: the secondary axis as
    turned at the nearest position where it is defined (the earlier one on a
    tie) takes the secondary direction's place, and a warning is logged.
    """

    primary: tuple[BodyVector, Direction]
    secondary: tuple[BodyVector, Direction]
    euler: Euler | None = None

    def __post_init__(self) -> None:
        for name, pair in (("primary", self.primary), ("secondary", self.secondary)):
            if not (isinstance(pair, tuple) and len(pair) == 2):
                msg = f"{name} pointing is a (body vector, direction) pair, got {pair!r}"
                raise ValueError(msg)
            _body_vector(pair[0])
            _check_direction(pair[1])
        b1, b2 = _body_vector(self.primary[0]), _body_vector(self.secondary[0])
        if _parallel(b1[None, :], b2[None, :])[0]:
            msg = "primary and secondary body vectors are parallel"
            raise ValueError(msg)

    def body_to_inertial(self, state: OrbitState) -> NDArray[np.float64]:
        """``(n, 3, 3)`` body-to-inertial rotations at the states' positions."""
        first = _direction(self.primary[1], state)
        second = np.array(_direction(self.secondary[1], state), dtype=np.float64)
        bad = _parallel(first, second)
        if np.any(bad):
            good = np.flatnonzero(~bad)
            if good.size == 0:
                msg = "primary and secondary pointing are parallel at every position"
                raise ValueError(msg)
            where = np.flatnonzero(bad)
            nearest = good[np.clip(np.searchsorted(good, where), 0, good.size - 1)]
            before = good[np.clip(np.searchsorted(good, where) - 1, 0, good.size - 1)]
            pick = np.where(np.abs(before - where) <= np.abs(nearest - where), before, nearest)
            # the secondary axis as turned at that position (across its primary direction)
            second[where] = _triad(first[pick], second[pick])[:, :, 1]
            if np.any(_parallel(first[where], second[where])):
                msg = f"primary and secondary pointing are parallel at position {int(where[0])}"
                raise ValueError(msg)
            log.warning(
                f"pointing: primary and secondary directions parallel at {where.size} "
                f"position(s), first {int(where[0])}; the nearest defined secondary is used"
            )
        inertial = _triad(first, second)
        b1, b2 = _body_vector(self.primary[0]), _body_vector(self.secondary[0])
        body = _triad(b1[None, :], b2[None, :])[0]
        return _apply_euler(inertial @ body.T, self.euler, state)


@dataclass(frozen=True, eq=False, kw_only=True)
class LocalFrame:
    """A local orbital frame as the body frame, then optional Euler rotations.

    ``orientation``:

    * ``"planet"`` -- +Z to the local zenith, +X in the orbital plane
      perpendicular to Z on the side of the velocity, +Y completing the frame;
    * ``"true_sun"`` -- +Z to the Sun along the planet-to-Sun line, +Y in the
      equatorial plane, +X on the side of the planet's north pole;
    * ``"sun"`` -- as ``"true_sun"`` with the Sun's declination ignored: +Z
      along the Sun's projection on the equatorial plane, +X the north pole.
    """

    orientation: Literal["planet", "true_sun", "sun"] = "planet"
    euler: Euler | None = None

    def __post_init__(self) -> None:
        if self.orientation not in ("planet", "true_sun", "sun"):
            msg = (
                "local frame orientation is 'planet', 'true_sun' or 'sun', "
                f"got {self.orientation!r}"
            )
            raise ValueError(msg)

    def body_to_inertial(self, state: OrbitState) -> NDArray[np.float64]:
        """``(n, 3, 3)`` body-to-inertial rotations at the states' positions."""
        north = np.array([0.0, 0.0, 1.0])
        if self.orientation == "planet":
            z = unit(state.position)
            x = unit(state.velocity - np.sum(state.velocity * z, axis=-1, keepdims=True) * z)
            y = np.cross(z, x)
        elif self.orientation == "true_sun":
            z = unit(state.sun_position)
            y = np.cross(z, north)
            if np.any(np.linalg.norm(y, axis=-1) < 1e-12):
                msg = "the 'true_sun' local frame is undefined with the Sun over a pole"
                raise ValueError(msg)
            y = unit(y)
            x = np.cross(y, z)
        else:
            s = state.sun_position.copy()
            s[:, 2] = 0.0
            if np.any(np.linalg.norm(s, axis=-1) == 0.0):
                msg = "the 'sun' local frame is undefined with the Sun over a pole"
                raise ValueError(msg)
            z = unit(s)
            x = np.broadcast_to(north, z.shape)
            y = np.cross(z, x)
        return _apply_euler(np.stack([x, y, z], axis=-1), self.euler, state)
