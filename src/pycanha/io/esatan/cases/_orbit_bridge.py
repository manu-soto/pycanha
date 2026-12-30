"""Build the orbit module's mission from a :class:`~.mission.MissionSpec`.

Kept apart so that reading a case file does not import :mod:`pycanha.orbit`;
only building its mission does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from pycanha import orbit as orb

from ..lang.signatures import Matrix, Reference
from .mission import PARITY_LIGHT_DISTANCE, PARITY_STEFAN_BOLTZMANN, PositionSpec, euler_table

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from ..lang.signatures import Bound
    from .mission import MissionSpec

__all__ = ["build"]

#: The pointing directions, as the orbit module names them.
_DIRECTIONS = {
    "NADIR": "nadir",
    "ZENITH": "zenith",
    "TRUE_SUN": "true_sun",
    "ANTI_TRUE_SUN": "anti_true_sun",
    "VELOCITY": "velocity",
    "ANTI_VELOCITY": "anti_velocity",
    "NORMAL_TO_ORBIT": "normal_to_orbit",
    "ANTI_NORMAL_TO_ORBIT": "anti_normal_to_orbit",
}

#: The local orbital frames, as the orbit module names them.
_FRAMES: dict[str, Literal["planet", "sun", "true_sun"]] = {
    "PLANET_ORIENTED": "planet",
    "SUN_ORIENTED": "sun",
    "TRUE_SUN_ORIENTED": "true_sun",
}

#: Between two anomalies [deg] counted as one position.
_SAME_ANOMALY = 1e-9


def build(
    spec: MissionSpec, parity: Literal["esatan", "physical"]
) -> tuple[orb.Mission, PositionSpec]:
    """The mission and positions of *spec* under the *parity* profile."""
    esatan = parity == "esatan"
    start = spec.init_time()
    radius = _real(spec, "planet_radius")
    planet = orb.Planet(
        radius=radius,
        mu=_real(spec, "gc") * radius * radius,
        albedo=_surface(spec, "albedo", "planet_albedo"),
        ir_temperature=_surface(spec, "temperature", "planet_temperature"),
        ir_emissivity=_real(spec, "planet_infra_red_emissivity"),
    )
    override = _real(spec, "solar_const_override")
    # The source tool ignores the distance the rays come from for a Sun with a size.
    finite = spec.value("sun_size_finite") is True
    rays_from = 0.0 if finite else _real(spec, "sun_distance_override")
    light_distance = rays_from if rays_from > 0.0 else (PARITY_LIGHT_DISTANCE if esatan else None)
    sun = orb.Sun(
        right_ascension=_real(spec, "sun_alpha"),
        declination=_real(spec, "solar_decln"),
        distance=_real(spec, "sun_distance"),
        precession_rate=_real(spec, "orbital_precession"),
        reference_time=start,
        radius=_real(spec, "sun_radius"),
        temperature=_real(spec, "sun_temperature"),
        constant=override if override > 0.0 else None,
        light_distance=light_distance,
    )
    method = str(spec.value("position_method"))
    positions, first = _positions(spec, method, planet, start)
    if method == "POSITION_VELOCITY":
        table = spec.value("ephemeris_data")
        if not isinstance(table, Matrix):
            msg = "position_method POSITION_VELOCITY needs ephemeris_data"
            raise ValueError(msg)
        rows = np.asarray(table.rows(), dtype=np.float64)
        orbit: orb.Keplerian | orb.Ephemeris = orb.Ephemeris(
            time=rows[:, 0] - rows[0, 0] + start, position=rows[:, 1:4], velocity=rows[:, 4:7]
        )
    else:
        orbit = _keplerian(spec, first, start)
    mission = orb.Mission(
        planet=planet,
        sun=sun,
        orbit=orbit,
        attitude=_attitude(spec, start),
        eclipse=orb.EclipseModel.SUN_CENTRE if esatan else orb.EclipseModel.PENUMBRA,
        stefan_boltzmann=PARITY_STEFAN_BOLTZMANN if esatan else orb.STEFAN_BOLTZMANN,
    )
    return mission, positions


#: The arguments of a planet matrix, by quantity: method, matrix, interpolation, offsets.
_MAP_ARGUMENTS = {
    "temperature": (
        "planet_temperature_method",
        "planet_temperature_distribution",
        "planet_temperature_interpolate",
        "planet_temp_offset_lat",
        "planet_temp_offset_long",
    ),
    "albedo": (
        "planet_albedo_method",
        "planet_albedo_distribution",
        "planet_albedo_interpolate",
        "planet_albedo_offset_lat",
        "planet_albedo_offset_long",
    ),
}


def _surface(spec: MissionSpec, quantity: str, uniform: str) -> float | orb.SurfaceMap:
    """The planet's temperature or albedo: a uniform value, or a latitude x longitude matrix.

    The file's rows are latitudes from +90 down to -90 degrees and its columns longitudes in
    equal steps ending at +180, on a frame tied to the Sun: the order of
    :class:`pycanha.orbit.SurfaceMap`, so the matrix is taken as written.
    """
    method, matrix, interpolate, offset_lat, offset_long = _MAP_ARGUMENTS[quantity]
    if str(spec.value(method)) != "MATRIX":
        return _real(spec, uniform)
    table = spec.value(matrix)
    if table is None:
        msg = f"{method} is MATRIX and {matrix} is not given"
        raise ValueError(msg)
    if not isinstance(table, Matrix):
        msg = f"{matrix} is not a REAL matrix"
        raise TypeError(msg)
    return orb.SurfaceMap(
        values=np.asarray(table.rows(), dtype=np.float64),
        latitude_offset=_real(spec, offset_lat),
        longitude_offset=_real(spec, offset_long),
        interpolate=spec.value(interpolate) is True,
    )


def _keplerian(spec: MissionSpec, first: float, start: float) -> orb.Keplerian:
    return orb.Keplerian(
        perigee_altitude=_real(spec, "alt_p"),
        apogee_altitude=_real(spec, "alt_a"),
        inclination=_real(spec, "incln"),
        raan=_real(spec, "omega"),
        argument_of_periapsis=_real(spec, "alpha"),
        anomaly_at_epoch=first,
        epoch_time=start,
    )


def _positions(
    spec: MissionSpec, method: str, planet: orb.Planet, start: float
) -> tuple[PositionSpec, float]:
    """The positions, and the anomaly of the first one (the orbit's epoch)."""
    offset = _real(spec, "eclipse_offset") if spec.value("eclipse_points") is True else None
    initial, final = _real(spec, "init_anomaly"), _real(spec, "final_anomaly")
    if method == "POSITION_VELOCITY":
        return PositionSpec(), initial
    if method == "ANOMALIES":
        anomalies = _with_ends(_reals(spec, "orbit_anomalies"), initial, final)
        return PositionSpec(anomalies=anomalies, eclipse_offset=offset), float(anomalies[0])
    if method in ("TIME_GAP", "TIMES"):
        track = _keplerian(spec, initial, 0.0)
        span = float(track.time_at(planet, final)[0] - track.time_at(planet, initial)[0])
        if method == "TIME_GAP":
            gap = _real(spec, "time_gap")
            times = np.arange(0.0, span, gap)
            if span - times[-1] > _SAME_ANOMALY:
                times = np.append(times, span)
        else:
            times = _with_ends(_reals(spec, "times"), 0.0, span)
        return PositionSpec(times=times + start, eclipse_offset=offset), initial
    anomalies = orb.grid(initial, final, step=_real(spec, "angle_gap"))
    return PositionSpec(anomalies=anomalies, eclipse_offset=offset), initial


def _with_ends(values: NDArray[np.float64], first: float, last: float) -> NDArray[np.float64]:
    """*values* with *first* and *last* added where they fall outside them."""
    out = values
    if first < out[0] - _SAME_ANOMALY:
        out = np.concatenate([[first], out])
    if last > out[-1] + _SAME_ANOMALY:
        out = np.concatenate([out, [last]])
    return out


def _attitude(spec: MissionSpec, start: float) -> orb.Pointing | orb.LocalFrame:
    euler = _euler(spec, start)
    orientation = str(spec.value("orientation"))
    if orientation in _FRAMES:
        return orb.LocalFrame(orientation=_FRAMES[orientation], euler=euler)
    return orb.Pointing(
        primary=(_vector(spec, "primary_vector"), _direction(spec, "primary")),
        secondary=(_vector(spec, "second_vector"), _direction(spec, "second")),
        euler=euler,
    )


def _direction(spec: MissionSpec, which: str) -> str | tuple[float, float, float]:
    name = str(spec.value(f"{which}_direction"))
    if name == "GENERAL":
        return _vector(spec, f"{which}_gen_vector")
    return _DIRECTIONS[name]


def _euler(spec: MissionSpec, start: float) -> orb.Euler | None:
    angles = {name: _angle(spec, f"init_{name}") for name in ("phi", "psi", "omega")}
    rates = {name: _real(spec, f"{name}_rot_rate") for name in ("phi", "psi", "omega")}
    if all(isinstance(a, float) and a == 0.0 for a in angles.values()) and not any(rates.values()):
        return None
    order = tuple(part.strip().lower() for part in str(spec.value("euler_order")).split(","))
    if len(order) != 3:
        msg = f"euler_order names three angles, got {spec.value('euler_order')!r}"
        raise ValueError(msg)
    return orb.Euler(
        phi=angles["phi"],
        psi=angles["psi"],
        omega=angles["omega"],
        phi_rate=rates["phi"],
        psi_rate=rates["psi"],
        omega_rate=rates["omega"],
        order=(order[0], order[1], order[2]),
        start_time=start,
    )


def _angle(
    spec: MissionSpec, name: str
) -> float | NDArray[np.float64] | Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    value = spec.value(name)
    if isinstance(value, Reference):
        return euler_table(spec.tables[value.name])
    return _number(value, name)


def _vector(spec: MissionSpec, name: str) -> tuple[float, float, float]:
    value = spec.value(name)
    if not (isinstance(value, tuple) and len(value) == 3):
        msg = f"{name} is not a vector: {value!r}"
        raise ValueError(msg)
    x, y, z = (_number(item, name) for item in value)
    return (x, y, z)


def _reals(spec: MissionSpec, name: str) -> NDArray[np.float64]:
    value = spec.value(name)
    if not isinstance(value, tuple) or not value:
        msg = f"{name} is needed by the position method and is not given"
        raise ValueError(msg)
    return np.asarray([_number(item, name) for item in value], dtype=np.float64)


def _real(spec: MissionSpec, name: str) -> float:
    return _number(spec.value(name), name)


def _number(value: Bound | None | object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"{name} is not a number: {value!r}"
        raise TypeError(msg)
    return float(value)
