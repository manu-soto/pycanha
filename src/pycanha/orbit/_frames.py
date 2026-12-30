"""Earth frames of a date, turned to the mean equator and equinox of J2000, and the Sun there.

Precession is IAU 1976 and nutation the four largest terms of IAU 1980, which
leave out less than 0.4 arcseconds from 1975 to 2050 (13 m in a low orbit,
80 m in a geostationary one). The frames of a date turn by less than
2e-11 rad/s, so velocities are turned as positions are, within 0.2 mm/s in a
low orbit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._geometry import rotation_x, rotation_y, rotation_z

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["FRAMES_OF_DATE", "sun_in_j2000", "to_j2000"]

#: Mean equator and equinox, true equator and equinox, true equator and mean equinox.
FRAMES_OF_DATE = ("MOD", "TOD", "TEME")

_ARCSECOND = np.pi / 648000.0


def to_j2000(frame: str, centuries: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotations ``(n, 3, 3)`` from a frame of :data:`FRAMES_OF_DATE` to J2000 axes.

    ``centuries`` ``(n,)`` are Julian centuries of TT since J2000.
    """
    t = centuries
    zeta = (2306.2181 + (0.30188 + 0.017998 * t) * t) * t * _ARCSECOND
    z = (2306.2181 + (1.09468 + 0.018203 * t) * t) * t * _ARCSECOND
    theta = (2004.3109 - (0.42665 + 0.041833 * t) * t) * t * _ARCSECOND
    precession = rotation_z(-zeta) @ rotation_y(theta) @ rotation_z(-z)
    if frame == "MOD":
        return np.asarray(precession, dtype=np.float64)
    # Mean longitudes of the Moon's node, the Sun and the Moon.
    node = np.radians(125.04452 - 1934.136261 * t)
    sun = np.radians(280.4665 + 36000.7698 * t)
    moon = np.radians(218.3165 + 481267.8813 * t)
    longitude = _ARCSECOND * (
        -17.20 * np.sin(node)
        - 1.32 * np.sin(2 * sun)
        - 0.23 * np.sin(2 * moon)
        + 0.21 * np.sin(2 * node)
    )
    tilt = _ARCSECOND * (
        9.20 * np.cos(node)
        + 0.57 * np.cos(2 * sun)
        + 0.10 * np.cos(2 * moon)
        - 0.09 * np.cos(2 * node)
    )
    obliquity = np.radians(23.439291 - 0.0130042 * t)
    nutation = rotation_x(obliquity) @ rotation_z(-longitude) @ rotation_x(-obliquity - tilt)
    if frame == "TOD":
        return np.asarray(precession @ nutation, dtype=np.float64)
    # The mean equinox is off the true one by the equation of the equinoxes.
    equinoxes = rotation_z(longitude * np.cos(obliquity))
    return np.asarray(precession @ nutation @ equinoxes, dtype=np.float64)


def sun_in_j2000(centuries: NDArray[np.float64]) -> NDArray[np.float64]:
    """The Sun from the Earth's centre in J2000 axes [astronomical units], ``(n, 3)``.

    The low-precision formula of the Astronomical Almanac, within 0.015 degrees
    from 1950 to 2100. ``centuries`` are those of :func:`to_j2000`.
    """
    t = centuries
    anomaly = np.radians(357.5291092 + 35999.05034 * t)
    longitude = np.radians(
        280.460 + 36000.771 * t + 1.914666471 * np.sin(anomaly) + 0.019994643 * np.sin(2 * anomaly)
    )
    distance = 1.000140612 - 0.016708617 * np.cos(anomaly) - 0.000139589 * np.cos(2 * anomaly)
    obliquity = np.radians(23.439291 - 0.0130042 * t)
    of_date = np.stack(
        [
            np.cos(longitude),
            np.cos(obliquity) * np.sin(longitude),
            np.sin(obliquity) * np.sin(longitude),
        ],
        axis=-1,
    )
    turned = np.einsum("nij,nj->ni", to_j2000("MOD", t), of_date)
    return np.asarray(distance[:, None] * turned, dtype=np.float64)
