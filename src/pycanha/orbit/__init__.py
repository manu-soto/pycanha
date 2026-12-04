"""Orbit subpackage - the central planet, the Sun and the spacecraft's orbit.

Everything here is plain Python over numpy arrays: no GPU and no thermal model
are needed to compute an orbit. A :class:`Planet` and a :class:`Sun` set the
scene; a :class:`Keplerian` orbit or an :class:`Ephemeris` gives the
spacecraft's positions on one clock::

    from pycanha import orbit as orb

    earth = orb.Planet.earth()
    orbit = orb.Keplerian(perigee_altitude=6.0e5, inclination=97.8)
    orbit.period(earth), orbit.time_at(earth, [0.0, 90.0, 400.0])

Angles are in degrees and angular rates in degrees per second, lengths in
metres, times in seconds on one mission clock; the inertial frame is
planet-centred with Z the planet's axis (:mod:`pycanha.orbit.bodies`).
"""

from __future__ import annotations

from .bodies import (
    ASTRONOMICAL_UNIT,
    STEFAN_BOLTZMANN,
    SUN_RADIUS,
    SUN_TEMPERATURE,
    Planet,
    Sun,
    SurfaceMap,
)
from .orbits import Ephemeris, Keplerian, grid, sun_synchronous_inclination

__all__ = [
    "ASTRONOMICAL_UNIT",
    "STEFAN_BOLTZMANN",
    "SUN_RADIUS",
    "SUN_TEMPERATURE",
    "Ephemeris",
    "Keplerian",
    "Planet",
    "Sun",
    "SurfaceMap",
    "grid",
    "sun_synchronous_inclination",
]
