"""Orbit subpackage - the central planet, the Sun, the orbit and the spacecraft's attitude.

Everything here is plain Python over numpy arrays: no GPU and no thermal model
are needed to compute an orbit. A :class:`Planet` and a :class:`Sun` set the
scene; a :class:`Keplerian` orbit or an :class:`Ephemeris` gives the
spacecraft's positions on one clock; an attitude law (:class:`Pointing` or
:class:`LocalFrame`, optionally followed by :class:`Euler` rotations) turns
the body at each of them from an :class:`OrbitState`::

    from pycanha import orbit as orb

    earth = orb.Planet.earth()
    orbit = orb.Keplerian(perigee_altitude=6.0e5, inclination=97.8)
    law = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity"))

Angles are in degrees and angular rates in degrees per second, lengths in
metres, times in seconds on one mission clock; the inertial frame is
planet-centred with Z the planet's axis (:mod:`pycanha.orbit.bodies`).
"""

from __future__ import annotations

from .attitude import DIRECTIONS, AttitudeLaw, Euler, LocalFrame, OrbitState, Pointing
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
    "DIRECTIONS",
    "STEFAN_BOLTZMANN",
    "SUN_RADIUS",
    "SUN_TEMPERATURE",
    "AttitudeLaw",
    "Ephemeris",
    "Euler",
    "Keplerian",
    "LocalFrame",
    "OrbitState",
    "Planet",
    "Pointing",
    "Sun",
    "SurfaceMap",
    "grid",
    "sun_synchronous_inclination",
]
