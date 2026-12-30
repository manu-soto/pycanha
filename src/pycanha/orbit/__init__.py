"""Orbit subpackage - where the spacecraft is, how it is turned, and what light reaches it.

Everything here is plain Python over numpy arrays: no GPU and no thermal model
are needed to compute an orbit. A :class:`Mission` joins a :class:`Planet`, a
:class:`Sun`, an orbit (:class:`Keplerian` or :class:`Ephemeris`), an
attitude law (:class:`Pointing` or :class:`LocalFrame`, optionally followed by
:class:`Euler` rotations) and an :class:`EclipseModel`;
:meth:`Mission.timeline` evaluates it at every position at once::

    from pycanha import orbit as orb

    mission = orb.Mission(
        planet=orb.Planet.earth(),
        sun=orb.Sun(right_ascension=90.0, declination=23.44),
        orbit=orb.Keplerian(perigee_altitude=6.0e5, inclination=97.8),
        attitude=orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity")),
        eclipse=orb.EclipseModel.PENUMBRA,
    )
    tl = mission.timeline(anomalies=orb.grid(0.0, 360.0, step=5.0))
    tl.sun_direction_body, tl.sunlit_fraction, tl.solar_constant, tl.events

The orbit of a real mission is read from its files: :func:`read_oem` for the
ephemerides operators exchange and :func:`read_tle` for two-line elements, with
the Sun of its date (``Sun(epoch=...)``).

:func:`orbital_loads` turns a time line into the loads on the nodes, and
:meth:`OrbitalLoads.write` puts them into a thermal model as tables against
time (:mod:`pycanha.orbit.tables`).

Angles are in degrees and angular rates in degrees per second, lengths in
metres, times in seconds on one mission clock (:mod:`pycanha.orbit.timeline`);
the inertial frame is planet-centred with Z the planet's axis
(:mod:`pycanha.orbit.bodies`).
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
from .eclipse import EclipseModel
from .loads import NodeLoads, RescaledLoads, TabledColumns, TabledShares
from .oem import read_oem
from .orbits import Ephemeris, Keplerian, grid, sun_synchronous_inclination
from .planet import (
    AnalyticMapProvider,
    DirectionGrid,
    DirectionMaps,
    MapProvider,
    PlanetLoads,
    Plate,
    SceneMapProvider,
    Sphere,
    TabledMap,
    planet_loads,
)
from .sunlight import SceneTracer, Sunlight, SunlightTracer, SunSchedule
from .tables import LoadTables, OrbitalLoads, orbital_loads, remove_orbital_loads, table_name
from .timeline import Event, Mission, Timeline
from .tle import TwoLineElements, read_tle

__all__ = [
    "ASTRONOMICAL_UNIT",
    "DIRECTIONS",
    "STEFAN_BOLTZMANN",
    "SUN_RADIUS",
    "SUN_TEMPERATURE",
    "AnalyticMapProvider",
    "AttitudeLaw",
    "DirectionGrid",
    "DirectionMaps",
    "EclipseModel",
    "Ephemeris",
    "Euler",
    "Event",
    "Keplerian",
    "LoadTables",
    "LocalFrame",
    "MapProvider",
    "Mission",
    "NodeLoads",
    "OrbitState",
    "OrbitalLoads",
    "Planet",
    "PlanetLoads",
    "Plate",
    "Pointing",
    "RescaledLoads",
    "SceneMapProvider",
    "SceneTracer",
    "Sphere",
    "Sun",
    "SunSchedule",
    "Sunlight",
    "SunlightTracer",
    "SurfaceMap",
    "TabledColumns",
    "TabledMap",
    "TabledShares",
    "Timeline",
    "TwoLineElements",
    "grid",
    "orbital_loads",
    "planet_loads",
    "read_oem",
    "read_tle",
    "remove_orbital_loads",
    "sun_synchronous_inclination",
    "table_name",
]
