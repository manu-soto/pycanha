:mod:`pycanha.orbit` — Orbits
=============================

.. currentmodule:: pycanha.orbit

Orbit, Sun, attitude, shadow and orbital loads over a time line, in plain
Python. See :doc:`/user_guide/orbits`.

Planet and Sun
--------------

.. autoclass:: Planet
   :members:

.. autoclass:: Sun
   :members:

.. autoclass:: SurfaceMap
   :members:

.. autodata:: STEFAN_BOLTZMANN
.. autodata:: ASTRONOMICAL_UNIT
.. autodata:: SUN_RADIUS
.. autodata:: SUN_TEMPERATURE

Orbits
------

.. autoclass:: Keplerian
   :members:

.. autoclass:: Ephemeris
   :members:

.. autofunction:: read_oem
.. autofunction:: read_tle

.. autoclass:: TwoLineElements
   :members:

.. autofunction:: sun_synchronous_inclination
.. autofunction:: grid

Attitude
--------

.. autoclass:: Pointing
   :members:

.. autoclass:: LocalFrame
   :members:

.. autoclass:: Euler
   :members:

.. autoclass:: OrbitState
   :members:

.. autoclass:: AttitudeLaw
   :members:

.. autodata:: DIRECTIONS

Missions and time lines
-----------------------

.. autoclass:: Mission
   :members:

.. autoclass:: Timeline
   :members:

.. autoclass:: Event

.. autoclass:: EclipseModel
   :members: CYLINDRICAL, SUN_CENTRE, PENUMBRA

Planet infrared and albedo
--------------------------

.. autofunction:: planet_loads

.. autoclass:: PlanetLoads

.. autoclass:: NodeLoads
   :members:

.. autoclass:: TabledColumns

.. autoclass:: TabledShares

.. autoclass:: RescaledLoads

.. autoclass:: TabledMap

.. autoclass:: DirectionGrid
   :members:

.. autoclass:: DirectionMaps
   :members:

.. autoclass:: MapProvider
   :members:

.. autoclass:: AnalyticMapProvider
   :members:

.. autoclass:: SceneMapProvider
   :members:

.. autoclass:: Plate
   :members:

.. autoclass:: Sphere
   :members:

Sunlight
--------

.. autoclass:: Sunlight
   :members:

.. autoclass:: SunSchedule

.. autoclass:: SunlightTracer
   :members:

.. autoclass:: SceneTracer
   :members:

Loads in a thermal model
------------------------

.. autofunction:: orbital_loads

.. autoclass:: OrbitalLoads
   :members:

.. autoclass:: LoadTables

.. autofunction:: remove_orbital_loads
.. autofunction:: table_name
