Orbits
======

:mod:`pycanha.orbit` computes where a spacecraft is, how it is turned and how
much sunlight reaches it, at every position of an orbit. It is plain Python
over numpy arrays: no GPU and no thermal model are involved, and a whole orbit
is evaluated in one call.

Frames and units
----------------

Angles are in degrees and angular rates in degrees per second; lengths are in
metres and times in seconds. A name ending in ``_rad`` is in radians. The
inertial frame is centred on the planet: Z along its rotation axis, X and Y in
its equatorial plane, X towards a fixed reference direction (for the Earth,
the vernal equinox). The Sun's direction is given by its right ascension,
measured in the equatorial plane from X, and its declination, measured from
that plane.

Planet and Sun
--------------

.. code-block:: python

   from pycanha import orbit as orb

   earth = orb.Planet.earth()                        # radius, mu, J2
   planet = orb.Planet(radius=6.371e6, mu=3.986e14, albedo=0.3, ir_temperature=255.0)
   sun = orb.Sun(right_ascension=90.0, declination=23.44)

A :class:`~pycanha.orbit.Planet` also carries what it radiates: an albedo and
an infrared temperature (with an emissivity), each a constant or a
:class:`~pycanha.orbit.SurfaceMap`, a latitude-longitude matrix tied to the
Sun. Both default to zero.

The :class:`~pycanha.orbit.Sun` gives the irradiance ``sigma T^4 (R / d)^2``
from its temperature, radius and distance, or a fixed ``constant``. Its right
ascension is the one at ``reference_time`` on the mission clock and may turn
from there at ``precession_rate``. ``pointing_line`` chooses the line a body
axis pointed at the Sun follows -- the planet-to-Sun line (default) or the
spacecraft-to-Sun line -- and ``light_distance`` moves only the source of the
rays to another distance along the planet-to-Sun line; the shadow is always
cast by the Sun at its own distance.

Orbits and the clock
--------------------

A :class:`~pycanha.orbit.Keplerian` orbit is stated by its perigee and apogee
altitudes, inclination, right ascension of the ascending node (``raan``) and
argument of periapsis (:meth:`~pycanha.orbit.Keplerian.from_elements` takes
the semi-major axis and eccentricity instead). Its clock is fixed by an epoch:
at ``epoch_time`` the spacecraft is at true anomaly ``anomaly_at_epoch``.

.. code-block:: python

   orbit = orb.Keplerian(perigee_altitude=6.0e5, inclination=97.8)
   orbit.period(earth)
   orbit.time_at(earth, [0.0, 90.0, 400.0])      # anomalies may run past 360
   orbit.anomaly_at(earth, [0.0, 1000.0])

With ``secular_j2=True`` the node and the periapsis drift at their mean J2
rates from the epoch; :func:`~pycanha.orbit.sun_synchronous_inclination`
gives the inclination that turns the node once a year. An
:class:`~pycanha.orbit.Ephemeris` gives times, positions and velocities
directly; between rows it is interpolated with cubic Hermite polynomials.
:func:`~pycanha.orbit.grid` builds values a step apart, or a number of them,
from a start to a stop, both always included.

Attitude
--------

An attitude law gives, at each position, the rotation that takes a body
vector to the inertial frame: its columns are the body axes in inertial
coordinates.

:class:`~pycanha.orbit.Pointing` puts a primary body vector exactly on a
primary direction, then turns the body about it until a secondary body vector
comes as close as it can to a secondary direction. Body vectors are ``"+X"``
to ``"-Z"`` or three components; directions are ``nadir``, ``zenith``,
``sun``, ``anti_sun``, ``velocity``, ``anti_velocity``, ``orbit_normal``
(along position x velocity), ``anti_orbit_normal`` -- also spelled
``true_sun``, ``anti_true_sun``, ``normal_to_orbit``, ``anti_normal_to_orbit``
-- or three components in the inertial frame.

:class:`~pycanha.orbit.LocalFrame` uses a local orbital frame: ``"planet"``
(Z to the zenith, X along the velocity in the orbital plane), ``"true_sun"``
(Z to the Sun, Y in the equatorial plane, X on the north side) or ``"sun"``
(the same with the Sun's declination ignored).

:class:`~pycanha.orbit.Euler` then turns the body about its own axes: ``phi``
turns Y towards X about Z, ``psi`` turns X towards Z about Y, ``omega`` turns Y
towards Z about X, each about the axes left by the previous ones, in a
configurable order. Each angle is a constant, an ``(m, 2)`` table of (clock
time, angle) read as written, or a function of the clock time, plus a rate
that counts from ``start_time``.

Out of scope
------------

Not covered yet: oblate planets and atmospheric refraction, a finite-size Sun
as a light source (only its effect on the shadow is), planet-surface and
position-and-orientation ephemerides, Sun-centred missions, planet maps that
rotate with the planet, a planet temperature computed from a heat balance,
spinning bodies averaged over a spin, and articulated parts.
