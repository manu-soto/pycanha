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
Sun whose first row is the north end (+90 degrees) and last row the south.
Both default to zero.

The :class:`~pycanha.orbit.Sun` gives the irradiance ``sigma T^4 (R / d)^2``
from its temperature, radius and distance, or a fixed ``constant``. Its right
ascension is the one at ``reference_time`` on the mission clock and may turn
from there at ``precession_rate``. ``pointing_line`` chooses the line a body
axis pointed at the Sun follows -- the planet-to-Sun line (default) or the
spacecraft-to-Sun line -- and ``light_distance`` moves only the source of the
rays to another distance along the planet-to-Sun line; the shadow is always
cast by the Sun at its own distance. ``Sun(epoch="2026-12-28T12:00:00")``, with
the UTC date of time 0 of the clock, puts it instead where the Earth sees it at
each time, within 0.015 degrees, distance included.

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

Orbits of a real mission
------------------------

:func:`~pycanha.orbit.read_oem` reads the CCSDS Orbit Ephemeris Message (OEM)
that operators exchange, in its text form, and gives one
:class:`~pycanha.orbit.Ephemeris` per segment of the file. A segment ends where
the path stops being smooth, as at a manoeuvre; all of them share one clock,
which starts at the first or at the ``epoch`` given.

.. code-block:: python

   (orbit,) = orb.read_oem("iss.oem")            # a file of one segment
   orbit.epoch                                   # UTC date of time 0
   mission = orb.Mission(
       planet=earth,
       sun=orb.Sun(epoch=orbit.epoch),           # the Sun of that date
       orbit=orbit,
       attitude=orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity")),
   )
   tl = mission.timeline()                       # at the rows of the file
   tl = mission.timeline(times=orb.grid(0.0, 5570.0, step=60.0))      # or between them

:func:`~pycanha.orbit.read_tle` reads two-line element sets.
:meth:`TwoLineElements.ephemeris <pycanha.orbit.TwoLineElements.ephemeris>`
propagates one with SGP4, the theory its elements belong to, at the times given.
It needs the ``sgp4`` package: ``pip install pycanha[tle]``.

.. code-block:: python

   (elements,) = orb.read_tle("iss.tle")
   orbit = elements.ephemeris(orb.grid(0.0, elements.period, step=30.0))

These orbits do not end exactly where they started: write their loads with
``periodic=False``, or with a wider ``end_tolerance``.

**Frames.** Both come out on the mean equator and equinox of J2000 (EME2000),
where ``Sun(epoch=...)`` is too. An OEM may be in EME2000, ICRF or GCRF, whose
axes agree within 0.03 arcseconds, or on the equator and equinox of a date
(``TOD``, ``MOD``, ``TEME``), which are turned within 0.4 arcseconds: 13 m in a
low orbit. The Earth's axis has moved 0.15 degrees from that of J2000 since
2000; the planet here is a sphere, and only an attitude or a surface map tied to
its equator sees that difference. A frame that turns with the Earth (``ITRF``,
``TDR``) or centred on another body raises an error.

**Dates.** The clock counts elapsed seconds, leap seconds included. The dates of
an OEM may be in UTC, TAI, GPS, TT or TDB (taken as TT, 2 ms off at most); any
other scale raises an error. The ``epoch`` of an orbit is always in UTC.

**Accuracy.** Between rows, an orbit is interpolated with their positions and
velocities, whatever method the file recommends. The error grows as the fourth
power of the step: about 100 m with the four minutes of the ISS files of NASA.
A file whose rows do not tell the path between them within about 0.1 degrees,
because some are missing or wrong or they are over 50 degrees of orbit apart,
raises an error.
SGP4 is within about 1 km near the date of its elements; in three orbits of 29
December 2026 it stays within 1.1 km of NASA's own ephemeris of the ISS. Five
days later it is 20 to 35 km away, 0.3 degrees along the orbit.

To follow a shadow edge closely, add times on both sides of each event:

.. code-block:: python

   edges = [event.time + side for event in tl.events for side in (-5.0, 5.0)]
   edges = np.clip(edges, tl.time[0], tl.time[-1])
   tl = mission.timeline(times=np.union1d(tl.time, edges))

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

Missions and time lines
-----------------------

A :class:`~pycanha.orbit.Mission` joins the planet, the Sun, the orbit, an
attitude law and an :class:`~pycanha.orbit.EclipseModel`;
:meth:`~pycanha.orbit.Mission.timeline` evaluates it at every position:

.. code-block:: python

   mission = orb.Mission(
       planet=earth,
       sun=sun,
       orbit=orbit,
       attitude=orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity")),
       eclipse=orb.EclipseModel.PENUMBRA,
   )
   tl = mission.timeline(anomalies=orb.grid(0.0, 360.0, step=5.0))
   tl.time, tl.sun_direction_body, tl.planet_centre_body, tl.sunlit_fraction, tl.events

One clock runs through a mission. ``tl.time`` is the time given (``times=``,
or an ephemeris's own times) or, for positions given by anomaly, the orbit's
epoch clock; the Sun's precession, the Euler angles and the J2 drift all read
it, so arcs computed separately join without restarting anything. The
mission's ``stefan_boltzmann`` (CODATA by default) is used for the Sun's
irradiance and the planet's emission.

Shadow
------

``tl.solar_constant`` is the irradiance without shadow at each position, from
the spacecraft's distance to the Sun. ``tl.sunlit_fraction`` is the share of
it that reaches the spacecraft. The planet is a sphere without atmosphere and
the spacecraft a point:

* ``CYLINDRICAL`` -- a shadow cylinder of the planet's radius along the
  planet-to-Sun line; 0 or 1.
* ``SUN_CENTRE`` -- the ray from the Sun's centre to the spacecraft passes
  through the planet; 0 or 1.
* ``PENUMBRA`` -- the exact visible fraction of the solar disc, fading from 1
  to 0 through the penumbra.

``tl.events`` lists each shadow boundary crossed in the arc, located to
round-off. ``eclipse_offset`` adds two positions around each of them, half the
given angle of anomaly on either side, so that tabulated loads hold the
transition.

Planet infrared and albedo
--------------------------

Seen from the planet, a spacecraft is a point: whether a ray leaving it
reaches the planet, and where, depends on its direction only. A *direction
map* records, for each node and each bin of directions in the body frame, the
power the node absorbs per unit radiosity of a diffuse surface filling that
bin [m^2]. It depends on the geometry and the optical properties only, so one
map serves every position, attitude and orbit. At each position the planet's
radiosity per bin is computed analytically, and the loads are the map times
that vector:

.. code-block:: python

   grid = orb.DirectionGrid.lat_long(n_longitude=360, n_latitude=180)  # one-degree bins
   maps = orb.AnalyticMapProvider(
       grid=grid,
       elements=[
           orb.Plate(node=1, normal=(0.0, 0.0, 1.0), area=0.5, absorptance_solar=0.3),
           orb.Sphere(node=2, radius=0.1),
       ],
   ).direction_maps()
   planet_tl = orb.Mission(
       planet=planet, sun=sun, orbit=orbit, attitude=mission.attitude
   ).timeline(anomalies=orb.grid(0.0, 360.0, step=5.0))
   loads = orb.planet_loads(planet_tl, maps)
   loads.infrared.values, loads.albedo.mean()

The planet emits as a grey diffuse body (``sigma eps T^4``) and reflects
sunlight diffusely (``albedo * S * cos`` of the Sun's elevation at the point
seen). A temperature map is interpolated as emitted flux, ``T^4``. A band is
``None`` in the result when the maps lack it or the planet gives none.

A :class:`~pycanha.orbit.MapProvider` is anything with a
``direction_maps(bands)`` method. :class:`~pycanha.orbit.AnalyticMapProvider`
computes maps in closed form for plates and spheres that neither shade nor see
each other, which is how the method is checked without a GPU.
:class:`~pycanha.orbit.SceneMapProvider` traces them on a radiative scene that
holds the spacecraft (not the planet), in the body frame: one exchange trace
per band with the engine's escape-direction tally, which bins every path that
leaves the spacecraft by the direction it leaves in. By reciprocity that is
what a node absorbs from a distant source in that direction, so the maps
include the spacecraft's own shadows and reflections:

.. code-block:: python

   maps = orb.SceneMapProvider(
       scene=scene,                       # the spacecraft's RadiativeScene
       settings=pc.radiative.TraceSettings(rays_per_face=200_000),
       face_nodes=np.asarray(model.gmm.mesh.node_numbers),
       resolution=128,                    # 128 x 128 cells of equal solid angle
   ).direction_maps()
   loads = orb.planet_loads(planet_tl, maps)

The tally's cells are those of :meth:`~pycanha.orbit.DirectionGrid.octahedral`.
An infrared trace made for the radiative couplings with a tally serves as it
is: :meth:`~pycanha.orbit.DirectionMaps.from_tallies` reads the tallies of
exchange results. Another tracer may use any grid;
:meth:`~pycanha.orbit.DirectionGrid.from_binning` builds one for its binning.

A traced map carries the noise of its one trace to every position: an orbit
mean does not average it down. For a black face with planet view factor ``F``
the relative noise is about ``sqrt((1 - F) / (F N))`` with ``N`` rays per face,
so the rays are chosen for the faces that see least of the planet. The binning
error falls as the square of the cell size while the planet's disc spans many
cells; resolution 128 keeps it to a few parts in 10^4 in a low orbit, and a
small disc far away or a face that sees the planet only over its horizon needs
256 to 512.

Limb samples count with the share of their solid angle the planet covers, so
the remaining error comes from bins that the limb or the terminator cross,
where the map's response is not uniform, and it falls with the bin size. With
one-degree bins the infrared and the albedo of a position stay within a few
parts in 10^4 of their exact value on the plates and spheres of the test suite.
Where only a thin lit crescent is in view, near the terminator, the albedo is
small and its relative error larger: up to a few parts in 10^3 of that
position's albedo at one-degree bins (under 5e-4 of the orbit's largest
albedo), about half that at half-degree bins and under 5e-4 at quarter-degree
bins. From inside the planet's shadow only the night side is in view, so the
albedo there is zero.

For a planet of uniform albedo and temperature, only the cells near the
planet's disc are examined at a position, the cap test is made only where the
limb crosses, and positions that see the planet from the same place in the body
frame (a nadir-pointed circular orbit) share one geometric view, in which a cell
wholly lit or wholly dark costs one product per position. When that place
changes at every position (an inertial or Sun-pointed body, an eccentric orbit),
each position pays for the samples of its own view: the albedo needs the Sun's
cosine at every point seen. The cost grows with the samples per cell
(``samples`` of :meth:`~pycanha.orbit.DirectionGrid.octahedral`); one sample
per cell costs less and is less exact at the limb. Surface maps are read
position by position.

With a pycanha-core whose radiative engine has ``fold_distant_sphere``, that
fold runs in the engine, compiled and on all the cores; the loads equal those
of the numpy fold to round-off, and the numpy fold is used otherwise.

Sunlight on the spacecraft
--------------------------

On a rigid spacecraft the absorbed sunlight changes along an orbit only
through the direction the light comes from in the body frame; the solar
constant and the sunlit fraction scale it. :class:`~pycanha.orbit.Sunlight`
therefore traces once per distinct body direction and keeps the results:

.. code-block:: python

   import numpy as np
   import pycanha as pc

   model = pc.ThermalModel("craft")       # geometry added and meshed beforehand
   scene = pc.radiative.RadiativeScene(
       pc.radiative.Device.create(), model.gmm.mesh_parts(), model.gmm.material_table()
   )
   tracer = orb.SceneTracer(
       scene=scene,
       settings=pc.radiative.TraceSettings(rays_per_face=20_000),
       face_nodes=np.asarray(model.gmm.mesh.node_numbers),
   )
   sunlight = orb.Sunlight(tracer)
   qs = sunlight.loads(tl)        # Q = sunlit_fraction * solar_constant * q(direction)
   sunlight.traces

Positions in full shadow are not traced, and a second time line with the same
attitude reuses the traces already made. A direction within ``reuse_angle``
(degrees, 0.01 by default) of a traced one reuses it: the error on a lit face
is at most about that angle (in radians) times its irradiance, more where a
shadow edge moves. With the default, a body axis pointed at the Sun in a low
orbit needs one trace per orbit although the light it receives turns by the
orbit's parallax; an inertially fixed body sees the same parallax.

Any function that takes the unit vector from the spacecraft towards the Sun
in the body frame and returns the power each node absorbs at 1 W/m^2 is a
tracer (:class:`~pycanha.orbit.SunlightTracer`); pass its node numbers with
``nodes=``.

Loads in a thermal model
------------------------

:func:`~pycanha.orbit.orbital_loads` gathers the loads of a time line, and
:meth:`~pycanha.orbit.OrbitalLoads.write` stores them in a thermal model as
tables against time:

.. code-block:: python

   loads = orb.orbital_loads(tl, maps, sunlight=sunlight)
   report = loads.write(model)            # periodic over the time line
   report.tables, report.end_mismatch

Each node gets one table per load, named after it (``orbit_qs_12`` for the
sunlight absorbed by node 12, ``orbit_qa_12`` and ``orbit_qe_12`` for albedo
and planet infrared), and a formula on its ``QS``, ``QA`` or ``QE`` that calls
the table at the solver's time, ``QS12 = orbit_qs_12(time)``; between positions
the load is interpolated linearly. Tables and formulas have the origin
``orbital_loads``: writing again replaces them, removes what the new loads no
longer hold and sets to zero the entries left without a load. A user formula
on one of these entries, or a user table with one of these names, stays and is
reported.
:func:`~pycanha.orbit.remove_orbital_loads` takes the loads out.

The loads name a node of a submodel by its key, ``pycanha.tmm.keys.key(12,
panel)`` with ``panel = tm.tmm.submodel_id("panel")``; so do the ``face_nodes``
of a tracer. The key of any other node is its number, so nothing changes for
the numbers of a mesh. The table of such a node has the submodel in its name,
``orbit_qs_panel__12``.

By default the tables are periodic: a time line over one orbit, ending where it
started, repeats for as many orbits as the transient runs, and the loads at its
two ends must agree within ``end_tolerance`` times the largest load of their
kind. With ``period=`` longer than the time line, a segment back to the first
loads closes it. ``periodic=False`` writes a sequence, for an ephemeris or a
time line over several orbits: outside it the end values are held, and the
solver reports the queries out of its range after the solve. The solver's time
is the mission clock of the time line.

Absorptances that depend on temperature
---------------------------------------

A coating's solar absorptivity (sunlight, albedo) and infrared emissivity
(planet infrared) may be tables of the node's temperature
(``OpticalMaterial.absorptivity_solar_table``, ``emissivity_ir_table``;
``infrared_table`` and ``solar_table`` on :class:`~pycanha.orbit.Plate`). A
trace uses the numbers; the loads keep, per node and table, the share the
tabled faces absorbed (:class:`~pycanha.orbit.TabledShares`), and the writer
adds one table per share and a term per share to the formula:

.. code-block:: text

   QS12 = orbit_qs_12(time) + orbit_qs_12_1(time) * (alpha_paint(T12) - 0.3)

``orbit_qs_12_1`` is the light arriving at the painted faces of node 12 (their
share over the traced 0.3), so the load follows the temperature during the
solve without tracing again. This is exact for the light the faces take
straight from the Sun or the planet and through specular reflections. What it
misses is the light other faces reflect diffusely more or less; it is bounded
by :meth:`NodeLoads.rescaled <pycanha.orbit.NodeLoads.rescaled>`, which gives
the loads at given temperatures and, per position, that bound:

.. code-block:: python

   checked = loads.solar.rescaled(temperatures, model)   # (positions, nodes) [K]
   if (checked.bound / checked.values.sum(axis=1).clip(1e-300)).max() > 0.01:
       ...  # trace again at the temperatures reached

To trace again, build the scene from per-face rows
(``radiative.materials_at_temperatures``: one row per face, so a later
``update_materials`` keeps the face mapping), set it to the mean temperatures
reached, and build a new :class:`~pycanha.orbit.SceneTracer` and
:class:`~pycanha.orbit.Sunlight`: a tracer refuses to trace once its scene's
tabled absorptances have changed. The rescaling then only carries the swing
about those temperatures.

Out of scope
------------

Not covered yet: oblate planets and atmospheric refraction, a finite-size Sun
as a light source (only its effect on the shadow is), planet-surface and
position-and-orientation ephemerides, Sun-centred missions, planet maps that
rotate with the planet, a planet temperature computed from a heat balance,
spinning bodies averaged over a spin, and articulated parts.
