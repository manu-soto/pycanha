Scenarios and operating modes
=============================

A :class:`~pycanha.scenario.Scenario` keeps together what a thermal case adds
to a model: the mission, the operating modes of the spacecraft and when each
one is on. It writes the dissipations into a thermal model and is saved in one
file.

Modes and their changes
-----------------------

.. code-block:: python

   from pycanha import orbit as orb
   from pycanha import scenario as sc

   hot = sc.Scenario(
       name="hot",
       mission=mission,                          # an orb.Mission, see "Orbits"
       anomalies=orb.grid(0.0, 360.0, step=5.0),
       modes=[
           sc.OperatingMode("science", {12: 30.0, "panel:5": "p_radio / 2"}),
           sc.OperatingMode("safe", {12: 4.0}),
       ],
       start="science",
       changes=[
           sc.ModeChange("safe", event="umbra_entry"),
           sc.ModeChange("science", event="umbra_exit", delay=600.0),
       ],
   )
   hot.schedule()       # in seconds: (0, 'safe'), (1353, 'science'), (4474, 'safe')

An :class:`~pycanha.scenario.OperatingMode` gives the power of each node, in
watts or as a formula of the model's parameters. A node it leaves out
dissipates nothing in that mode. A :class:`~pycanha.scenario.ModeChange`
happens at every eclipse of a kind, with a delay if it has one, or at a
``time`` of the mission clock.

A scenario is periodic unless ``periodic=False``: it repeats after the time
line, which has to be of whole orbits, or after ``period``. What an eclipse
changed is still so when the next orbit starts, so the orbit above, which starts
in the shadow, starts in ``safe``. ``start`` is the mode where no change says
it: an orbit without eclipses, or the beginning of a sequence. A periodic
scenario with changes at times needs one back to its first mode, and a warning
says when that mode is never on. A model without an orbit needs no mission, only
changes with times.

In the model
------------

.. code-block:: python

   tl = hot.timeline()
   orb.orbital_loads(tl, maps, sunlight=sunlight).write(model)
   written = hot.write(model)
   written.replaced      # loads the nodes held, which the modes now give

:meth:`~pycanha.scenario.Scenario.write` adds one table of time per mode,
``mode_science``, that is 1 while the mode is on and 0 otherwise, and a formula
for the ``QI`` of each node with a power:

.. code-block:: text

   QI12 = modes_power_factor * (mode_science(time) * (30) + mode_safe(time) * (4))

* Another formula may call the tables: ``GL(12,20) = 0.1 + 2 * mode_safe(time)``
  is a heat switch that closes in ``safe``. A thermostat heater whose
  ``power_table`` is ``"mode_safe"``, with ``PowerDependence.TIME`` and its power
  as the ``multiplier``, works only in ``safe``. A node cannot have both a power
  in a mode and a heater on its ``QI``: give the heater ``HeaterLoad.QR``.
* ``modes_power_factor`` is a parameter that scales every dissipation, 1 unless
  you change it: a margin, or an uncertainty to sample
  (:doc:`uncertainty`).
* Writing again, this scenario or another, replaces the modes and keeps the
  factor. :func:`~pycanha.scenario.remove_modes` takes all of it out. The names
  of the tables are in the parameter ``modes_written``.
* A node whose ``QI`` already has a formula of yours is refused, and the model
  stays as it was. A formula on a ``QI`` that reads both the factor and the
  table of a mode counts as one of the scenario.

A steady state takes the mode that is on at ``model.tmm.time``. A transient
spreads a change over the time step it falls in, so a fixed step has to be short
beside the modes.

The file
--------

.. code-block:: python

   hot.save("hot.json")
   hot = sc.Scenario.load("hot.json")

The file is JSON text with every setting of the mission, the positions, the
modes and the changes, so it can be compared, reviewed and edited by hand. The
numbers are read back exactly. An attitude given as a Python function, or as a
class of your own, cannot be saved.

The thermal model and the geometry are not in it, nor the results, which have
their own file (:doc:`/import_export/results_hdf5`).
