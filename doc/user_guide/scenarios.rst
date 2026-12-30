Scenarios and operating modes
=============================

A :class:`~pycanha.scenario.Scenario` keeps together what a thermal case adds
to a model: the mission, the operating modes of the spacecraft, the heaters,
when each mode is on, and what to calculate. It writes the dissipations and the
heaters into a thermal model, solves it and is saved in one file.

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
  is a heat switch that closes in ``safe``. A node cannot have both a power in a
  mode and a heater of yours on its ``QI``: give that heater ``HeaterLoad.QR``.
* ``modes_power_factor`` is a parameter that scales every dissipation, and no
  heater, 1 unless you change it: a margin, or an uncertainty to sample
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

Heaters
-------

A :class:`~pycanha.scenario.Heater` says which nodes its thermostat reads and
which ones it heats, and each mode gives it a
:class:`~pycanha.scenario.Thermostat`: its power and the temperatures, in
kelvin, at which it switches on and off. It is off in a mode that leaves it out.

.. code-block:: python

   battery = sc.Heater("battery", sensors=[20], loads={20: 3.0, 21: 1.0})
   science = sc.OperatingMode(
       "science", {12: 30.0}, heaters={"battery": sc.Thermostat(20.0, on=283.15, off=286.15)}
   )
   safe = sc.OperatingMode(
       "safe", {12: 4.0}, heaters={"battery": sc.Thermostat(20.0, on=268.15, off=271.15)}
   )
   cold = sc.Scenario(
       heaters=[battery],
       modes=[science, safe],
       start="science",
       changes=[sc.ModeChange("safe", time=3600.0)],
       periodic=False,
   )
   cold.write(model).thermostats
   # {'battery': ('heater_battery_science', 'heater_battery_safe')}

``loads`` shares the power in proportion to its numbers, or in equal parts when
it is a list. The nodes are not those of a submodel, which the heaters of
pycanha-core do not reach.

* The modes with the same two temperatures share one heater of the model, whose
  power changes with the mode. With other temperatures there is one for each
  pair, and only that of the mode that is on heats. If their temperatures
  overlap, a heater between those of its new mode may be on or off as that
  thermostat last was, not as the heater was in the mode before.
* ``model.tmm.heaters.status("heater_battery")`` gives the switch-ons and the
  duty cycle of the transients since the last write, or since
  ``model.tmm.heaters.reset("heater_battery", time)``. They count the switch of
  the thermostat, which goes on working while its modes are off, without power.
  With several thermostats, or a mode without the heater, take the energy from
  the ``QR`` of its nodes, stored at every step of a transient of fixed step: a
  longer ``output_interval`` misses switches, and the sum may be far off.
* The power goes into the ``QR`` of the nodes. One that already has a formula is
  refused.
* A steady state takes the part of the power that falls linearly between the two
  temperatures. When it does not converge, lower the ``steady_damping`` of the
  heater and raise the ``max_iterations`` of the solver: a heater of 20 W over
  3 K, on a node that loses 0.2 W/K, needs about 0.03. Damping makes the change
  of each iteration smaller, and the solver stops when that is below its
  ``tolerance``: lower it to a thousandth of the damping, or the heater may stop
  short of its power.

Calculations
------------

A :class:`~pycanha.scenario.Calculation` is a steady state, a transient or a
periodic state, with the settings of its solver and what it stores:

.. code-block:: python

   hot = sc.Scenario(
       ...,
       calculations=[
           sc.Calculation("start", "steady", {"tolerance": 1e-6}, time=0.0),
           sc.Calculation(
               "orbit",
               "transient",
               {
                   "time_step": 10.0,
                   "output_interval": 60.0,
                   "output_attributes": ["T", "QI", "QR"],
               },
           ),
           sc.Calculation("cycle", "periodic", {"time_step": 10.0}, periodic={"max_periods": 80}),
       ],
   )
   hot.write(model)
   solvers = hot.solve(model)

   solvers["orbit"].converged
   model.tmm.thermal_data.models.get_model("orbit").T.values
   model.save_results("hot.h5")  # start, orbit and cycle

:meth:`~pycanha.scenario.Scenario.solve` solves them in their order, each one
from the temperatures that the one before left, and gives the same as the
solver with those settings (:doc:`steady_state`, :doc:`transient`). The names of
the settings are its own: ``solver.settings().to_dict()`` has those of a solver
already set, and the options of a periodic state are apart, in
``solver.periodic``. What they leave out has the default of the solver, except:

* a transient or a periodic state starts at the first instant of the scenario
  and lasts one period, or until the last position if the scenario is not
  periodic. Give ``start_time`` and ``end_time`` for another time, such as ten
  orbits. A periodic state is of whole periods;
* a steady state is at the ``time`` of the calculation, by default the first
  instant of the scenario;
* the results have the name of the calculation in
  ``model.tmm.thermal_data.models``. Those of a steady state are a single
  instant.

A transient and a periodic state need a ``time_step``. The steps of a periodic
state are equal, so it takes the longest one, up to that given, that divides the
period: 9.985 s for 10 s in an orbit of 5801.23 s. Without an
``output_interval`` only the start and the end are stored, and without
``output_attributes`` only the temperatures.

The orbital loads and the modes have to be in the model already. After a change
to the modes or the heaters of the scenario, or to what it wrote in the model, or
with the modes of another scenario there, it is refused until
``hot.write(model)``. So it is for a scenario without modes, whose ``write``
takes out those of the model. Nothing can tell whether the orbital loads are
those of the scenario. To solve only one calculation, or
to give the solver what a scenario does not have, such as a retracer,
:meth:`~pycanha.scenario.Scenario.solver` returns it before its
``initialize()``. The result of a steady state is then only in the nodes:

.. code-block:: python

   solver = hot.solver(model, "orbit")
   solver.set_retracer(retracer)
   solver.initialize()
   solver.solve()

The file
--------

.. code-block:: python

   hot.save("hot.json")
   hot = sc.Scenario.load("hot.json")

The file is JSON text with every setting of the mission, the positions, the
heaters, the modes, the changes and the calculations, so it can be compared,
reviewed and edited by hand. The numbers are read back exactly. An attitude
given as a Python function, or as a class of your own, cannot be saved. A
setting of a solver that a calculation leaves out is not in the file either: it
has the default of the pycanha that solves it.

A whole case is the scenario and its thermal model, in the same file:

.. code-block:: python

   hot.write(model)
   left_out = hot.save("hot_case.json", model)

   hot = sc.Scenario.load("hot_case.json")
   model = sc.load_model("hot_case.json")
   hot.solve(model)

Save it before you solve it: the temperatures in the file are those of the model
at that moment, and the first calculation starts from them. After a change to
the scenario, ``hot.write(model)`` again.

The model read is a new one, with the nodes, the couplings, the submodels, the
parameters, the tables, the formulas, the heaters and the geometry as they were
when it was saved, and a solve that starts there gives the same temperatures.
Who made each value is in the file too, so the loads of an orbit or the modes of
a scenario can be written into it again, and what the user gave stays. For a
model alone, save it with an empty scenario:
``sc.Scenario().save("model.json", model)``.

The geometry is the tree of ``model.gmm``, with the shape, the place, the
thermal mesh and the materials of each item, the cuts, and what goes beside the
tree: the nodes without geometry, the edge interfaces, the lumped solids and the
tables of temperature. Its numbers are read back exactly, so its triangles and
the network built from it are the same, and items that shared a material still
share it. The triangles are not in the file, nor is what was traced on them,
such as a tracer or its view factors. In the file an item gives only the
settings of its thermal mesh that are not as in ``thermal_mesh``, beside
``children``, which has them all.

``save`` returns what the model has and the file cannot keep, with a warning
then and another one each time the model is read:

* the formulas that are Python functions, and the callbacks;
* the tables of ``model.tmm.thermal_data``;
* the one-way couplings of a model with nodes in submodels, which pycanha-core
  neither lists nor solves;
* that a thermostat was left on, or off, when a transient of the model read will
  start with the other, its ``initially_on``;
* the optical materials that single faces had before the cuts of their thermal
  mesh were changed, if those faces are no longer there;
* that an item, a group or a material is of a class of your own: it is read as
  the class of pycanha that it derives from.

The orientation of a cube is another one of those in about one of every million
that are turned any way: pycanha-core may round its last digit when it is read.

It refuses a model that could not be read back the same, and leaves a file that
was there as it was. So it is with a formula that cannot run, or that has a
parameter which was renamed later: add it again with the new name. It is so too
with an item that is in two groups, or a cutter that is no longer a closed
solid. The settings of the model's own solvers, the totals of the heaters and
the results are never in the file; the results have their own
(:doc:`/import_export/results_hdf5`).
