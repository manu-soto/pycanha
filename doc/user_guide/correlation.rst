Correlation with a test
=======================

:mod:`pycanha.correlation` adjusts parameters of a model until it agrees with
what a thermal test measured, and says which of them the test really
determines. It takes the sensors with their uncertainty, the cases of the test
and the parameters with their bounds, and fits all the cases at once.

The test
--------

A :class:`~pycanha.correlation.Sensor` is compared with a node, or with the
weighted mean of several when it sits between them:

.. code-block:: python

   from pycanha import correlation

   sensors = [
       correlation.Sensor("TC01", 101, sigma=0.2, bias=0.5),
       correlation.Sensor("TC02", {102: 0.7, 103: 0.3}, sigma=0.2, bias=0.5),
       correlation.Sensor("TC03", "panel:12", sigma=0.2, bias=0.5),
   ]

``sigma`` is the error each reading has on its own and ``bias`` the one all the
readings of a sensor share, such as its calibration or its position, both as one
standard deviation in kelvin. They weigh the readings in the fit. A transient
with thousands of readings averages the first out, and not the second: without
a bias it would outweigh every steady case, and the parameters would seem known
far better than the sensors allow.

A case holds the readings and what makes it differ from the model as it is:
values of parameters, temperatures of boundary nodes and heat dissipated in
nodes. Temperatures are in kelvin.

.. code-block:: python

   hot = correlation.SteadyCase(
       "hot", {"TC01": 312.4, "TC02": 305.1, "TC03": 301.0},
       temperatures={900: 293.15}, heat={101: 30.0},
   )
   cooldown = correlation.TransientCase(
       "cool-down", times, {"TC01": tc01, "TC02": tc02}, time_step=10.0,
       temperatures={900: 253.15, 101: 312.4}, heat={101: 0.0},
   )

A sensor left out of a case, or NaN at some of the times, was not read. A
transient starts from the temperatures the model holds, or from those given in
``temperatures``, there of any node. ``heat`` takes the place of the internal
heat (QI) of the node. A value that a formula of the model writes is given
through a parameter of the formula, and the heat that a heater writes cannot be
given: turn the heaters off (``tmm.heaters.active = False``) for that.

The parameters and the fit
--------------------------

A :class:`~pycanha.correlation.FitParameter` is a parameter of
``ThermalModel.parameters`` that formulas carry into the network (see
:doc:`parameters_formulas`), with its bounds. The fit starts from the value the
model holds. ``log=True`` works on the logarithm, for a conductance known only
to a factor:

.. code-block:: python

   parameters = [
       correlation.FitParameter("g_strap", 0.1, 5.0, log=True),
       correlation.FitParameter("eps_radiator", 0.75, 0.90),
   ]
   test = correlation.Correlation(model, parameters, sensors, [hot, cooldown])
   result = test.fit()
   print(result)
   result.apply(model)

:meth:`~pycanha.correlation.Correlation.fit` minimises the sum of the squares of
the error of every reading over its uncertainty, within the bounds
(``scipy.optimize.least_squares``). It leaves the model as it was;
``result.apply(model)`` writes the fitted values in it.

The report gives the error of the model before and after, per sensor, per case
and overall, and each parameter with what is known of it:

.. code-block:: text

   3 parameters fitted to 4 readings of 2 sensors in 2 cases: converged after 7 evaluations

   Error, model minus test [K]
                                      before                            after
   Case  Sensor readings     mean     std     rms   worst     mean     std     rms   worst
   hot   A             1    +4.81    0.00    4.81   +4.81    +0.00    0.00    0.00   +0.00
   ...
   (all) (all)         4    +3.66    0.71    3.73   +4.81    +0.00    0.00    0.00   +0.00

   Parameter       start      fitted   1 sigma       lower       upper range left
   g12                 2         2.7      0.29         0.5          10      12.6%
   g2b                 1         1.4     0.081         0.2           5       5.8%
   gr19             0.02        0.03         -           0         0.1      56.8%  not told apart from g2b

   The sensors do not notice this change, made at once: g12 -0.272, g2b -0.0797, gr19 +0.0164.

The same numbers are in the result: ``result.after.errors("hot")``,
``result.after.beyond(5.0)`` for the sensors off by more than 5 K,
``result.values``. Two more signs to look at:

* a parameter **at a bound**: the readings ask for a value beyond it, so the
  bound is wrong or the parameter makes up for something else;
* a ``misfit`` well above 1: what is left of the error is that many times what
  the sensors' uncertainty explains. The model or the test has something that
  no parameter of the fit covers.

What the test determines
------------------------

A fit always gives numbers; whether the test supports them is another question.
Two contacts in series with no sensor in between are only felt together: many
pairs of values agree equally well with the test, and the fit gives one of them.
A capacity cannot be felt at all in a steady state.

:meth:`~pycanha.correlation.Correlation.identifiability`, also in every result,
answers it from the derivatives of the readings. ``range_left`` compares what is
known of each parameter after the test with what its bounds alone said: near 0
for one the test determines, 100 % for one it says nothing of. A parameter
counts as determined up to a quarter (``threshold``). For the others it says why:

* **not seen by the sensors**: they would leave it open even if every other
  parameter were known;
* **not told apart** from others: what one does another undoes. The report ends
  with an example, a change that the sensors do not notice; other parameters may
  have to follow it, as ``g12`` does above. Fix one, narrow its bounds or add a
  sensor between them.

The bounds are part of the answer, so give a range you would defend. It is a
first-order answer, around the values of the fit.

It needs no fit and does not look at the readings, only at which sensors were
read and when. With made-up readings it tells, before the test, whether the
sensors planned are enough.

Derivatives
-----------

The derivatives come from pycanha-core (``SteadyState.jacobian()`` and the
``JacobianPropagation`` transient), so an iteration costs one solve of each case
with any number of parameters. A parameter the core gives no derivative for, and
every parameter in a model with a formula or a callback written in Python, goes
by central differences of the solved model instead, two more solves each; the
report names them. So does a parameter that a table is looked up at when the
value of the table is itself a parameter, which the core takes as a constant.

A formula of the temperatures with ``abs()``, ``min()`` or ``max()`` has no
derivative either. The core says in its log that it leaves that term out: the
fit still ends in the right place, but ``1 sigma`` and ``range left`` are only
close. ``derivatives="finite-difference"`` gives them whole.

A transient runs with steps of a fixed length, the ``time_step`` of its case,
and is compared at the time of each reading. The derivatives take the steps
where an on/off thermostat switches as fixed.

Not covered
-----------

* The start temperatures of a transient are data: a case that starts from a
  steady state of the same model does not follow how that state changes with the
  parameters.
* The readings are temperatures. The power of a heater is not one yet.
* The fit goes downhill from its start. From another start it may find another
  answer, where the model is far from linear or the test does not tell
  parameters apart.
* The model is left as it was, but for one mark: the heat of a node that nobody
  had given, zero, counts as given by the user once a case has given it.
