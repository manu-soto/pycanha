Uncertainty and sensitivity
===========================

:mod:`pycanha.uq` estimates how far the predicted temperatures can be from the
nominal ones because the inputs of the model are not known exactly. It follows
section 6 of ECSS-E-HB-31-03A, *Thermal analysis handbook* (15 November 2016):
a sensitivity analysis, then either the classical combination of equation 6-1
or a stochastic (Monte Carlo) analysis.

Uncertain parameters
--------------------

An uncertain input is a parameter of ``ThermalModel.parameters`` that formulas
carry into the network (see :doc:`parameters_formulas`), with its range around
the value the model holds:

.. code-block:: python

   from pycanha import uq

   q = uq.UncertainParameter("q_unit", 0.10, relative=True)        # +/- 10 %
   g = uq.UncertainParameter("g_strap", 0.5, minus=0.25)           # +0.5 / -0.25 W/K
   eps = uq.ecss.uncertain("eps_radiator", "emissivity")           # +/- 0.03, in [0, 1]

:mod:`pycanha.uq.ecss` holds the typical inaccuracies of Tables 6-1 and 6-2 of
the handbook, which reads the second as roughly 2 sigma: a parameter is drawn
from a normal law whose ends of range are ``sigma_level=2`` standard deviations
away, unless another ``distribution`` (uniform, triangular) is given. The
handbook gives those values as a starting point to be challenged for each
project.

Two options cover what the table rows need:

* ``reciprocal=True`` applies the range to ``1 / value``. Table 6-2 gives the
  contact inaccuracy on a resistance; for a parameter that is the conductance,
  +/- 50 % on the resistance is -33 % / +100 % on the conductance.
* ``lower`` and ``upper`` bound the value (an emissivity in [0, 1]); the draws
  come from the law truncated there.

Parameters that rest on one hypothesis - the same contact conductance by
similarity on every unit, the conductivity of one composite in every panel -
share a ``group``: they are varied together, as one item, and drawn together.
``nature="systematic"`` makes an item add to the others instead of combining
in quadrature.

Studies
-------

A :class:`~pycanha.uq.SteadyStudy` or :class:`~pycanha.uq.TransientStudy`
joins the model, its uncertain parameters and the key model outputs: the
temperatures of some diffusive nodes (all of them by default). A transient's
outputs are the highest and the lowest temperature of each node over a window
of the run.

.. code-block:: python

   study = uq.SteadyStudy(model, [q, g, eps], outputs=[101, 102])

   sens = study.sensitivity()                 # each item at the ends of its range
   classical = study.classical()              # equation 6-1
   print(classical.summary())
   mc = study.monte_carlo(10_000, seed=1)     # Monte Carlo
   rise, fall = mc.uncertainty(0.95)          # P95 - nominal, nominal - P5

   hot = uq.TransientStudy(
       model, [q, g, eps], start_time=0.0, end_time=6000.0,
       time_step=10.0, output_interval=60.0, window=(3000.0, 6000.0),
   )

A node of a submodel goes by its name, ``outputs=[101, "panel:101"]``, also in
the results (``mc.index("T", "panel:101")``).

Every solve of an analysis starts from the state the model had, the switches of
its thermostats, its loads and its parameters included, and every analysis leaves the model as
it found it. Only what a callback keeps in variables of its own is carried from
one solve to the next: keep it in the model (a node load, a parameter) instead.
An analysis solves with solvers of its
own; pass ``settings=pc.solvers.Settings(...)`` to set them (one thread is the
fastest for a small model solved many times).

Derivatives and direct solves
-----------------------------

By default a sensitivity analysis is first order: one solve and the
derivatives of the outputs with respect to every parameter, which pycanha-core
computes - ``SteadyState.jacobian()`` for a steady state, the
``JacobianPropagation`` transient for a transient. A Monte Carlo analysis then
evaluates thousands of draws on that linear response at no cost. A parameter
the core gives no derivative for is derived by central differences of the
solved model, two solves for each. So are all the parameters of a model with a
formula or a solver callback written in Python, which may read any of them
without the core knowing; ``derivatives="core"`` refuses such a model.
``derivative_sources`` of a result says which route each parameter took
(``derivatives="finite-difference"`` forces it everywhere).

The derivatives of the core follow the model's native heaters: a proportional
thermostat or a controller answers a change of the temperatures as it does in
the solve. An on/off thermostat is taken to switch in the same time steps, and
a thermostat written as a callback is not followed at all.

First order is not always enough: radiation over large ranges, a thermostat
that switches, a load that saturates. Two checks measure it on the model:

* :meth:`~pycanha.uq.SteadyStudy.linearity` compares the first-order changes
  with direct solves at the ends of every range and names the items whose
  error passes a tolerance;
* ``monte_carlo(..., check=50)`` solves 50 of the draws directly and keeps the
  error of the linear response where the uncertainty is read.

``sensitivity("direct")``, ``classical("direct")`` and
``monte_carlo(..., evaluator="direct")`` solve the model for every point
instead: two solves per item, one per draw.

Equation 6-1
------------

.. math::

   \Delta\phi_i = \sqrt{\sum_{j=1}^{n_s} (\Delta\phi_{r,j})_i^2} + (\Delta\phi_s)_i

Statistical items combine in quadrature and systematic ones add.
:class:`~pycanha.uq.Classical` gives it per output as written (``symmetric``,
each item's largest change in either direction) and, since the equation squares
away the sign, also the rise (``upper``) and the fall (``lower``) with the
positive and the negative contributors grouped, as the handbook suggests.

Monte Carlo results
-------------------

:class:`~pycanha.uq.MonteCarlo` keeps every draw (``samples``, ``values``) and
gives the mean, the standard deviation, any percentile with a distribution-free
interval for it (:meth:`~pycanha.uq.MonteCarlo.percentile_interval`, to judge
whether there are draws enough), the probability of passing a limit and the
uncertainty at a probability: the rise of the percentile above the nominal
value and the fall of the opposite one below it. For a transient the rise of
``T_max`` is the hot uncertainty and the fall of ``T_min`` the cold one.

Not covered
-----------

Heater-controlled items (handbook section 6.6) are solved with the model's
heaters and callbacks; the heater power is not an output yet. Modelling
uncertainties (discretisation, geometric idealisation) are outside any
parameter range, as the handbook notes.
