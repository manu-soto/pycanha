Transient solving
=================

:class:`~pycanha.solvers.transient.CrankNicolson` integrates the model in time
with a Crank-Nicolson scheme, linearising radiation at every step.

Setting up the integration
--------------------------

.. code-block:: python

   solver = tm.solvers.transient.crank_nicolson
   solver.set_simulation_time(
       0.0,         # start [s]
       100_000.0,   # end [s]
       100.0,       # time step [s]
       1000.0,      # store a result every 1000 s
   )
   solver.initialize()
   solver.solve()
   solver.deinitialize()

The four values are also settings of their own: ``start_time``, ``end_time``,
``time_step`` (required) and ``output_interval``. An output interval of 0 stores
only the start and the end; a large one keeps the output small when the time
step is short. ``output_attributes`` chooses the node attributes stored at each
output (the temperatures by default), and ``capacity_delta`` adds a capacity
[J/K] to every node so that nodes without one can be integrated.

``tolerance`` and ``max_iterations`` bound the iterations of each time step.

A :class:`~pycanha.scenario.Scenario` keeps these settings in a file with the
rest of the case (:doc:`scenarios`).

Factorisation
-------------

The transient solver takes the same ``storage``, ``backend``,
``factorization`` and backend options as the steady state (see
:doc:`steady_state`). The default factorises every changed matrix completely,
so every step is exact.

The matrix changes little from one step to the next, so iterating on the
factors of an earlier step saves most of the work per step:

.. code-block:: python

   solver = tm.solvers.transient.crank_nicolson
   solver.reuse_factors = True
   solver.initialize()

With PARDISO this uses the one-level factorisation, which ``initialize()``
selects. ``reuse_tolerance`` (default ``1e-2``) is the relative residual at
which the iteration stops.

Initial conditions
------------------

The solver starts from the current node temperatures. Set them before
``initialize()``:

.. code-block:: python

   for node_num in range(1, 11):
       tmm.nodes.set_T(node_num, 273.15)   # start at 0 degC

Reading the results
-------------------

The results are stored in the model's thermal data, in the output model of the
solver:

.. code-block:: python

   output_model = solver.output_model

   times = output_model.T.times      # time samples [s]
   values = output_model.T.values    # (n_steps, n_nodes) [K]

Results you keep do not change. The next ``solve()`` writes to a new output
model, so read ``solver.output_model`` again after it:

.. code-block:: python

   before = solver.output_model.T.values
   tmm.nodes.set_T(1, 300.0)
   solver.solve()
   after = solver.output_model.T.values    # `before` is still the first run

Its name is ``output_name`` (the solver type in lower case by default). Two
solvers with the same name each keep their own ``output_model``; the thermal
data hold the one that solved last under that name.
Temperature columns are ordered by node index, not by node number. Map a node
number to its column with
:meth:`~pycanha_core.tmm.Nodes.get_idx_from_node_num`:

.. code-block:: python

   import matplotlib.pyplot as plt

   idx1 = tmm.nodes.get_idx_from_node_num(1)

   times = output_model.T.times
   T1 = output_model.T.values[:, idx1]

   plt.plot(times / 3600.0, T1)
   plt.xlabel("Time [h]")
   plt.ylabel("Temperature [K]")
   plt.show()

Sensitivities
-------------

:class:`~pycanha.solvers.sensitivity.JacobianPropagation`
(``tm.solvers.sensitivity.jacobian_propagation``) integrates the model like
the transient solver and, at the same time, the derivative of every
temperature with respect to the parameters the formulas depend on. It takes the
same settings except ``reuse_factors``. ``parameter_names`` lists the
parameters the formulas use, and ``derivative_parameter_names`` the ones whose
derivatives are propagated (the columns of the ``JAC`` output). The
:doc:`/auto_examples/plot_correlation_4node` example uses it to correlate a
model against measurements.
