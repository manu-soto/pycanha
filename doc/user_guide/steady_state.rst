Steady-state solving
====================

A steady-state solver finds the equilibrium temperature of every diffusive
node. Boundary node temperatures are inputs and do not change.

Solving
-------

Every model owns one solver of each type, grouped by the question it answers:
``tm.solvers.steady``, ``tm.solvers.transient`` and ``tm.solvers.sensitivity``.
The steady state is :class:`~pycanha.solvers.steady.SteadyState`. Radiation is
linearised around the current temperatures, the linear system is factorised and
solved, and the passes repeat until the temperatures converge. A model without
radiative couplings is linear and is solved in one pass; a second pass confirms
it, reusing the factorisation. Every solver follows the same lifecycle:

.. code-block:: python

   solver = tm.solvers.steady.steady_state
   solver.initialize()
   solver.solve()
   solver.deinitialize()

``initialize()`` resolves the settings for the current network and builds the
solver, so the model must be complete before it is called. Adding, removing or
retyping nodes or couplings after ``initialize()`` makes ``solve()`` raise
:class:`~pycanha.solvers.ModelChangedError`: call ``initialize()`` again.

Reading the results
-------------------

Node temperatures are updated in place:

.. code-block:: python

   T1 = tmm.nodes.get_T(1)
   print(f"Node 1: {T1:.2f} K")

The solver says what the last ``solve()`` did:

.. code-block:: python

   print(solver.converged, solver.iterations, solver.num_factorizations)
   print(solver.report())

Settings
--------

Each setting is an attribute of the solver, and only the settings that apply to
its type are there (a steady-state solver has no ``time_step``). A setting left
unset (``None``) takes the solver's default.

.. code-block:: python

   solver.tolerance = 1e-4      # [K]: stop when no diffusive T moves more
   solver.max_iterations = 50   # passes per solve()

``tolerance`` and ``max_iterations`` can change at any time. The others are read
by ``initialize()`` and are frozen while the solver is initialised: changing one
then raises ``RuntimeError``.

The same values can be held in a :class:`~pycanha.solvers.Settings` and given to
several solvers; a field that does not apply to a solver is ignored there with
a warning:

.. code-block:: python

   from pycanha import solvers

   shared = solvers.Settings(tolerance=1e-4, backend=solvers.Backend.EIGEN)
   tm.solvers.steady.steady_state.set_settings(shared)
   tm.solvers.transient.crank_nicolson.set_settings(shared)

``solver.explain()`` lists every setting that applies with its effective value
and where that value comes from, which is the quickest way to see what
``initialize()`` will do.

Choosing the factorisation
--------------------------

Four settings decide how the linear system is factorised. They all give the
same temperatures and differ in time and memory:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Setting
     - Values
   * - ``storage``
     - :attr:`~pycanha.solvers.Storage.SPARSE` (default) or
       :attr:`~pycanha.solvers.Storage.DENSE`. Dense needs :math:`8n^2` bytes
       per matrix and pays off for small models whose nodes are coupled to
       most of the others.
   * - ``backend``
     - :attr:`~pycanha.solvers.Backend.PARDISO` (sparse) or
       :attr:`~pycanha.solvers.Backend.LAPACK` (dense) in builds with MKL,
       :attr:`~pycanha.solvers.Backend.ACCELERATE` (sparse) on recent macOS,
       :attr:`~pycanha.solvers.Backend.EIGEN` (both) in every build. Default:
       the MKL library for the storage when ``pycanha.MKL_ENABLED`` is
       true, otherwise Accelerate where available, otherwise Eigen.
   * - ``factorization``
     - :attr:`~pycanha.solvers.Factorization.AUTO` (default),
       ``LU`` or ``CHOLESKY``. Cholesky needs a model without radiative
       couplings; ``AUTO`` picks it for such a model when the backend has it.
   * - ``threads``
     - Threads of the PARDISO and LAPACK calls; 0 keeps MKL's setting.

.. code-block:: python

   solver = tm.solvers.steady.steady_state
   solver.storage = solvers.Storage.DENSE
   solver.backend = solvers.Backend.LAPACK
   solver.initialize()

A combination that is not available -- Cholesky with radiative couplings,
PARDISO in a build without MKL -- makes ``initialize()`` raise ``ValueError``.

``solver.auto_configure()`` chooses the storage, backend, factorisation and
the options below for the current model, keeps every other setting, and returns
the settings it chose. ``solver.estimate_memory()`` gives the memory the
current settings need before anything is factorised.

Backend options
---------------

Each backend has its own group of options, set through its view:

.. code-block:: python

   solver.pardiso.level = solvers.PardisoLevel.ONE_LEVEL
   solver.pardiso.ordering = solvers.PardisoOrdering.MIN_DEGREE
   solver.eigen.ordering = solvers.EigenOrdering.AMD

PARDISO's two-level factorisation (``TWO_LEVEL``, the default) is the safe
choice. ``ONE_LEVEL`` is slightly faster on most models, but with MKL 2025.3 it
can stall with 4 or more threads on some radiative models; keep ``threads`` at
2 or below when you use it on one. ``MIN_DEGREE`` ordering is faster on nearly
dense models, where many nodes are coupled to many. ``solver.pardiso.iparm``
sets PARDISO ``iparm`` entries directly (``{index: value}``, applied after every
other setting); it is meant for diagnosis.

Large radiative models: reusing the factors
-------------------------------------------

The matrix of a radiative model changes a little at every pass. With
``reuse_factors = True`` (PARDISO or LAPACK) each pass is first solved by
iterating on the factors of an earlier one, and the matrix is factorised again
only when that fails, which saves most of the factorisations:

.. code-block:: python

   solver = tm.solvers.steady.steady_state
   solver.reuse_factors = True
   solver.reuse_tolerance = 1e-2   # relative residual of the iteration
   solver.initialize()
   solver.solve()

Each pass then solves for the change in temperature, so the iteration's
residual stays in a change that shrinks as the solve converges, not in the
final temperatures.

``fixed_couplings = True`` promises that no formula or callback changes the
couplings or capacities during ``solve()``. The constant part of the matrix is
then built once per ``solve()``. The promise is not checked: a change during
the run gives wrong results.

Re-using the solver
-------------------

After ``initialize()``, ``solve()`` can be called any number of times. Values
changed between calls are picked up, so a sweep does not pay for a new
initialisation on every point:

.. code-block:: python

   solver = tm.solvers.steady.steady_state
   solver.initialize()

   for k in [0.5, 1.0, 2.0]:
       tmm.conductive_couplings.set_coupling_value(1, 2, k)
       solver.solve()
       print(f"k = {k:.1f} W/K, T1 = {tmm.nodes.get_T(1):.2f} K")

   solver.deinitialize()
