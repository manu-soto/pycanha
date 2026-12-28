:mod:`pycanha_core.solvers` — Solver settings and base
========================================================

.. currentmodule:: pycanha_core.solvers

What the solver types share: the :class:`Solver` base, the registry a model
holds them in, the :class:`Settings` and their enumerations, what
``initialize()`` does with them, and the report. The solver types themselves
are on the :doc:`pycanha.solvers` page; :mod:`pycanha.solvers` re-exports every
name here.

A solver works on one model with one :class:`Settings`. Each solver class has
an attribute for every setting that applies to its type, and only for those:
``crank_nicolson.time_step`` exists, ``steady_state.time_step`` is an
``AttributeError``. Unset settings (``None``) take the solver's default.
``settings()`` returns a copy; attributes, :meth:`Solver.set` and
:meth:`Solver.set_settings` write through to the solver. The INIT settings
(see :class:`Mutability`) are read by ``initialize()`` and frozen while the
solver is initialised: changing one then raises ``RuntimeError``. A set field
that does not apply to a solver is ignored there with a warning at
``initialize()``, so one :class:`Settings` can be shared by every type.

Solver base
-----------

.. autoclass:: Solver
   :members:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: PardisoView
   :members:

.. autoclass:: EigenView
   :members:

.. autoclass:: AccelerateView
   :members:

.. autoexception:: ModelChangedError

Settings
--------

.. autoclass:: Settings
   :members:
   :special-members: __init__, __str__

.. autoclass:: PardisoSettings
   :members:
   :special-members: __init__

.. autoclass:: EigenSettings
   :members:
   :special-members: __init__

.. autoclass:: AccelerateSettings
   :members:
   :special-members: __init__

.. autofunction:: setting_fields

.. autofunction:: setting_field

.. autoclass:: SettingField
   :members:

Enumerations
------------

.. autoclass:: SolverType
   :members:
   :undoc-members:

.. autoclass:: Storage
   :members:
   :undoc-members:

.. autoclass:: Backend
   :members:
   :undoc-members:

.. autoclass:: Factorization
   :members:
   :undoc-members:

.. autoclass:: PardisoOrdering
   :members:
   :undoc-members:

.. autoclass:: PardisoLevel
   :members:
   :undoc-members:

.. autoclass:: EigenOrdering
   :members:
   :undoc-members:

.. autoclass:: AccelerateOrdering
   :members:
   :undoc-members:

.. autoclass:: Mutability
   :members:
   :undoc-members:

.. autoclass:: Origin
   :members:
   :undoc-members:

Resolution
----------

What ``initialize()`` does with the settings, available without a solver.

.. autoclass:: ResolveContext
   :members:
   :special-members: __init__

.. autofunction:: resolve_context

.. autofunction:: resolve

.. autoclass:: ResolvedSettings
   :members:

.. autoclass:: ResolvedPardiso
   :members:

.. autoclass:: ResolvedEigen
   :members:

.. autoclass:: ResolvedAccelerate
   :members:

.. autoclass:: NotApplied
   :members:

.. autofunction:: explain_settings

.. autoclass:: SettingsExplanation
   :members:

.. autoclass:: FieldExplanation
   :members:

.. autofunction:: changed_init_fields

.. autofunction:: check_settings_change

.. autofunction:: accelerate_available

.. autofunction:: all_dense_output_attributes

.. autofunction:: all_output_attributes

Report and memory
-----------------

.. autoclass:: SolverReport
   :members:
   :special-members: __str__

.. autoclass:: SolveStatus
   :members:
   :undoc-members:

.. autoclass:: NonConvergedStep
   :members:

.. autoclass:: SolverMemory
   :members:
   :special-members: __str__

.. autofunction:: format_bytes

.. autofunction:: parse_memory_size

Registry and callbacks
----------------------

.. autoclass:: SolverRegistry
   :members:

.. autoclass:: SteadySolvers
   :members:

.. autoclass:: TransientSolvers
   :members:

.. autoclass:: SensitivitySolvers
   :members:

.. autoclass:: CallbackRegistry
   :members:

.. autoclass:: CallbackContext
   :members:
