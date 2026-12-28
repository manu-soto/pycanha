:mod:`pycanha.solvers` — Solvers
================================

.. currentmodule:: pycanha.solvers

The solvers are grouped by the question they answer, one submodule each:
:mod:`pycanha.solvers.steady`, :mod:`pycanha.solvers.transient` and
:mod:`pycanha.solvers.sensitivity`. A model owns one solver of each type
(``tm.solvers.steady.steady_state``, ``tm.solvers.transient.crank_nicolson``,
``tm.solvers.sensitivity.jacobian_propagation``). Every solver follows the same
``initialize()``, ``solve()``, ``deinitialize()`` lifecycle. See
:doc:`/user_guide/steady_state` and :doc:`/user_guide/transient`.

Everything here is re-exported from :mod:`pycanha_core.solvers` as it is, so
the objects a model hands back are instances of these classes. The base class
:class:`~pycanha_core.solvers.Solver`, the registry, the settings, their
enumerations, the report and the resolution helpers are documented on the
:doc:`pycanha_core.solvers` page.

Solver types
------------

.. autoclass:: pycanha.solvers.steady.SteadyState
   :members:
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: pycanha.solvers.transient.CrankNicolson
   :members:
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__

.. autoclass:: pycanha.solvers.sensitivity.JacobianPropagation
   :members:
   :show-inheritance:
   :exclude-members: __dict__, __weakref__, __module__
