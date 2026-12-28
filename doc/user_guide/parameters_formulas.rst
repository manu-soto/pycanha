Parameters and formulas
=======================

The parameter and formula system links model quantities to named values, so a
sweep or a sensitivity study changes one number instead of many.

.. important::

   This system is in active development. The API described here is not stable
   and will change.

Concepts
--------

**Parameter**
   A named value. It can be changed between solver calls.

**Entity**
   A handle to one scalar quantity in the model, a node attribute or a coupling
   value.

**Formula**
   A rule that writes into an entity.

A solver applies the formulas before every linear solve, so a solve always
uses the current parameters. Call ``tmm.formulas.apply_formulas()`` to see the
effect of a parameter change on the model without solving.

Formulas run in the order they were added, so one may read what an earlier
one wrote. ``move_formula`` and ``move_formula_to_end`` change the order.

Creating entities
-----------------

.. code-block:: python

   qi_entity = tmm.entities.internal_heat(1)          # internal heat load of node 1
   g_entity = tmm.entities.conductive_coupling(1, 2)
   r_entity = tmm.entities.radiative_coupling(2, 3)

:class:`~pycanha_core.tmm.EntitiesHelper` covers every node attribute:
``temperature``, ``capacity``, ``internal_heat``, ``solar_heat``,
``albedo_heat``, ``earth_ir`` and ``other_heat``, all taking a node number.
``attribute(token, node_num)`` takes the attribute token directly.

Each entity has ``get_value()`` and ``set_value()`` to read and write the model
quantity directly, and ``string_representation()`` for its label.

.. note::

   Entities also have a text form, ``"QI1"`` for the internal heat load of node
   1 and ``"GL(1, 2)"`` for a conductive coupling. That spelling is inherited
   from ESATAN-TMS. It may change, and other input languages may be added, so
   prefer the typed accessors above. ``add_formula`` currently takes the text
   form.

Linking parameters to entities
------------------------------

.. code-block:: python

   tmm.parameters.add_parameter("k", 1.0)
   tmm.formulas.add_formula("GL(1,2)", "k")

Sweeping a parameter
--------------------

.. code-block:: python

   import numpy as np

   solver = tm.solvers.steady.steady_state
   solver.initialize()

   k_values = np.linspace(0.5, 10.0, 50)
   temperatures = []

   for k in k_values:
       tmm.parameters.set_parameter("k", k)
       solver.solve()
       temperatures.append(tmm.nodes.get_T(1))

   solver.deinitialize()

Fixed values and Python functions
---------------------------------

A number instead of an expression holds an entity at a constant. A Python
function with no arguments that returns a float is called every time the
formulas are applied, at its position among them:

.. code-block:: python

   tmm.formulas.add_formula("QI1", 42.0)
   tmm.formulas.add_callable_formula("QI2", lambda: heater_power())
   tmm.formulas.apply_formulas()

A formula keeps its target: remove it with ``remove_formula("QI1")`` before
adding another one there.

A general formula is a Python function that receives the model and returns the
value of the entity, also during a solve:

.. code-block:: python

   def heater(tm):
       return 10.0 if tm.tmm.nodes.get_T(1) < 273.15 else 0.0

   tmm.formulas.add_general_formula("QI3", update=heater, name="heater")

It runs after every other formula, as in pycanha 0.24, so it reads their values
of the same apply; with ``last=False`` it runs at its place in the insertion
order instead, and ``move_formula`` places it anywhere. Prefer an expression
where one is enough: a Python function is slower and has no derivatives.

Formulas added from C++ (a reader of the core) are not seen by the collection:
``tmm.formulas.keep_general_formulas_last()`` puts the general formulas back
at the end. The same holds for formulas added to a model whose collection is
not pycanha's.

Tables
------

A table of the parameters is called from formulas as ``name(argument)``, for
instance a conductivity against temperature. A table evaluated at ``time`` is
also looked up at every callback and published as a parameter of its name:

.. code-block:: python

   import numpy as np
   from pycanha.tmm import LookupTable1D

   tmm.parameters.add_table(
       "k_al", LookupTable1D(np.array([200.0, 300.0]), np.array([160.0, 170.0]))
   )
   tmm.formulas.add_formula("GL(1,2)", "0.01 * k_al((T1 + T2) / 2)")

   tmm.add_time_variable("heater", [0.0, 600.0], [0.0, 25.0])  # table at time
   tmm.formulas.add_formula("QI1", "heater")

The ``time`` parameter follows ``tmm.time`` in the solver callbacks. Outside a
solve, ``tmm.callback_solver_loop()`` after setting ``tmm.time`` publishes the
tables at that time and applies the formulas.

``tmm.parameters`` holds the tables: ``table(name)`` returns a copy of one,
``set_table_values`` overwrites its values and ``remove_table`` removes it.

Changes with pycanha-core 0.25
------------------------------

- ``ParameterFormula`` and ``ValueFormula`` are gone: write
  ``add_formula(target, "name")`` or ``add_formula(target, value)``.
  ``add_parameter_formula``, ``add_value_formula``, ``add_expression_formula``,
  ``create_parameter_formula`` and ``apply_compiled_formulas`` still work and
  warn.
- Time and temperature variables are tables of the parameters.
  ``has_/get_/remove_time_variable`` and the temperature ones still work and
  warn; ``parameters.has_table``, ``table`` and ``remove_table`` replace them.
- ``callbacks_active = False`` no longer stops the formulas:
  ``formulas.active = False`` does.
- The solvers relax their iterations by default (``relaxation_mode =
  ADAPTIVE``); ``relaxation_mode = RelaxationMode.FIXED`` with ``relaxation =
  1.0`` gives pycanha-core 0.24's iterations. The list of every change is in
  the documentation of pycanha-core, "Moving from 0.24 to 0.25".
