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
effect of a parameter change on the model without solving, and set
``tmm.formulas.active`` to ``False`` to solve without them.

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

Fixed values
------------

A formula may be a number. It holds the entity at that value:

.. code-block:: python

   tmm.formulas.add_formula("QI1", 42.0)

Values that change with time or temperature
-------------------------------------------

A table of the parameters gives a value against another one.
``add_time_variable`` adds a table evaluated at the model time, which formulas
read by its name, and ``add_temperature_variable`` one that formulas call at a
temperature:

.. code-block:: python

   tmm.add_time_variable("load", [0.0, 600.0, 1200.0], [0.0, 5.0, 0.0])
   tmm.formulas.add_formula("QI1", "2 * load")

   tmm.add_temperature_variable("kappa", [200.0, 300.0], [150.0, 170.0])
   tmm.formulas.add_formula("GL(1,2)", "0.01 * kappa((T1 + T2) / 2)")

``tmm.parameters`` holds the tables: ``table(name)`` returns a copy of one,
``set_table_values`` overwrites its values and ``remove_table`` removes it.

Formulas in Python
------------------

``add_general_formula`` adds a formula written as a Python function. It receives
the model and returns the value of the entity, also during a solve:

.. code-block:: python

   def heater(tm):
       return 10.0 if tm.tmm.nodes.get_T(1) < 273.15 else 0.0

   tmm.formulas.add_general_formula("QI1", update=heater, name="heater")

It runs at its place in the order of the formulas, like the rest. Prefer an
expression where one is enough: a Python function is slower and has no
derivatives.
