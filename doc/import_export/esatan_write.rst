Writing an ESATAN-TMS analysis file
===================================

:func:`pycanha.io.esatan.write_analysis_file` writes a thermal model as a ``.d``
file, the analysis source of ESATAN-TMS:

.. code-block:: python

   from pycanha.io.esatan import write_analysis_file

   report = write_analysis_file(
       model,
       "plate.d",
       labels={1: "PANEL", 2: "BOX"},
       blocks={"$EXECUTION": "      CALL SOLVFM", "$OUTPUTS": "      CALL PRNDTB(' ', 'T', CURRENT)"},
   )
   print(report.summary())

:class:`~pycanha.io.ESATANReader` reads the same model back from it, with the
same nodes, values, conductors, parameters, tables, formulas and submodels, and
:func:`pycanha.io.esatan.run` solves it. The model itself does not change.

.. important::

   This function is in active development. Files of small models, with all that this
   page describes, have been solved in ESATAN-TMS with the temperatures of pycanha.
   Compare a first run of your own model in ESATAN-TMS with pycanha's results before
   you rely on it.


What goes where
---------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - In the model
     - In the file
   * - Nodes
     - ``$NODES``: ``D`` for the diffusive ones and ``B`` for the boundary ones, with
       ``T``, ``C`` and every other entity that is not zero
   * - Conductive, radiative and one-way couplings
     - ``GL``, ``GR`` and ``GF`` of ``$CONDUCTORS``
   * - Parameters
     - ``$REAL``, ``$INTEGER`` and ``$CHARACTER`` constants. One with the name and the
       type of a control constant (``NLOOP``, ``RELXCA``...) that no formula reads goes
       to ``$CONTROL``
   * - ``tmm.stefan_boltzmann``
     - ``STEFAN`` of ``$CONTROL``, always: the default of ESATAN-TMS is another value
   * - Tables of the parameters and of ``thermal_data``
     - Arrays of x, y rows, ``KT(2, 3) = ...``
   * - Formulas
     - The expression of the entity in ``$NODES`` or ``$CONDUCTORS``, or a statement of
       ``$VARIABLES1``; see below
   * - Submodels
     - ``$MODEL PANEL`` ... ``$ENDMODEL PANEL`` inside the main model. The couplings
       between two of them are of the main model, and a parameter ``PANEL__QP`` is the
       constant ``QP`` of ``PANEL``, as the reader names them

Temperatures are in degrees Celsius, as ESATAN-TMS takes them by default.
``temperature_units="K"`` writes them in kelvin, with ``TABS = 0.0`` in
``$CONTROL``.

The operations blocks are empty but for what the formulas need: ``blocks`` gives
their text, in fixed-form Fortran. A ``$VARIABLES1`` given there goes after the
statements of the formulas.


Formulas
--------

A formula becomes the expression of its entity wherever a data block can hold it.
ESATAN-TMS evaluates it again during the solution, as pycanha does, and the reader
makes it a formula again:

.. code-block:: text

   GL(1, 2) = K * CNDFN3(T1 + 273.15D0, T2 + 273.15D0, KT);

A temperature of the file is in its own unit, hence the 273.15. A table at a value
is ``INTRP1(x, KT, 1)`` and its mean between two is ``CNDFN3(a, b, KT)``. Numbers are
in double precision (``0.5D0``), because ESATAN-TMS compiles the expression.

These are statements of the main model's ``$VARIABLES1`` instead:

- a formula that reads the time, itself or through a table at the time;
- one that calls a function: ``EXP``, ``LOG``, ``SQRT``, ``ABS``, ``MAX``, ``MIN``,
  ``SIN``, ``COS``, ``TAN``, ``ASIN``, ``ACOS``, ``ATAN``, ``ATAN2``, ``SINH``, ``COSH``
  or ``TANH``;
- one of a node of a submodel that reads something outside it;
- one of more than 500 characters, for ESATAN-TMS stops with a data block that has a
  longer expression.

ESATAN-TMS and :func:`pycanha.io.esatan.run` evaluate them as often as the others.
The reader does not apply operations blocks, so after
:class:`~pycanha.io.ESATANReader` alone those entities keep the value they have when
the file is written. An info diagnostic (``DECK_WRITE_VARIABLES1``) names each one.

ESATAN-TMS evaluates ``$VARIABLES1`` and then the data blocks in their order, and
pycanha its formulas in the order they were added. A formula that reads what an
earlier one gives has that one's expression written into it when the file would
evaluate it too late. Where that is too long even for a statement of ``$VARIABLES1``, the
formula reads the value of the evaluation before, with a warning
(``DECK_WRITE_ORDER``): the iterations of a solution bring both to the same values.


Tables
------

ESATAN-TMS interpolates an array linearly and holds its end values outside the
data:

- a table that holds its value until the next point (``NEAREST_LOWER``, a step) or
  takes the next one (``NEAREST_UPPER``) has another point beside each step, a billionth
  of the table's length away;
- one that repeats (``PERIODIC``) is read with ``INTCY1`` in ``$VARIABLES1``, its x values
  moved to start at zero;
- one with ``LINEAR`` or ``THROW`` extrapolation holds its end values, with a warning
  (``DECK_WRITE_EXTRAPOLATION``);
- one that no formula calls is an array, which the reader gives to
  ``thermal_data.tables``.


What is not written
-------------------

The returned :class:`~pycanha.io.diagnostics.DiagnosticCollector` has an entry for
everything that the file does not hold or holds in another way. With ``strict=True``
the first one of severity ``unsupported`` or ``error`` raises instead, and no file is
written.

``DECK_WRITE_FORMULA``
   A formula given by a Python function, or with a function that Fortran does not
   have (``floor``, ``sign``...). The entity has its value of now.

``DECK_WRITE_HEATER``, ``DECK_WRITE_CALLBACK``
   The heaters of ``tmm.heaters`` and the Python callbacks. The power that a heater
   gives now stays in the loads.

``DECK_WRITE_DIFFUSIVE_T``
   A formula of the temperature of a diffusive node: in an analysis file it would be
   an initial value.

``DECK_WRITE_FORMULAS_OFF``
   The formulas are off (``tmm.formulas.active``): only the values are written.

``DECK_WRITE_PARAMETER``
   A parameter that is a ``bool``, an array, an integer beyond 32 bits, a text of more
   than 132 characters or not finite.

``DECK_WRITE_NOT_FINITE``
   A value that is infinite or not a number: ``U`` (undefined) in a node, and no
   conductor.

``DECK_WRITE_RENAMED``
   A name with other characters than letters, digits and ``_``, or one that is taken
   by a control constant, a Fortran function, a library routine (``COND``, ``CP``...) or
   an entity (``QI1``), gets another in the file, everywhere it is used. So does a name
   longer than ESATAN-TMS takes: 18 characters for a parameter or a table, and 24 for a
   model or a submodel.

``DECK_WRITE_LABEL``
   The label of a node has its first 24 characters, those that ESATAN-TMS keeps.

``DECK_WRITE_TIME``
   The formulas read the time and it is not zero in the model.

``DECK_WRITE_VARIABLES1_MEAN``
   A statement of ``$VARIABLES1`` with ``CNDFN3``: ESATAN-TMS has it there, and
   :func:`pycanha.io.esatan.run` does not yet.

The geometry, the solver settings and the stored results are not part of an analysis
file. A node number must be between 1 and 2147483647, or the function raises
``ValueError``.
