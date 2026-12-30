Margins against the limits of the equipment
===========================================

:mod:`pycanha.margins` compares the temperatures of a model with the limits of
its equipment and gives the table a thermal analysis report ends with.

The limits
----------

An :class:`~pycanha.margins.Equipment` is a name, the nodes it is made of and
its limits, in kelvin. The limits of a whole spacecraft are easier to keep in a
CSV file, which gives them in Celsius or in kelvin as its header says:

.. code-block:: text

   equipment,nodes,lower_C,upper_C,uncertainty_K
   Battery,100-110,0,40,5
   Radiator,200 panel:5,-60,,5

.. code-block:: python

   from pycanha import margins

   limits = margins.read_equipment("limits.csv")

``100-110`` is every node the model has between the two numbers, and
``panel:5`` is node 5 of the submodel ``panel``. An empty limit is a side
without one. A file separated by semicolons with decimal commas is read too. All
the cases of a table must have the same nodes in each range.

The table
---------

.. code-block:: python

   store = model.tmm.thermal_data.models
   cases = {"hot": store.get_model("hot"), "cold": store.get_model("cold")}

   table = margins.evaluate(cases, limits, start=20 * 5400.0)
   print(table)
   table.to_csv("margins.csv")

.. code-block:: text

   Equipment  Uncert.  Lower  Coldest  Margin  Upper  Hottest  Margin
   Battery        5.0    0.0     -2.1    -7.1   40.0     31.4     3.6  OUT OF LIMITS
   Radiator       5.0  -60.0    -48.3     6.7      -     12.9       -
   Limits and temperatures in degC, uncertainty and margins in K.

Each row has the coldest and the hottest temperature of the equipment over all
its nodes, all the cases and all the stored times. The rows of the table and the
CSV file also say at which node, in which case and when each of the two happens.
``start`` leaves out the beginning of a transient, before it is periodic. A
model can be given in place of a data model, for the temperatures a steady-state
solver leaves on its nodes.

The uncertainty of the equipment widens the calculated range on both sides:

* lower margin = (coldest - uncertainty) - lower limit
* upper margin = upper limit - (hottest + uncertainty)

A negative margin is a limit passed, and ``table.failures`` has the rows with
one. :doc:`uncertainty` shows how to estimate the uncertainty itself. When the
limits depend on the case, as the operating and the non-operating ones do, call
:func:`~pycanha.margins.evaluate` once for each set of cases.
