Heat between groups of nodes
============================

:mod:`pycanha.flows` adds up the conductors that join two groups of nodes and the
heat that goes through them, to see where the heat of an equipment leaves by.

.. code-block:: python

   from pycanha import flows

   groups = {"Battery": "200-205", "Radio": "300-305", "Body": "100-153", "Space": 99999}

   table = flows.evaluate(model, groups)
   print(table)
   table.to_csv("flows.csv")

.. code-block:: text

   From     To      GL    GR  Conductive  Radiative    Total
                   W/K    m2           W          W        W
   Battery  Radio    -  0.03           -      -0.87    -0.87
   Battery  Body   0.8   0.2        8.15       1.72     9.87
   Radio    Body   0.5  0.15       17.50       5.64    23.13
   Body     Space    -     2           -      57.11    57.11
   Body     rest   0.2   0.1      -13.88     -10.23   -24.11
   Space    rest     -   4.4           -    -575.89  -575.89
   Heat from the first group to the second; negative, the other way.

The battery dissipates 9 W: it gives 9.87 W to the body and takes 0.87 W from the
radio.

The nodes of a group are a number, a list, or text: ``"100-110 200 panel:5"`` is every
node the model has between 100 and 110, node 200, and node 5 of the submodel
``panel``. A node cannot be in two groups. All the other nodes are one more group,
``rest``, so that the rows of a group add up to all the heat it gives; pass
``rest=None`` to leave them out.

The groups can also come from elsewhere:

* ``{item.name: item.nodes for item in margins.read_equipment("limits.csv")}`` are
  those of the file of limits of :doc:`margins`;
* ``flows.default_groups(model)`` are the parts directly under the root of the
  geometry, the submodels, and each boundary node in neither.

What the numbers are
--------------------

``GL`` and ``GR`` are the sums of the couplings between a node of the first group and
one of the second. The couplings inside a group are not in the table, and ``GL`` is
not the conductance from one end of a group to the other.

``table["Battery", "Body"]`` is the :class:`~pycanha.flows.Flow` from the first group
to the second, whichever the table has first:

.. code-block:: python

   table["Battery", "Body"].total       #  9.87 W
   table["Body", "Battery"].conductive  # -8.15 W

A model with one-way couplings has two more columns, with the ``GF`` from the first
group to the second and the heat it carries, ``GF (T1 - T2)``. The second group
receives that heat and the first does not lose it, as in the balance of the nodes:
leave it out when adding up what the first group gives. A coupling from a group to one
before it in the table has a row of its own.

A transient
-----------

Give the data model, or its name, for the average over its times:

.. code-block:: python

   orbit = flows.evaluate(model, groups, "hot case", start=9 * 5400.0, end=10 * 5400.0)
   orbit["Body", "Space"].total             # average of the last orbit [W]
   orbit.history("Body", "Space")           # at each of orbit.times [W]

   flows.evaluate(model, groups, "hot case", time=52000.0)   # at the nearest stored time

The conductors are those the solver stored, when ``KL`` and ``KR`` were in its
``output_attributes`` before the run. The ones it did not store are taken as the model
has them now, and the table says so. They are those of the run only if nothing has
changed them since it started: a formula or a table that depends on the time or the
temperature, a callback, or an edit of the model after the run.

In the viewer
-------------

``model.explore(groups=groups)`` draws the same flows as arrows over the geometry, for
any case and instant. See :ref:`the-interactive-viewer`.
