CSV files and ParaView
======================

Two functions write a model and its results for other programs. Both write a
folder of files, take every data model of the model unless ``models`` names some
of them, and return the paths written.

CSV
---

.. code-block:: python

   import pycanha as pc

   pc.io.save_csv(model, "tables")                       # everything
   pc.io.save_csv(model, "tables", models=["hot"], network=False, celsius=True)

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Contents
   * - ``nodes.csv``
     - A row per node: its type, its temperature, its capacity, its heat loads
       and the rest of the values it holds now
   * - ``GL.csv``, ``GR.csv``, ``GF.csv``
     - A row per coupling: its two nodes and its value (``GF`` are the one-way ones,
       from the first node to the second)
   * - ``hot_T_K.csv``, ``hot_QI_W.csv``...
     - For the data model ``hot``, a row per time and a column per node

A node of a submodel is written ``panel:12``. The units are in the names of the
columns and of the files: ``T_K`` is a temperature in kelvin, and ``T_C`` in
Celsius, which ``celsius=True`` writes instead. The histories of the couplings
are not written; :doc:`results_hdf5` has them.

ParaView
--------

.. code-block:: python

   pc.io.save_paraview(model, "paraview")

writes the mesh of the geometry with the values of the nodes on it:
``state.vtkhdf`` with those the nodes hold now, and ``hot.vtkhdf`` with the data
model ``hot`` at all its times, which ParaView plays as an animation. It needs
ParaView 5.12 or later.

A surface has two sides with a node each, so every value is there twice:
``T_K_side1`` and ``T_K_side2`` are the temperatures of the two sides, and
``node_side1`` and ``node_side2`` the numbers of their nodes.
:doc:`/user_guide/geometry` says which side is side 1. A side without a node, or
whose node has no values, is not a number, which ParaView draws in a color of its
own.

What is not on the geometry is not in these files: the couplings, the nodes
without geometry and the nodes of submodels. The values are in single precision,
for drawing; take the numbers from the CSV files or from :doc:`results_hdf5`.
