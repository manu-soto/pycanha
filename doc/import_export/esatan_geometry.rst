ESATAN-TMS geometry
===================

pycanha reads and writes ESATAN-TMS geometry files as a
:class:`~pycanha.gmm.GeometryModel`. The reader accepts a ``.erg`` geometry
file, an included ``.gmm`` fragment, or a ``.etms`` model file.

.. code-block:: python

   from pycanha.gmm import GeometryModel

   model = GeometryModel("SATELLITE")
   report = model.io.read_esatan_erg("satellite.erg")

   print(model.format_tree())
   print(report.summary())

The model is populated in place. The same accessor is reachable from a
:class:`~pycanha.ThermalModel` as ``tm.gmm.io.read_esatan_erg(...)``.

Only the geometry is read. Radiative cases, mission definitions, conductors and
boundary conditions in the same file are ignored.

The import report, its severities and the ``strict`` and ``on_diagnostic``
options are described in :doc:`index`.


Reading options
---------------

``prop_env``
   The property environment (``"EOL"``, say) whose optical rows are used, as a
   radiative case selects it. An optical with no row for it, and every optical
   when it is ``None``, uses its default row.

``relocate_includes``
   An included file that cannot be found raises ``EsatanParseError``. Models
   often name their includes by absolute paths on the machine they were written
   on; with ``relocate_includes=True`` they are looked for in the model's
   folder (or a folder above it) instead. One old to new folder pair is chosen
   for the whole read and reported as ``ERG_INCLUDE_RELOCATED``.

``temperature_units``
   The scale of the temperature axis of the property tables, ``"C"`` (the
   default) or ``"K"``. See `Materials`_.


Materials
---------

A bulk material gives the shell its density, specific heat and conductivity.

A specific heat or a conductivity may name a temperature table
(``DEFINE_PROPERTY``). The material follows the table, which the model holds
over kelvin, and its number is the table's value at 0 °C. A table the model
cannot follow, step-wise or with a temperature repeated, leaves the number
alone, and the read reports ``ERG_PROPERTY_FROZEN`` with the bulks concerned.
``temperature_units`` says where 0 °C is on the table's axis: ``x = 0`` in
Celsius, ``x = 273.15`` in kelvin. A Celsius table that never goes below 0, or
a kelvin table that does, is reported as ``ERG_PROPERTY_SCALE``, since the
scale is probably the other one.

An orthotropic bulk keeps ``cond1`` as its conductivity; ``cond2`` and
``cond3`` are dropped with ``ERG_ORTHOTROPIC_BULK``.

``through_cond`` says how the two sides of a shell are linked: through the bulk
conductivity (``BULK``), not at all (``NONE``) or by a conductance and an
emittance (``EFFECTIVE``). Any other value is reported as
``ERG_THROUGH_THICKNESS`` and the shell keeps the setting it had.


Node numbers
------------

The faces of side Y are numbered from ``nbaseY``, stepping by ``ndeltaY``
across the mesh.

``SET_ATTRIBUTE_RECURSIVE`` and ``DEFINE_GEOMETRY_ATTRIBUTES`` number all the
shells they give one ``nbaseY`` in a single sequence, as ESATAN-TMS does: in the
order of the shells' names, each from where the one before ends, also those that
another statement gave that number, on the other side or in another sub-model.
``nbaseY = 0`` leaves the numbers as they are. In a definition and in an
assignment (``X.NBASE1 = 1000;``) the shell starts from the number itself.

``ndeltaY_1`` and ``ndeltaY_2`` step each mesh direction on its own, and the
thermal mesh keeps both.

``DEFINE_GEOMETRY_ATTRIBUTES`` with ``faces = {...}`` and ``nbase`` renumbers
single cells; faces ``2k - 1`` and ``2k`` are the two sides of cell ``k``. It is
applied when the side still numbers its cells with one start and one step along
each direction afterwards (a step may be negative). A side that does not is
reported as ``ERG_ATTRIBUTE_SELECTION`` and keeps its own numbering.

Sub-models share one node-number space here. Two named sub-models that use the
same node number are an error, ``ERG_SUBMODEL_NODE_CLASH``, which lists the
first numbers concerned.

Labels, criticalities and sub-model names have no place in the model. Each
kind is reported once per file, with the count and the first surfaces
(``ERG_DROPPED_LABEL``, ``ERG_DROPPED_CRITICALITY``,
``ERG_DROPPED_SUBMODEL``).


Writing
-------

.. code-block:: python

   report = model.io.write_esatan_erg("out.erg", name="SATELLITE")

``name`` is the model name written into the file. It defaults to the model's
own name.

Primitives are written by their defining points. Only what the model holds is
written: labels, sub-model names, criticalities and insulation have no place in
a :class:`~pycanha.gmm.GeometryModel` yet. Colors are matched to the ESATAN
palette by nearest RGB distance.

A model whose surfaces took their corners from an array is written with those
corners in place, since reading substitutes each element where it was used and
keeps no record of where the value came from. The geometry is the same; the
array is not reconstructed, and neither is the fact that two surfaces named the
same element.


Arrays
------

A model may collect its points into an array and name the elements as corners:

.. code-block:: text

   POINT grid[4];
   grid[1] = [0.0, 0.0, 0.0];
   ...
   T1 = SHELL_TRIANGLE(point1 = grid[1], point2 = grid[2], point3 = grid[3], ...);

Indices count from one and may be computed. An array is equally usable whole,
which is how a mesh-position list and a material property table are passed.

Two limits are worth knowing. Only one-dimensional arrays can be indexed; a
multi-dimensional one still works passed by name, but indexing it is reported
and skipped. And an element that nothing assigned reads as zero -- a point at
the origin, a number at 0.0 -- which is what the source format does too, so it
is reported as ``ERG_ARRAY_UNASSIGNED`` rather than left to surface later as a
degenerate surface.


Control flow
------------

``IF``, ``SWITCH``, ``FOR``, ``WHILE`` and ``REPEAT`` run as they do in the
source format, so geometry built or moved in a branch or a loop is read, and
``DELETE`` removes a symbol so its name can be declared again. A name keeps its
last value: a shell assigned in every iteration of a loop is, after the loop,
the one the last iteration built.

What the language does not allow is refused with an error rather than read:
a declaration inside a construct (``ERG_DECLARATION_IN_BLOCK``) and a test that
is not ``TRUE`` or ``FALSE`` (``ERG_TEST_VALUE``). A loop whose test cannot
change is stopped (``ERG_LOOP_STALLED``), and so is one that runs past an
iteration limit (``ERG_LOOP_LIMIT``).


Construct coverage
------------------

The table lists every ESATAN geometry construct and what the reader does with
it. It is generated from the reader's own mapping tables when this page is
built, so it describes the installed version rather than a hand-maintained
copy.

``supported``
   Represented with no loss.

``lossy``
   Represented, but something is discarded.

``dropped``
   Skipped. The model loads without it.

``unsupported``
   No representation at all. The construct is refused.

``n/a``
   Not a geometry construct, or has no effect.

.. csv-table:: ESATAN-TMS geometry constructs
   :file: esatan-coverage.csv
   :header-rows: 1
   :widths: 24 9 18 13 36
   :class: longtable

.. note::

   The ``fixture`` column names the model under ``tests/data/esatan/`` that
   exercises the construct; it is filled by reading those models, so it is a
   fact about the tree rather than a claim about it. A construct with no
   fixture named is one no committed model carries -- either because it has no
   pycanha representation, or because the model that provokes it is small
   enough to be written inside the test that needs it.
