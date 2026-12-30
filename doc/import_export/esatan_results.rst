ESATAN-TMS results and analysis files
=====================================

Two ESATAN-TMS file types build or fill a TMM. A ``.TMD`` file holds the
results of a run and the network they were computed on. A ``.d`` file holds the
analysis source: the declarative blocks that define the network, and the
imperative blocks that drive it.

pycanha writes the second one, a ``.d`` (:doc:`esatan_write`), and not the first.

.. important::

   Both readers are in active development. The APIs are not stable.


Building a model from a TMD file
--------------------------------

:meth:`~pycanha.ThermalModel.from_esatan_tmd` builds a complete TMM: the nodes
with their temperatures, thermal capacities and heat loads, and both the
conductive and the radiative couplings. The result is solvable.

.. code-block:: python

   import pycanha as pc

   model = pc.ThermalModel.from_esatan_tmd("DISCTR_STEADY.TMD", name="disc")

   print(model.tmm.nodes.num_nodes)
   print(model.tmm.conductive_couplings.get_coupling_value(1000, 1001))

The temperatures stored in the file are the solution of the run that produced
it, and they are loaded as they are.

To read into a model that already exists, use
:meth:`~pycanha.ThermalModel.read_tmd`, or
:meth:`~pycanha.ThermalModel.load_tmd` for the same call returning the model:

.. code-block:: python

   model = pc.ThermalModel("disc")
   model.read_tmd("DISCTR_STEADY.TMD")

Two engines read the same file:

``engine="python"``
   The default. The h5py reader in :class:`~pycanha.io.ESATANReader`.

``engine="cpp"``
   The reader in the compiled core.

Both skip the nodes marked inactive in the file, add the conductors between
the same two nodes into one coupling, and give the nodes their submodels when
submodels of the file use a number twice.


Reading transient results without building a model
--------------------------------------------------

:meth:`~pycanha.tmm.ThermalMathematicalModel.read_tmd_transient` reads the time
dependent results into a named data model inside
:class:`~pycanha.tmm.ThermalData`. It does not create nodes or couplings.

.. code-block:: python

   model = pc.ThermalModel("disc")
   node_numbers = model.tmm.read_tmd_transient("DISCTR_TRANSIENT.TMD", "transient")

   data = model.tmm.thermal_data.models.get_model("transient")
   times = data.T.times                 # time samples [s]
   temperatures = data.T.values         # (n_steps, n_nodes)

The returned list gives the node number of every column, in column order. When
submodels of the file use a number twice, the numbers repeat there, and
``data.node_submodels`` and ``data.submodel_names`` tell the nodes apart. The
ESATAN-TMS user-defined time dependent constants come with the results, in
their three types:

.. code-block:: python

   constants = data.constants

   constants.real_names
   constants.int_names
   constants.char_names
   constants.times                      # [s]

   constants.real_values                # (n_steps, n_real)
   constants.char_value(step, index)

``model_name`` names the data model. ``overwrite=True`` replaces one that
already exists. ``attributes`` selects which attributes to read instead of all
of them.


Reading an analysis file
------------------------

:class:`~pycanha.io.ESATANReader` parses a ``.d`` file. The declarative blocks
populate the model. The imperative blocks are translated to Python on a best
effort basis and never change the model. To solve the file, imperative blocks
included, see :doc:`esatan_run`.

.. code-block:: python

   from pycanha.io import ESATANReader

   model = pc.ThermalModel()
   reader = ESATANReader(model)
   reader.parse_analysis_file("model.d")

``$LOCALS``, ``$CONSTANTS``, ``$ARRAYS``, ``$ALIAS``, ``$NODES`` and
``$CONDUCTORS`` are processed in that fixed order, whatever order the file
uses. Node and conductor
values that are expressions instead of numbers become parameters and formulas,
attached once the whole network exists.

Every array of ``$ARRAYS`` -- of any rank, ``REAL``, ``INTEGER`` or
``CHARACTER``, with ``/SIZE = n/`` or more values than its dimensions -- is kept
on ``reader.arrays`` as a numpy array, ``NAME(i, j)`` being
``arrays[NAME][j-1, i-1]``. The numeric two-dimensional ones of x, y rows are
also registered as lookup tables on ``model.tmm.thermal_data.tables``. A
``/DEFERRED/`` array, whose values are in the analysis case definition file,
and a definition that cannot be read are reported as errors. ``$TABLE`` arrays
of one or two independent variables are kept on ``reader.tables`` as the list
of points they tabulate; one of three variables, or a row whose length does not
match the list it follows, is an error. An element of a
numeric array in an expression, ``KVEC(2)`` or ``CX(1, N)``, takes its value,
the array as written; an element of an ``INTEGER`` array is an integer, so
``IARR(3) / 2 * 1.0`` is 2.0 when ``IARR(3)`` is 5, as in ESATAN-TMS.
An interpolation of order 1 in a node or conductor expression --
``INTRP1(x, A, 1)`` and ``NODFN1(Tn, A, 1)`` in a ``$TABLE`` of one variable or
an array ``A(2, n)`` of x, y pairs, ``CNDFN1(Tn1, Tn2, A, 1)`` at the mean of
the two temperatures, ``INTRP2(x, y, A, 1)`` in a ``$TABLE`` of two variables
on a full grid -- becomes a call of linear tables of the model
(``model.tmm.parameters.table_names()``), which takes the end value outside the
data, so the formula follows the temperatures. ``CNDFN3(Tn1, Tn2, A)``, the
mean of ``A`` between the two temperatures, becomes a call ``A(from, to)`` of the
table's mean, and the shorthands ``NODFNC(1, A, N)`` of a node entity and
``CNDFNC(1, A, N)`` / ``CNDFNC(3, A)`` of a GL the calls they stand for. Another
order or type leaves the entity without its formula, with an error.

The functions of Fortran 77, in capitals as ESATAN-TMS takes them, become those
of the core's formulas: ``SQRT``, ``EXP``, ``LOG``, ``LOG10``, the trigonometric
and hyperbolic ones, ``ABS``, ``MAX``, ``MIN``, ``MOD`` and ``DIM``, with their
older names such as ``DSQRT`` and ``AMAX1``. ``TIMEM`` is the time of the model
when the solution evaluates the formula. A function of integers gives an
integer, so ``MAX(N, 2) / 2`` is 3 when ``N`` is 7. ``MOD(x, p)`` is computed as
``x - p * truncate(x / p)``: where ``x`` is a whole number of periods but for the
rounding, a formula may give 0 and compiled Fortran almost ``p``. A constant or
an array called as one of the functions is an error, as in ESATAN-TMS. ``INT``, ``NINT`` and ``SIGN``
of a value that is not a constant integer, and the times of the step ``TIMEN``,
``TIMEO`` and ``DTIMEU``, leave the entity without its formula, with an error.

The interpolation functions take the values of their variables in double
precision: an
expression that passes a REAL literal without a D exponent (``20.0``), an
INTEGER literal or constant, or an expression of only these, is refused the same
way (``DECK_UNSUPPORTED_ARGUMENT``), since the compiled program reads that value
as a double precision number; ``ESATANReader(tm, argument_mismatch="convert")``
converts it instead, with a warning. A zero is taken as zero in any type.

A line whose first non-blank character is ``$`` holds a keyword, as in
ESATAN-TMS. A model may hold several ``$CONSTANTS`` and ``$ARRAYS`` blocks: each
is read, in order, from its own start; repeated operations blocks are joined.
A second ``$LOCALS``, ``$NODES``, ``$CONDUCTORS`` or ``$EVENTS``, which
ESATAN-TMS refuses, is an error (the last one is read, as before), and so is a
keyword the reader does not know, whose text is skipped rather than read as part
of another block. One-line ``FUNCTION`` definitions in a data block are reported
and removed. In a data block only ``#`` starts a comment: ``C = 1.0`` in column
1 is data, and a Fortran comment line (``C`` or ``!`` and a blank in column 1)
is skipped with a warning. The title block is kept on ``reader.title``.

The names of ``$ALIAS`` (``probe = D103;``) stand for their node numbers in the
node pairs of conductors, ``GL(5, probe)``, and in entity references,
``T:probe``, of ``$NODES`` and ``$CONDUCTORS``; character strings are left
alone (``reader.aliases``).

Temperatures are stored in kelvin. An analysis file writes them in the unit of
its model -- degrees Celsius unless it sets the control constant ``TABS``, in a
``$CONTROL`` section or in an operations block -- and the reader stores the
written value plus ``TABS`` (273.15 by default, ``reader.tabs``).
``temperature_units`` gives that scale instead:

.. code-block:: python

   reader.parse_analysis_file("model.d")                           # TABS of the deck
   reader.parse_analysis_file("model.d", temperature_units="K")    # or "C", or an offset

With the default ``"auto"``, a deck that sets ``TABS`` more than once, for
instance in two ``IF`` branches of ``$EXECUTION``, raises: the reader does not
follow the branches, so pass the scale. An explicit scale wins over the deck's
``TABS``, with a warning when they differ.

A node or conductor expression that reads a node temperature,
``QI5 = 0.1 * T7``, is given that temperature in the model's unit, so it keeps
its meaning, and ``TABS`` and ``STEFAN`` are known in expressions with the
defaults of ESATAN-TMS when the file does not set them. As in ESATAN-TMS, the
temperature of a diffusion node given by an expression is an initial value,
computed once, while that of a boundary node is a formula.

Unit designators are converted as ESATAN-TMS converts them, to degrees Celsius:
on a literal (``72.5[K]``, ``-40.0[F]``, whose sign is part of the literal), on
the x and y values of an array (``CX(2, 4)[K, .]``), and the ``TEMP = unit``
option of ``$MODEL`` for the literal temperatures of ``$NODES``. The lookup
table of such an array holds its temperatures in kelvin, like the nodes; the
other arrays are registered as written. In a model whose ``$CONTROL`` resets
``TABS``, ESATAN-TMS still converts a designator to degrees Celsius and reads
the number in the model's unit (``300.0[K]`` is 26.85 K with ``TABS = 0``); the
reader does the same, with a warning, and reports as an error a ``TABS`` reset
that follows a designator, which ESATAN-TMS refuses. Under a scale that
``temperature_units`` or an operations block gives, a designated literal keeps
its own unit: ``300.0[K]`` is 300 K.

``$LOCALS`` are computed in order, each from literals and the locals defined
before it, and take their declared type (``$INTEGER``, ``$REAL``,
``$CHARACTER``), or the type of their value when they have none; their
arithmetic is that of the data blocks, below. A reference
in another block is replaced by the value, not by the text that defines it:
with ``L = 1.0 + 2.0`` the value of ``2.0 * L`` is 6.0. Character strings are
left alone, and an ``$INTEGER`` local can stand for a node number,
``GL(N1, 2)``.

Arithmetic follows ESATAN-TMS. An expression of literals only is computed in
real arithmetic, as its preprocessor does (``7 / 2`` is 3.5). One that reads a
constant follows Fortran 77: an ``$INTEGER`` constant is an integer and the
division of two integers truncates, so with ``NI = 5`` the value of
``NI / 2 * 1.0`` is 2.0. A constant's expression is computed so; in a node or
conductor expression the integer parts that read an ``$INTEGER`` constant are
folded into their value when the file is read (an info diagnostic,
``DECK_INTEGER_FOLDED``), since the formulas of the model compute in doubles.
An integer division of literals beside a name, ``K + 1 / 2``, is read the same
way, as compiled (``K + 0``), in every block; no ESATAN-TMS run has settled it
yet, and an info diagnostic (``DECK_LITERAL_INTEGER_DIVISION``) says so. A
definition may run over several lines. The arithmetic lives in
:mod:`pycanha.io.esatan.fortran`.

A constant given by an expression of others, ``K2 = K1 * 2.0``, is a number in
the model: it does not follow a ``K1`` changed later with ``set_parameter``.
ESATAN-TMS computes it again during the solution, and so do ``apply_initial=True``
and :func:`pycanha.io.esatan.run`. ``reader.derived_constants`` has those
constants with the names each reads, ``reader.computed_from("K1")`` the ones to
compute again after a change of ``K1``, in order, and
``reader.constant_by_expression("K2")`` the value of one with the constants of now.

The control constants of ``$CONTROL`` are kept on ``reader.control_constants``,
and those with a counterpart in pycanha's solvers on ``reader.solver_settings``
(``RELXCA``, ``NLOOP``, ``TIMEO``, ``TIMEND``, ``DTIMEI``, ``OUTINT``, ``TABS``
and ``STEFAN``, the last two with the defaults of ESATAN-TMS when the file does
not set them), for the caller to apply: none is applied to a solver. The others
get a warning. ESATAN-TMS's Stefan-Boltzmann constant, the file's or its
default 5.6686E-8, becomes the network's (``tmm.stefan_boltzmann``), so the
radiative conductors exchange as in the file; a model with radiative conductors
gets an info record when it differs from pycanha's default, and a warning when
an operations block assigns another, which is not applied.

Transients can be read two ways. By default the model's Crank-Nicolson keeps
pycanha's own iteration, which refreshes the temperature-dependent data before
every iteration (``formula_iterations = 0``). ``ESATANReader(tm,
solver="esatan")`` puts it on ESATAN-TMS's iteration instead
(``iteration_method = ESATAN``) with the refresh the file's ``METHOD`` asks for
(of ``$CONTROL``, or set to a number on its own line in ``$EXECUTION``):
ESATAN-TMS's default refreshes the data at the start of a step and before its
first two iterations (``formula_iterations = 2``), ``METHOD = 2`` before every
iteration (0). Either way the value is on ``reader.solver_settings``. The first
is pycanha's solution; the second takes ESATAN-TMS's iteration and refresh schedule.

When the ``$MODEL`` line names ``ACDFILE``, the analysis case definition file
beside the deck (``<MODEL>.acd``, an HDF5 file) is read for its static
radiative results, as ESATAN-TMS combines them with the deck: its radiative
conductors join those of ``$CONDUCTORS``, one of the same pair as a parallel
conductor, and its solar, albedo and planet fluxes replace the ``QS``, ``QA``
and ``QE`` of the nodes. ``reader.parse_acd(path)`` reads one on its own. A
file that holds more -- time-dependent results, deferred arrays, submodels,
another layout version -- is an error and nothing of it is used; a missing
file is a warning.

``$EVENTS``, ``$SUBROUTINES``, ``$INITIAL``, ``$EXECUTION``, ``$VARIABLES1``,
``$VARIABLES2`` and ``$OUTPUTS`` are translated to Python.
``emit_python_script=True`` writes the translation next to the source file:

.. code-block:: python

   reader.parse_analysis_file("model.d", emit_python_script=True)

A temperature a block sets is written there with the offset of the file to
kelvin, ``set_T(2000, -10.0 + 273.15)``, as the model holds it. One it reads is
written without it, ``(T5 - 273.15)``: give ``T5`` in kelvin.

``$INITIAL`` runs once, before the solution. ``parse_analysis_file(...,
apply_initial=True)`` applies it to the model when it is straight-line --
assignments to node entities, conductors and constants, ``CALL STATST`` and
``GENMOR`` only -- with Fortran's arithmetic, a real literal without a ``D``
exponent in single precision. It follows what ESATAN-TMS does: an entity whose
data-block value is an expression keeps it, since the expression is evaluated
again before the solution, while one given a literal takes the assignment;
``GL(1, 2) = v`` sets the first conductor of a parallel pair and
``GL(1, 2, 2) = v`` the second; a constant changed there reaches the formulas
that read it and the constants computed from it, whose expression also wins over
an assignment. A block with anything else is not applied at all, with a
warning. By default nothing of it is applied, as in earlier versions.

A file whose model holds submodels -- ``$MODEL`` ... ``$ENDMODEL`` inside the
main model, as in a model put together from the models of several partners -- is
read as one model, the way ESATAN-TMS joins them:

- the nodes, conductors, constants, arrays, local constants and aliases of every
  submodel go into the model; a name a submodel defines is written
  ``PATH__NAME`` (``PANEL__QP``, ``MID__LEAF__QX``; ``reader.submodel_names``),
  and a reference from another model by its concatenated name
  (``PANEL:QP``, ``C:MID:LEAF:12``, ``GL(PANEL:1, BOX:2)``) reaches it, with only
  as much of the concatenation as names one submodel;
- a supernode (``D1 = 'JOINT' = PANEL:3 + BOX:4, T = 0.0;``) is a node of the
  model that defines it; its constituents leave the model, their conductors are
  the supernode's, and a conductor between two constituents of one supernode is
  dropped, as in ESATAN-TMS (``reader.supernodes``);
- the nodes of each submodel go to a pycanha-core submodel of the same name
  (``tm.tmm.add_submodel``; lower case, a nested one named by its path,
  ``MID:LEAF`` -> ``mid__leaf``) with their numbers as written, so two
  submodels may both have a node 1: ``tm.tmm.nodes.get_T(1, submodel=panel)``, with
  ``panel = tm.tmm.submodel_id("panel")``, is node 1 of ``PANEL``. The main
  model's nodes stay in ROOT with their numbers. Entities and conductors of
  submodel nodes are written as pycanha-core writes them (``T:panel:3``,
  ``GL(panel:1, box:2)``), also in the translated operations blocks.
  ``reader.submodel_nodes`` gives where every node of a submodel went
  (``"PANEL:3"`` -> ``"panel:3"``). A model with nodes in submodels refuses the
  functions that answer with node numbers alone (``nodes.node_numbers()``,
  ``couplings.to_arrays()``); ``pycanha.tmm.keys`` names its nodes by key
  instead (number and submodel in one integer, the number itself for ROOT), and
  ``tm.tmm.flatten()`` or ``tm.tmm.flattened()`` gives a model with every node
  in ROOT for a tool that needs one;
- a submodel's ``$SUBROUTINES``, ``$INITIAL``, ``$VARIABLES1`` and
  ``$VARIABLES2`` come before the main model's, the innermost first, as
  ESATAN-TMS calls them; its ``$EXECUTION`` and ``$OUTPUTS`` are ignored, as
  ESATAN-TMS ignores them, and its ``$CONTROL`` constants are not applied (a
  warning);
- a submodel defined by ``$REPEAT name`` is a copy of that submodel; a
  ``TEMP = unit`` on a submodel's ``$MODEL`` line is the unit of its literal
  temperatures, and of those of its copies, whose own ``TEMP`` is not applied
  (a warning when it is another), as in ESATAN-TMS.

What ESATAN-TMS refuses is an error: a ``GV`` between submodels, a name of
another model used without its concatenation, a constituent of a supernode named
above the model that defines the supernode. A submodel written after the blocks
of the model that holds it, and a model copied from outside the file
(``$ELEMENT``, ``$EXTERNAL``, ``$VIRTUAL``), raise
:class:`~pycanha.io.esatan.errors.EsatanParseError`.

A TMM holds diffusive and boundary thermal nodes and GL, GR and one-way (``GF``)
conductors; a ``GF(u, d)`` carries ``GF (T_u - T_d)`` into node ``d`` only, and
parallel ones are added as for GL. The fluid-loop links ``M`` and ``GP``, fluid nodes
(``F``, ``J``, ``K``, ``R``, ``H``) with the conductors that reach them, a node
entity it has no place for and a definition it cannot read are dropped with an
error diagnostic each. When an operations block calls ``VFAC``, the view factors
(``GV``) become radiative conductors as ``VFAC`` makes them: every surface a grey
diffuse emitter and reflector of its node's ``A`` and ``EPS``, a view factor
given one way giving the other by reciprocity, the reflections included
(``GR(i, j) = A_i EPS_i B_ij`` with ``B = (I - F (1 - EPS))^-1 F EPS``). Without
the call they are dropped with an info record, since they then carry no heat in
ESATAN-TMS either. The incident fluxes ``QAI``, ``QEI`` and ``QSI``,
which do not enter the heat balance, and undefined values (``U``) get a
warning.

Node labels are kept on ``reader.node_labels``, by node number.

Inactive (``X``) nodes are kept aside, outside the network, as ESATAN-TMS leaves
them out of its solution: ``reader.inactive_nodes`` holds them with their
entities, ``reader.inactive_conductors`` the conductors that reach them. An
expression that reads an entity of an inactive node takes its value.

What the file expresses and the model does not hold is reported, never left
out silently: one :class:`~pycanha.io.diagnostics.Diagnostic` per construct,
with a stable code (``DECK_...``) and a severity -- ``error`` when the model
built differs from the one ESATAN-TMS would solve. ``parse_analysis_file``
returns them (they are also on ``reader.diagnostics``), writes them to a file
beside the log and logs one line that sums them up, at the level of the worst.
``ESATANReader(model, strict=True)`` raises on the first error instead:

.. code-block:: python

   diagnostics = reader.parse_analysis_file("model.d")
   print(diagnostics.summary())
   if "DECK_FORMULA_NOT_BUILT" in diagnostics.codes():
       ...

Every parsing method also accepts raw text, so one block can be reprocessed on
its own:

.. code-block:: python

   reader.parse_constants("$CONSTANTS\n$REAL\n  k = 0.5;\n")
   reader.parse_nodes("D1 = 'a', T = 20.0; D2 = 'b', T = 30.0;")
   reader.parse_conductors("GL(1,2) = k * 2;", conductor_type="GL")

The accessors named above expose what the last parse produced, with
``reader.block_texts``, holding the raw text of every block found, and
``reader.diagnostics``. A reader forgets what an earlier file left when it
parses the next one.

A node defined twice, a node without a temperature and a conductor to a node
that is not defined, which ESATAN-TMS refuses, are errors (the first
definition is kept, the node stays at 0 K, the conductor is dropped); a
constant defined again gets a warning and keeps its first value.


.. _esatan-deck-coverage:

Analysis-file construct coverage
--------------------------------

The table lists the constructs of an analysis file, what the reader does with
each and the code of the diagnostic that reports it. It is generated from
:mod:`pycanha.io.esatan.deck_coverage` when this page is built, and the test
suite reads a small deck for every row to check that the reader does what the
row says. The codes that have no construct of their own are described in
``deck_coverage.OTHER_CODES``; the test suite checks that every code the reader
can report is described in one place or the other.

``supported``
   Read with the meaning it has in ESATAN-TMS.

``lossy``
   Read, but part of it is dropped, and a diagnostic says so.

``dropped``
   Skipped with a diagnostic. The model loads without it.

``unsupported``
   Refused. The read stops with an error.

``ignored``
   Skipped, or read with another meaning, without a diagnostic. These rows are
   known gaps.

.. csv-table:: ESATAN-TMS analysis-file constructs
   :file: esatan-deck-coverage.csv
   :header-rows: 1
   :widths: 26 12 11 18 33
   :class: longtable
