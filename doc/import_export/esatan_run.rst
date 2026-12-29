Solving an ESATAN-TMS analysis file
===================================

:func:`pycanha.io.esatan.run` takes a ``.d`` file to its results. It reads the
model, runs the operations blocks of the file around pycanha's solvers as
ESATAN-TMS runs them, and saves every solution:

.. code-block:: python

   from pycanha.io.esatan import run

   result = run("heated_plate.d")
   print(result)

.. code-block:: text

   Run ESATAN analysis file heated_plate.d -- no issues
     steady: 1 output time, 0 s
     transient: 13 output times, 0 to 12000 s
     results in heated_plate_pycanha

No ESATAN-TMS installation is needed.

.. important::

   This function is in active development. Compare a first run of your model
   with results you trust before you rely on it.


The results
-----------

``result.solutions`` holds one :class:`~pycanha_core.tmm.DataModel` per
solution of the file, with a row per output time and temperatures in kelvin.
A second transient that starts its time again is ``"transient_2"``:

.. code-block:: python

   transient = result.solutions["transient"]
   transient.T.times   # s
   transient.T.values  # K, a row per output time and a column per node
   transient.QR.values  # W, the heaters

The same results are in the folder ``heated_plate_pycanha``, beside the file,
or in the one given as the second argument:

``heated_plate.h5``
   Every solution, and the temperatures at the end of the run.
   :func:`~pycanha.io.load_results` reads it; see :doc:`results_hdf5`.

``heated_plate_transient_T.csv``
   A row per output time and a column per node, one file per solution.
   Temperatures are in the scale of the model, degrees Celsius unless it sets
   ``TABS``, as ESATAN-TMS prints them.

``heated_plate_diagnostics.txt``
   Everything the run had to say about the file.

``heated_plate_listing.out`` and the files the model writes
   The reports of ``$OUTPUTS`` (``PRNDTB``...) go to the listing. ``PRNCSV``,
   ``DMPTMD`` and ``SAVET`` write the files the model names.

A new run in the same folder replaces the results of the one before. The files
the model named itself stay, because it may read one, and a note lists them.

``entities`` chooses the nodal entities saved and ``csv`` those also written as
tables:

.. code-block:: python

   run("heated_plate.d", "results", entities=("T", "QR", "QI"), csv=("T", "QR"))


What is not supported
---------------------

The whole file is checked before anything is solved. If it asks for something
pycanha does not do, or has a mistake that shows without running it, nothing is
solved and :class:`~pycanha.io.esatan.DeckNotSupportedError` lists all of it,
each with its place:

.. code-block:: text

   heated_plate.d was not solved: pycanha cannot run all it asks for.

   What pycanha does not do yet:
     [DECK_FLUID_CONDUCTOR] GP(1, 9): fluid networks are not supported
         data blocks
     [SLFWBK] SLFWBK: this transient solution is not run by pycanha yet (SLCRNC is)
         $EXECUTION line 3: CALL SLFWBK

   If the results can do without those statements, leave them out with
     allow=('DECK_FLUID_CONDUCTOR', 'SLFWBK')

``error.problems`` holds the same list. Lines count from the keyword of the
block. The names in brackets go in ``allow``, to solve the file without those
statements:

.. code-block:: python

   run("heated_plate.d", allow=("DECK_FLUID_CONDUCTOR",))

Leaving something out can change the results: whether it matters is for the
person who knows the model to say. A specification such as ``SAVE`` or
``COMMON`` takes its whole block with it.

Some of the list has no name in brackets, and the file has to be changed: its
mistakes, such as a variable that nothing gives a value, and an array or an
``INTEGER`` constant that a block changes and an expression of ``$NODES`` or
``$CONDUCTORS`` reads, which would not follow the change here.

What is supported, in short:

* the data blocks as in :ref:`esatan-deck-coverage`, submodels included;
* ``SOLVFM`` for the steady state and ``SLCRNC`` with a constant time step for
  transients, whose outputs without ``OUTINT`` are those of the start and the
  end;
* ``$INITIAL``, ``$EXECUTION``, ``$VARIABLES1``, ``$VARIABLES2``, ``$OUTPUTS``
  and the MORTRAN routines of ``$SUBROUTINES``;
* the library routines that pycanha implements, in
  ``pycanha.io.esatan.ops.default_library()``.

Fluid networks, ``$EVENTS``, routines in Fortran and the other transient
solutions are not. In the operations blocks of a submodel, neither are the
library routines that choose nodes by a text or by ``CURRENT``, node
identifiers (``D2``), node offsets (``T2(1)``) and conductors between nodes
given by variables: only the blocks of the main model can use them.

``PRINT`` and ``WRITE`` are left out with a warning: their texts and files are
not written.

A routine of ``$SUBROUTINES`` can use the elements of an array of the model when
it is passed one of them, as in ``CALL MINE(TAB(1, 1))``. Of an array passed by
its name alone, ``CALL MINE(TAB)``, ESATAN-TMS gives the routine only a
reference, good for passing on to a library routine; reading its elements is
refused.

A few things depend on values and only show when the run reaches them, such as
a node whose status changes within a time step. The run stops there with an
error, and what it had solved until then is saved.


Expressions in the data blocks
------------------------------

An entity that ``$NODES`` or ``$CONDUCTORS`` gives by an expression, as in
``QI = QLOAD * 2.0`` or ``GL(1, 2) = K1 * T1``, is evaluated when ESATAN-TMS
does it: at the end of each ``$VARIABLES1`` of the model that defines it, or
where that block says ``GENMOR``, and nowhere else. If the block does not come to
its ``GENMOR``, in an ``IF`` for example, the entity keeps its value. So

* the expression replaces a value that the same ``$VARIABLES1`` assigned to the
  entity. To change it, change the constants the expression reads, or assign it
  after ``GENMOR``;
* the statements of ``$VARIABLES1`` and the heaters, which are evaluated before
  them, read the value of the evaluation before, be it of an earlier solution;
* the blocks of a submodel, with its expressions, run before those of the model
  that holds it, which has the last word;
* of parallel conductors that two models define between the same nodes, each is
  evaluated with its model. pycanha holds their sum: if two of them are
  expressions, and ``$VARIABLES1`` changes what they read or says ``GENMOR``, the
  file is refused;
* a heater cannot give its power to a node whose ``QI`` (``QR``) is an
  expression, for the power would be lost. It is refused.

The temperature of a node that is not a boundary node is an initial value: its
expression is evaluated once, when the first solution starts, with what
``$INITIAL`` and the first ``$VARIABLES1`` of its own model and of the submodels
in it have changed. A temperature assigned before stays. While ``STATST`` has made the node a boundary, its temperature is
the expression, as that of any boundary node; and the expression of a boundary
node that ``STATST`` has made diffusive rests until it is a boundary again.

A constant that ``$CONSTANTS`` computes from others, ``K2 = K1 * 2.0``, is
computed again in the same place, so it follows a ``K1`` that the blocks change,
and a value they give to ``K2`` itself lasts until then. One thing is not as in
ESATAN-TMS: there such a constant is 0 until the first ``$VARIABLES1`` has run,
also in ``$INITIAL`` and in an initial temperature that reads it, and here it has
its value from the start. What pycanha cannot follow is refused by name:

* a control constant given by an expression, ``DTIMEI = K1 * 0.5``, if the blocks
  change it or what it reads;
* a constant computed from a control constant that the blocks or the solution
  change, such as ``TIMEN``;
* one computed from an ``$INTEGER`` constant that the blocks change, if it is
  folded into an expression of the data blocks.

Expressions are evaluated in the order of the file, so one that reads an entity
given by a later expression reads, in ESATAN-TMS, what the evaluation before
gave. ``iteration="esatan"`` does the same; the converged steps of the default
use the present value.


Heaters
-------

``HEATER_DEFINE``, ``HEATER_QR_DEFINE``, ``HEATER_RESET`` and ``HEATER_STATUS``
work as in ESATAN-TMS, which has some rules that are easy to miss:

* defining a heater again gives it the initial state of the new call. Its totals
  go on: only ``HEATER_RESET`` sets them to zero;
* after ``SOLVFM`` every heater is on, whatever its initial state, for as long as
  its sensor stays between its two temperatures. Define it again before the
  transient to start from another state;
* the duty cycle is the time on over the length of all the time steps, also when
  ``TIMEO`` is set back between two solutions.

A heater measures and heats nodes of the main model only; one on the nodes of a
submodel is refused. ``$VARIABLES1`` can define a heater, or define it again, but
only in the first call of a time step (``LOOPCT = 0``) if its load array is new to
it. Within the iterations of a step or of ``SOLVFM`` the run stops there with an
error.


Differences from ESATAN-TMS
---------------------------

* Each time step is solved to convergence. ESATAN-TMS iterates node by node
  until the change of an iteration is below ``RELXCA``, and refreshes the data
  that depend on temperatures only in the first two iterations unless
  ``METHOD = 2``. pycanha gives the temperatures ESATAN-TMS approaches with a
  small ``RELXCA`` and ``METHOD = 2``; ``iteration="esatan"`` iterates as
  ESATAN-TMS does. Where an iteration stops is not the same to the last one: with
  a large ``RELXCA`` the results of that mode can differ by some times its value.
* The power of a proportional heater, or of one whose load is a table of its
  node's temperature, stays in ESATAN-TMS that of the second iteration, so it
  depends on how the step is iterated. The transients of a model with such a
  heater, or whose blocks define heaters during the solution, are always
  iterated as ESATAN-TMS does, with a note (``OPS_HEATER_ITERATION``). Not with
  ``DAMPT``: the power is then that of the converged step, with a warning
  (``OPS_DAMPT_HEATER``).
* A literal of another type than a routine takes, ``20.0`` where it takes
  ``20.0D0``, is refused: ESATAN-TMS reads practically zero there, which is
  hardly what the file means. ``argument_mismatch="convert"`` takes the value as
  written, with a warning.
* A solution that does not converge within ``NLOOP`` gets a warning
  (``OPS_NOT_CONVERGED``), and the run goes on, as in ESATAN-TMS.
