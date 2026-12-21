Saving and loading results (HDF5)
=================================

A run leaves its results in two places. A transient solver writes a data model
into ``model.tmm.thermal_data.models``, under the solver's output name. A
steady-state solver writes no data model:
its result is the temperature it leaves on every node.

:meth:`~pycanha.ThermalModel.save_results` writes both to one HDF5 file, and
:meth:`~pycanha.ThermalModel.load_results` puts them back into a model, so a
run can be post-processed, plotted or compared in another session without
solving it again.

.. important::

   In active development. The API is not stable. The file records its format
   version, and a pycanha that meets a newer version than it knows refuses the
   file instead of guessing.


Saving
------

.. code-block:: python

   solver.initialize()
   solver.solve()

   model.save_results("run.h5")

Every data model of the model is written, with every attribute that holds
data: the node attributes (``T``, ``C``, the heat loads...), the conductive
and radiative coupling histories (``KL``, ``KR``) and the Jacobian (``JAC``).
A solver stores only the temperatures unless its output settings ask for more
before the run; the coupling histories are what the flows between nodes are
computed from, so ask for them if the flows are wanted later.

The temperature of every node is written as well. That is the result of a
steady-state run, and the last step of a transient one.

Options:

``models=["hot_case"]``
   Write only these data models. An unknown name raises :class:`KeyError`.

``state=False``
   Leave the node temperatures out.

``compression="gzip"``
   Compress the result arrays (any filter h5py accepts: ``"gzip"``,
   ``"lzf"``, a gzip level 0-9). Off by default.

An existing file is replaced.


Loading
-------

.. code-block:: python

   model = pc.ThermalModel.from_esatan_tmd("model.TMD")   # or however it was built
   names = model.load_results("run.h5")      # the data models read

   data = model.tmm.thermal_data.models.get_model(names[0])
   data.T.times                      # [s]
   data.T.values                     # (n_steps, n_nodes) [K]
   data.flow_conductive(1000, 1001)  # needs KL in the file

Each data model is added under the name it was saved with. It carries its own
node numbers, so the model it is loaded into does not have to hold the same
nodes. The saved node temperatures are set on the nodes of the model, which do
have to exist.

Options:

``models=["hot_case"]``
   Read only these data models.

``state=False``
   Leave the node temperatures of the model as they are. Needed when the model
   lacks some of the saved nodes.

``overwrite=True``
   Replace a data model of the same name already in the model. Without it, a
   name clash raises :class:`ValueError`.

The names, the nodes and the file are checked before anything is changed, so
any of these errors leaves the model as it was.

The same pair is in :mod:`pycanha.io` as :func:`~pycanha.io.save_results` and
:func:`~pycanha.io.load_results`, taking the model (or its TMM) as the first
argument.


What is not saved
-----------------

* The model itself: nodes, couplings, parameters, formulas and geometry. The
  file holds results only; build the model again, from its source, to load
  them into.
* The ESATAN-TMS named constants of a data model read from a TMD file
  (``data.constants``). Saving such a model logs a warning.


File layout
-----------

The file is plain HDF5 and can be read without pycanha, with h5py or any HDF5
tool:

.. code-block:: text

   /                                  format = "pycanha-results"
                                      format_version = 1, or 2 with nodes of submodels
                                      model_name, pycanha_version, pycanha_core_version
   /state/node_numbers                (n,)                 int64
   /state/node_submodels              (n,)                 uint16    (only with submodels)
   /state/submodel_names              (ids,)               str       (only with submodels)
   /state/T                           (n,)                 float64   [K]
   /models/<name>                     stefan_boltzmann     (when the core keeps one per data model)
   /models/<name>/node_numbers        (n,)                 int64
   /models/<name>/node_submodels      (n,)                 uint16    (only with submodels)
   /models/<name>/submodel_names      (ids,)               str       (only with submodels)
   /models/<name>/<attr>/times        (steps,)             float64   [s]

   dense   <attr> = T, C, QS, QA, QE, QI, QR, A, APH, EPS, FX, FY, FZ   kind = "dense"
   /models/<name>/<attr>/values       (steps, n)           float64

   sparse  <attr> = KL, KR                                             kind = "sparse"
   /models/<name>/<attr>/indptr       (rows + 1,)          int64
   /models/<name>/<attr>/indices      (nnz,)               int64
   /models/<name>/<attr>/data         (steps, nnz)         float64
                                      shape = (rows, cols)

   matrix  <attr> = JAC                                                kind = "matrix"
   /models/<name>/<attr>/values       (steps, rows, cols)  float64

Column ``j`` of a dense series, and row and column ``j`` of a coupling matrix,
belong to the node ``node_numbers[j]`` of the same data model. When the run has
nodes in submodels, whose numbers may repeat, that node is of the submodel
``submodel_names[node_submodels[j]]`` (id 0: no submodel); such a file is
version 2, which a pycanha that reads the numbers alone refuses. The saved
temperatures go back to the nodes of the same number and submodel name. The coupling
matrices of one history share their sparsity pattern, so ``indptr`` and
``indices`` are stored once and each row of ``data`` is one step:

.. code-block:: python

   import h5py
   from scipy.sparse import csr_matrix

   with h5py.File("run.h5") as f:
       kl = f["models/hot_case/KL"]
       first = csr_matrix(
           (kl["data"][0], kl["indices"][:], kl["indptr"][:]),
           shape=tuple(kl.attrs["shape"]),
       )
