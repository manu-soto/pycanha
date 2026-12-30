"""Save the results of a run to an HDF5 file and read them back.

A run leaves its results in two places. A transient solver writes a
``DataModel`` into ``tmm.thermal_data.models``, named after the solver unless
told otherwise; a TMD file read with ``read_tmd_transient`` lands there too. A
steady-state solver writes nothing there: its result is the temperature it
leaves on every node.

:func:`save_results` writes both to one HDF5 file, and :func:`load_results`
puts them back into a model. The file is plain HDF5, so it can also be read
without pycanha::

    /                         format = "pycanha-results", format_version = 1,
                              model_name, pycanha_version, pycanha_core_version
    /state/node_numbers       (n,)            int64
    /state/T                  (n,)            float64, K
    /models/<name>/node_numbers                   (n,)               int64
    /models/<name>                stefan_boltzmann (when the core has one)
    /models/<name>/<attr>/times                   (steps,)           float64, s
    /models/<name>/<attr>/values  T, C, QS ...    (steps, n)         kind = "dense"
    /models/<name>/<attr>/values  JAC             (steps, rows, cols) kind = "matrix"
    /models/<name>/<attr>/indptr, indices, data   KL, KR             kind = "sparse"

``<attr>`` is the :class:`~pycanha.tmm.DataModelAttribute` name. Each column of
a dense series is the node at the same position of ``node_numbers``. The
coupling histories are CSR matrices of ``shape`` (an attribute of their group)
that share one sparsity pattern, so ``indptr`` and ``indices`` are stored once
and ``data`` holds one row of values per step.

Two nodes of different submodels may share a number, so beside a
``node_numbers`` with nodes of submodels (in ``/state`` or in a model) the file
also has::

    node_submodels            (n,)            uint16, 0 for a node of no submodel
    submodel_names            (ids,)          str, the name of submodel id i at i

and ``format_version`` is 2, so that a pycanha that would read the numbers alone
refuses the file. A file without submodels has neither and stays version 1.
"""

# pyright: reportMissingTypeStubs=false

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import h5py
import numpy as np
import pycanha_core as pcc
from scipy.sparse import csr_matrix

from pycanha import log
from pycanha.tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

FORMAT_NAME: Final[str] = "pycanha-results"
#: The newest version read. A file is written as version 1 unless it has nodes of submodels.
FORMAT_VERSION: Final[int] = 2
_VERSION_WITHOUT_SUBMODELS: Final[int] = 1

_STATE_GROUP: Final[str] = "state"
_MODELS_GROUP: Final[str] = "models"
_DENSE: Final[str] = "dense"
_SPARSE: Final[str] = "sparse"
_MATRIX: Final[str] = "matrix"

# The constant flow_radiative applies to a data model's radiative couplings,
# carried by the data model itself from pycanha-core 0.25 on. Saved when the
# core has it, so the flows of a loaded run are those of the run; a core without
# it ignores it on reading.
_STEFAN_BOLTZMANN: Final[str] = "stefan_boltzmann"

# No node has this key: it is below the smallest node number.
_NO_NODE: Final[int] = np.iinfo(np.int64).min

_ATTRIBUTES: Final = pcc.tmm.DataModelAttribute.__members__
_SPARSE_ATTRIBUTES: Final[frozenset[str]] = frozenset({"KL", "KR"})
_MATRIX_ATTRIBUTES: Final[frozenset[str]] = frozenset({"JAC"})


def save_results(
    model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel,
    filepath: str | Path,
    *,
    models: Sequence[str] | None = None,
    state: bool = True,
    compression: str | int | None = None,
) -> list[str]:
    """Write the results held by ``model`` to the HDF5 file ``filepath``.

    Parameters
    ----------
    model
        A :class:`~pycanha.ThermalModel` or its TMM.
    filepath
        The file to write. An existing file is replaced.
    models
        Names of the data models in ``tmm.thermal_data.models`` to write. All
        of them by default; an empty sequence writes none.
    state
        Also write the temperature of every node: the result of a
        steady-state run, or the last step of a transient one.
    compression
        HDF5 filter for the result arrays, as h5py takes it (``"gzip"``,
        ``"lzf"`` or a gzip level 0-9). Uncompressed by default.

    Returns
    -------
    list[str]
        The names of the data models written.

    Raises
    ------
    KeyError
        If a name in ``models`` is not a data model of ``model``.
    ValueError
        If a data model name cannot be an HDF5 group name (empty, ``"."`` or
        containing ``"/"``).
    """
    tmm = tmm_of(model)
    store = tmm.thermal_data.models
    names = named_models(tmm, models)
    for name in names:
        _check_group_name(name)

    with h5py.File(Path(filepath), "w") as handle:
        handle.attrs["format"] = FORMAT_NAME
        handle.attrs["format_version"] = _VERSION_WITHOUT_SUBMODELS
        handle.attrs["model_name"] = tmm.name
        handle.attrs["pycanha_version"] = _package_version("pycanha")
        handle.attrs["pycanha_core_version"] = _package_version("pycanha-core")

        if state:
            _write_state(handle.create_group(_STATE_GROUP), tmm)

        models_group = handle.create_group(_MODELS_GROUP)
        for name in names:
            _write_data_model(
                models_group.create_group(name), name, store.get_model(name), compression
            )

    return names


def load_results(
    model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel,
    filepath: str | Path,
    *,
    models: Sequence[str] | None = None,
    state: bool = True,
    overwrite: bool = False,
) -> list[str]:
    """Read a file written by :func:`save_results` into ``model``.

    Each data model of the file is added to ``tmm.thermal_data.models`` under
    its own name. The model does not have to hold the same nodes as the one
    that was saved: a data model carries its own node numbers and submodels.
    The saved state is matched to the model by node number and submodel name.

    The names, the node numbers and the file are checked before anything is
    changed, so any of the errors below leaves ``model`` as it was.

    Parameters
    ----------
    model
        A :class:`~pycanha.ThermalModel` or its TMM.
    filepath
        A file written by :func:`save_results`.
    models
        Names of the data models to read. All of them by default; an empty
        sequence reads none.
    state
        Set the temperature of every node saved in the file, when the file has
        them. Every one of those nodes has to exist in ``model``.
    overwrite
        Replace a data model of the same name already in ``model``. Without
        it, a name clash is an error.

    Returns
    -------
    list[str]
        The names of the data models read.

    Raises
    ------
    KeyError
        If a name in ``models`` is not in the file.
    ValueError
        If the file is not a pycanha results file, or is of a newer format
        version; if a data model name is already taken and ``overwrite`` is
        false; or if ``state`` is true and a saved node is not in ``model``.
    """
    tmm = tmm_of(model)
    store = tmm.thermal_data.models

    with h5py.File(Path(filepath), "r") as handle:
        _check_format(handle, filepath)

        models_group: Any = handle[_MODELS_GROUP]
        available = list(models_group.keys())
        names = available if models is None else list(dict.fromkeys(models))

        missing = [name for name in names if name not in available]
        if missing:
            msg = f"No data model named {missing} in {filepath!s}; it has {available}"
            raise KeyError(msg)
        if not overwrite:
            taken = [name for name in names if store.has_model(name)]
            if taken:
                msg = (
                    f"The model already has data models named {taken}; "
                    "pass overwrite=True to replace them"
                )
                raise ValueError(msg)
        for name in names:
            _check_data_model_group(models_group[name], name)

        state_group: Any = handle[_STATE_GROUP] if state and _STATE_GROUP in handle else None
        saved_state = None if state_group is None else _read_state(state_group, tmm)

        started: list[str] = []
        try:
            for name in names:
                started.append(name)
                _read_data_model(models_group[name], store.add_model(name, pcc.tmm.DataModel()))
        except Exception:
            # A file that passes the checks above but cannot be read to the end
            # (truncated, or edited by hand) must not leave half a data model
            # behind. One it was replacing under ``overwrite`` is gone already.
            for name in started:
                store.remove_model(name)
            raise

        if saved_state is not None:
            node_keys.set_values(tmm, pcc.tmm.NodeAttribute.T, *saved_state)

    return names


# --------------------------------------------------------------------- writing


def _write_state(group: Any, tmm: pcc.tmm.ThermalMathematicalModel) -> None:
    numbers, submodels = node_keys.split_arrays(node_keys.keys(tmm))
    names = [""] * (int(submodels.max(initial=0)) + 1)
    for submodel in np.unique(submodels).tolist():
        names[submodel] = tmm.submodel_name(submodel)
    _write_nodes(group, numbers, submodels, names)
    # Every node in internal order, the order of the keys.
    group.create_dataset("T", data=np.asarray(tmm.nodes.get_values(pcc.tmm.NodeAttribute.T)))


def _write_nodes(
    group: Any, numbers: ArrayLike, submodels: ArrayLike, submodel_names: Sequence[str]
) -> None:
    """The nodes of ``group``: their numbers and, when one is of a submodel, their submodels."""
    group.create_dataset("node_numbers", data=np.asarray(numbers, dtype=np.int64))
    ids = np.asarray(submodels, dtype=np.uint16)
    if np.any(ids != node_keys.ROOT):
        group.create_dataset("node_submodels", data=ids)
        group.create_dataset("submodel_names", data=list(submodel_names), dtype=h5py.string_dtype())
        group.file.attrs["format_version"] = FORMAT_VERSION


def _write_data_model(
    group: Any, name: str, data_model: pcc.tmm.DataModel, compression: str | int | None
) -> None:
    _write_nodes(
        group, data_model.node_numbers, data_model.node_submodels, data_model.submodel_names
    )
    stefan_boltzmann = getattr(data_model, _STEFAN_BOLTZMANN, None)
    if stefan_boltzmann is not None:
        group.attrs[_STEFAN_BOLTZMANN] = float(stefan_boltzmann)

    for attribute in data_model.populated_attributes:
        attribute_group = group.create_group(attribute.name)
        if attribute.name in _SPARSE_ATTRIBUTES:
            _write_sparse(attribute_group, data_model.get_sparse_attribute(attribute), compression)
        elif attribute.name in _MATRIX_ATTRIBUTES:
            _write_matrix(attribute_group, data_model.get_matrix_attribute(attribute), compression)
        else:
            _write_dense(attribute_group, data_model.get_dense_attribute(attribute), compression)

    if data_model.constants.num_timesteps > 0:
        log.warning(
            f"Data model {name!r}: its ESATAN named constants are not written to the results file"
        )


def _write_dense(
    group: Any, series: pcc.tmm.DenseTimeSeries, compression: str | int | None
) -> None:
    group.attrs["kind"] = _DENSE
    group.create_dataset("times", data=np.asarray(series.times))
    group.create_dataset("values", data=np.asarray(series.values), compression=compression)


def _write_sparse(
    group: Any, series: pcc.tmm.SparseTimeSeries, compression: str | int | None
) -> None:
    first = csr_matrix(series.at(0))
    data = np.empty((series.num_timesteps, first.nnz), dtype=np.float64)
    for step in range(series.num_timesteps):
        data[step] = csr_matrix(series.at(step)).data

    group.attrs["kind"] = _SPARSE
    group.attrs["shape"] = np.array([series.rows, series.cols], dtype=np.int64)
    group.create_dataset("times", data=np.asarray(series.times))
    group.create_dataset("indptr", data=np.asarray(first.indptr, dtype=np.int64))
    group.create_dataset("indices", data=np.asarray(first.indices, dtype=np.int64))
    group.create_dataset("data", data=data, compression=compression)


def _write_matrix(
    group: Any, series: pcc.tmm.DenseMatrixTimeSeries, compression: str | int | None
) -> None:
    values = np.empty((series.num_timesteps, series.rows, series.cols), dtype=np.float64)
    for step in range(series.num_timesteps):
        values[step] = series.at(step)

    group.attrs["kind"] = _MATRIX
    group.create_dataset("times", data=np.asarray(series.times))
    group.create_dataset("values", data=values, compression=compression)


# --------------------------------------------------------------------- reading


def _read_nodes(group: Any) -> tuple[list[int], list[int], list[str]] | None:
    """The numbers, submodel ids and submodel names of ``group``; None without submodels."""
    if "node_submodels" not in group:
        return None
    numbers = np.asarray(group["node_numbers"], dtype=np.int64).tolist()
    submodels = np.asarray(group["node_submodels"], dtype=np.int64).tolist()
    names = [str(name) for name in group["submodel_names"].asstr()[()]]
    if len(submodels) != len(numbers) or max(submodels, default=0) >= len(names):
        msg = f"{group.name}: node_submodels and submodel_names do not fit node_numbers"
        raise ValueError(msg)
    return numbers, submodels, names


def _read_state(
    group: Any, tmm: pcc.tmm.ThermalMathematicalModel
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """The keys in ``tmm`` of the nodes saved, and their temperatures; refuses a node it lacks."""
    saved = _read_nodes(group)
    if saved is None:
        found = np.asarray(group["node_numbers"], dtype=np.int64)
        labels = found.astype(str).tolist()
    else:
        numbers, submodels, names = saved
        # By name: the model may have given its submodels other ids.
        labels = [
            str(n) if s == node_keys.ROOT else f"{names[s]}:{n}"
            for n, s in zip(numbers, submodels, strict=True)
        ]
        ids = [node_keys.ROOT, *(tmm.submodel_id(name) if name else None for name in names[1:])]
        found = np.array(
            [
                _NO_NODE if (s := ids[saved_id]) is None else node_keys.key(n, s)
                for n, saved_id in zip(numbers, submodels, strict=True)
            ],
            dtype=np.int64,
        )
    absent = np.flatnonzero(~np.isin(found, np.asarray(node_keys.keys(tmm), dtype=np.int64)))
    if absent.size:
        msg = (
            f"Nodes [{', '.join(labels[i] for i in absent)}] of the saved state are not in the "
            "model; pass state=False to read the data models alone"
        )
        raise ValueError(msg)
    temperatures = np.asarray(group["T"], dtype=np.float64)
    if temperatures.shape != found.shape:
        msg = f"{group.name}: {temperatures.size} temperatures for {found.size} nodes"
        raise ValueError(msg)
    return found, temperatures


def _read_data_model(group: Any, data_model: pcc.tmm.DataModel) -> None:
    nodes = _read_nodes(group)
    if nodes is None:
        data_model.node_numbers = [int(number) for number in group["node_numbers"]]
    else:
        data_model.set_node_numbers(*nodes)
    if _STEFAN_BOLTZMANN in group.attrs and hasattr(data_model, _STEFAN_BOLTZMANN):
        setattr(data_model, _STEFAN_BOLTZMANN, float(group.attrs[_STEFAN_BOLTZMANN]))

    for attribute_name in _attribute_names(group):
        attribute_group = group[attribute_name]
        attribute = _ATTRIBUTES[attribute_name]
        if attribute_name in _SPARSE_ATTRIBUTES:
            _read_sparse(attribute_group, data_model.get_sparse_attribute(attribute))
        elif attribute_name in _MATRIX_ATTRIBUTES:
            _read_matrix(attribute_group, data_model.get_matrix_attribute(attribute))
        else:
            _read_dense(attribute_group, data_model.get_dense_attribute(attribute))


def _read_dense(group: Any, series: pcc.tmm.DenseTimeSeries) -> None:
    values_dataset = group["values"]
    series.resize(*values_dataset.shape)
    # Straight into the series' own buffers: a result can be large, and a
    # temporary array would double the memory it takes to read it.
    group["times"].read_direct(series.times)
    values_dataset.read_direct(series.values)


def _read_sparse(group: Any, series: pcc.tmm.SparseTimeSeries) -> None:
    times = np.asarray(group["times"], dtype=np.float64)
    shape = tuple(int(size) for size in group.attrs["shape"])
    indptr = np.asarray(group["indptr"])
    indices = np.asarray(group["indices"])
    data_dataset = group["data"]

    series.reserve(times.size)
    for step, time in enumerate(times):
        values = np.asarray(data_dataset[step], dtype=np.float64)
        series.push_back(float(time), csr_matrix((values, indices, indptr), shape=shape))


def _read_matrix(group: Any, series: pcc.tmm.DenseMatrixTimeSeries) -> None:
    times = np.asarray(group["times"], dtype=np.float64)
    values_dataset = group["values"]

    series.reserve(times.size)
    for step, time in enumerate(times):
        series.push_back(float(time), np.asarray(values_dataset[step], dtype=np.float64))


# ---------------------------------------------------------------------- checks


def tmm_of(
    model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel,
) -> pcc.tmm.ThermalMathematicalModel:
    """The TMM of a model, or the TMM given."""
    if isinstance(model, pcc.tmm.ThermalModel):
        return model.tmm
    return model


def named_models(tmm: pcc.tmm.ThermalMathematicalModel, models: Sequence[str] | None) -> list[str]:
    """The data models named, every one of the model by default; refuses an unknown name."""
    store = tmm.thermal_data.models
    names = list(store.model_names) if models is None else list(dict.fromkeys(models))
    missing = [name for name in names if not store.has_model(name)]
    if missing:
        msg = f"No data model named {missing} in the model; it has {list(store.model_names)}"
        raise KeyError(msg)
    return names


def _check_group_name(name: str) -> None:
    if not name or name == "." or "/" in name:
        msg = f"Data model name {name!r} cannot be written: it must be non-empty, not '.', no '/'"
        raise ValueError(msg)


def _check_format(handle: Any, filepath: str | Path) -> None:
    file_format = handle.attrs.get("format")
    if file_format != FORMAT_NAME or _MODELS_GROUP not in handle:
        msg = f"{filepath!s} is not a pycanha results file"
        raise ValueError(msg)
    file_version = int(handle.attrs.get("format_version", 0))
    if file_version > FORMAT_VERSION:
        msg = (
            f"{filepath!s} is format version {file_version}; this pycanha reads up to "
            f"{FORMAT_VERSION}"
        )
        raise ValueError(msg)


def _check_data_model_group(group: Any, name: str) -> None:
    unknown = [
        attribute_name
        for attribute_name in _attribute_names(group)
        if attribute_name not in _ATTRIBUTES
    ]
    if unknown:
        msg = f"Data model {name!r} has attributes this pycanha does not know: {unknown}"
        raise ValueError(msg)
    _read_nodes(group)


def _attribute_names(group: Any) -> list[str]:
    return [key for key in group if isinstance(group[key], h5py.Group)]


def _package_version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "unknown"
