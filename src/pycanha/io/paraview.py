"""Write the geometry of a model with its results for ParaView.

The files are VTKHDF, the HDF5 format of VTK: the geometry is written once, and the
values of every time go with it in the same file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import h5py
import numpy as np
import pycanha_core as pcc

from pycanha import log
from pycanha.tmm import keys as node_keys

from .results import named_models
from .tables import check_file_name, dense_series, with_unit

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["save_paraview"]

#: The version of the format, the first one with times.
_VERSION: Final = (2, 0)
#: What the mesh has for a face without a node.
_NO_NODE: Final = -1
#: The groups of cells of a VTK surface, in the order its offsets have; only the third is used.
_CELLS: Final = ("Vertices", "Lines", "Polygons", "Strips")


def save_paraview(
    model: pcc.tmm.ThermalModel,
    directory: str | Path,
    *,
    models: Sequence[str] | None = None,
    state: bool = True,
) -> list[Path]:
    """Write the geometry of ``model`` and its results as files that ParaView opens.

    ``state.vtkhdf`` has the values the nodes hold now, and ``<name>.vtkhdf`` those of
    a data model, with all its times. Each triangle of the mesh carries, for its two
    sides, the number of its node and the values of that node: ``node_side1``,
    ``node_side2``, ``T_K_side1``, ``T_K_side2``, ``QI_W_side1``... Side 1 is the one
    the normal of the surface points to. A side without a node, or whose node has no
    values, is not a number there. The nodes without geometry, and those of
    submodels, which the geometry cannot name, are not in the files.

    ParaView reads them from version 5.12 on. The values are in single precision:
    for the numbers themselves, use :func:`~pycanha.io.save_results` or
    :func:`~pycanha.io.save_csv`.

    Parameters
    ----------
    model
        A :class:`~pycanha.ThermalModel` with geometry.
    directory
        The folder for the files, created if needed. Files of the same names are
        replaced.
    models
        Names of the data models in ``tmm.thermal_data.models`` to write. All of
        them by default; an empty sequence writes none.
    state
        Also write the values the nodes hold now.

    Returns
    -------
    list[Path]
        The files written.

    Raises
    ------
    KeyError
        If a name in ``models`` is not a data model of ``model``.
    ValueError
        If the model has no geometry, or the name of a data model cannot be that of a
        file or is ``"state"`` when the state is written too.
    """
    names = named_models(model.tmm, models)
    for name in names:
        check_file_name(name)
    if state and "state" in names:
        msg = "The data model 'state' has the name of the file of the state; pass state=False"
        raise ValueError(msg)
    mesh = model.gmm.mesh
    if len(mesh.triangles) == 0:
        msg = "The model has no geometry to write"
        raise ValueError(msg)
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)

    written = []
    if state:
        nodes = model.tmm.nodes
        values = {
            name: np.asarray(nodes.get_values(attribute)).reshape(1, -1)
            for name, attribute in pcc.tmm.NodeAttribute.__members__.items()
        }
        listed = node_keys.keys(nodes)
        keys = np.fromiter(listed, np.int64, len(listed))
        written.append(folder / "state.vtkhdf")
        _write(written[-1], mesh, keys, values, None)
    for name in names:
        data = model.tmm.thermal_data.models.get_model(name)
        series = dense_series(name, data)
        if not series:
            log.warning(f"Data model {name!r} has no values of nodes: no ParaView file written")
            continue
        times = series[0][1]
        values = {one: array for one, at, array in series if np.array_equal(at, times)}
        if len(values) < len(series):
            left = [one for one, _, _ in series if one not in values]
            log.warning(f"Data model {name!r}: {left} have other times; not in the ParaView file")
        written.append(folder / f"{name}.vtkhdf")
        _write(written[-1], mesh, node_keys.columns(data), values, times)
    return written


def _write(
    path: Path,
    mesh: Any,
    keys: NDArray[np.int64],
    values: dict[str, NDArray[np.float64]],
    times: NDArray[np.float64] | None,
) -> None:
    """Write a file; ``values`` are (time, node) arrays whose columns are ``keys``."""
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    points = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.face_ids, dtype=np.int64)
    face_nodes = np.asarray(mesh.node_numbers, dtype=np.int64)
    # The two faces of a pair are together, side 1 first; the triangles name that of side 1.
    sides = {"side1": faces, "side2": faces ^ 1}
    steps = 1 if times is None else len(times)

    with h5py.File(path, "w") as handle:
        root = handle.create_group("VTKHDF")
        root.attrs["Version"] = np.array(_VERSION, dtype=np.int64)
        root.attrs.create("Type", b"PolyData", dtype=h5py.string_dtype("ascii", 8))
        root["NumberOfPoints"] = np.array([len(points)], dtype=np.int64)
        root["Points"] = points
        for name in _CELLS:
            _write_cells(root.create_group(name), triangles if name == "Polygons" else None)

        cells: Any = root.create_group("CellData")
        offsets = {}
        for side, face in sides.items():
            nodes = face_nodes[face]
            cells[f"node_{side}"] = nodes
            offsets[f"node_{side}"] = np.zeros(steps, dtype=np.int64)
            column, found = _positions(nodes, keys)
            found &= nodes != _NO_NODE
            for attribute, array in values.items():
                name = f"{with_unit(attribute)}_{side}"
                data = cells.create_dataset(
                    name,
                    shape=(steps * len(nodes),),
                    dtype=np.float32,
                    chunks=(len(nodes),),
                    compression="gzip",
                    compression_opts=1,
                )
                for step in range(steps):
                    row = np.full(len(nodes), np.nan, dtype=np.float32)
                    row[found] = array[step, column[found]]
                    data[step * len(nodes) : (step + 1) * len(nodes)] = row
                offsets[name] = np.arange(steps, dtype=np.int64) * len(nodes)
        if times is not None:
            _write_steps(root.create_group("Steps"), times, offsets)


def _write_cells(group: Any, triangles: NDArray[np.int64] | None) -> None:
    """One of the groups of cells of a surface, empty without ``triangles``."""
    count = 0 if triangles is None else len(triangles)
    group["NumberOfCells"] = np.array([count], dtype=np.int64)
    group["NumberOfConnectivityIds"] = np.array([3 * count], dtype=np.int64)
    group["Offsets"] = 3 * np.arange(count + 1, dtype=np.int64)
    group["Connectivity"] = np.empty(0, np.int64) if triangles is None else triangles.ravel()


def _write_steps(
    group: Any, times: NDArray[np.float64], offsets: dict[str, NDArray[np.int64]]
) -> None:
    """The times, all of them with the same geometry, and where the values of each start."""
    steps = len(times)
    group.attrs["NSteps"] = steps
    group["Values"] = times
    group["NumberOfParts"] = np.ones(steps, dtype=np.int64)
    for name in ("PartOffsets", "PointOffsets"):
        group[name] = np.zeros(steps, dtype=np.int64)
    for name in ("CellOffsets", "ConnectivityIdOffsets"):
        group[name] = np.zeros((steps, len(_CELLS)), dtype=np.int64)
    starts = group.create_group("CellDataOffsets")
    for name, start in offsets.items():
        starts[name] = start


def _positions(
    wanted: NDArray[np.int64], keys: NDArray[np.int64]
) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    """The position in ``keys`` of each of ``wanted``, and which of them are there."""
    if not len(keys):
        return np.zeros(len(wanted), dtype=np.intp), np.zeros(len(wanted), dtype=np.bool_)
    order = np.argsort(keys)
    place = order[np.minimum(np.searchsorted(keys, wanted, sorter=order), len(keys) - 1)]
    return place, keys[place] == wanted
