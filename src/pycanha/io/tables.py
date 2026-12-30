"""Write a model and its results to CSV files, for a spreadsheet or another program."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

from pycanha import log
from pycanha.tmm import keys as node_keys

from .results import named_models, tmm_of

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import NDArray

__all__ = ["ZERO_CELSIUS", "save_csv", "with_unit"]

ZERO_CELSIUS = 273.15
#: The unit of each entity in the name of a column or of a file.
_UNITS = {
    "T": "K",
    "C": "J_per_K",
    "A": "m2",
    "GL": "W_per_K",
    "GR": "m2",
    "GF": "W_per_K",
    **dict.fromkeys(("QS", "QA", "QE", "QI", "QR"), "W"),
    **dict.fromkeys(("FX", "FY", "FZ"), "m"),
}
#: What the name of a file cannot have on some system.
_NOT_IN_FILE_NAMES = frozenset('<>:"/\\|?*')


def save_csv(
    model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel,
    directory: str | Path,
    *,
    models: Sequence[str] | None = None,
    network: bool = True,
    celsius: bool = False,
) -> list[Path]:
    """Write the network and the results of ``model`` as CSV files in ``directory``.

    * ``nodes.csv``: a row per node with its type, its temperature and the other
      values it holds now;
    * ``GL.csv``, ``GR.csv`` and ``GF.csv``, the last one for the one-way couplings
      of a pycanha-core that has them: a row per coupling, with its two nodes and its
      value;
    * ``<name>_T_K.csv``, ``<name>_QI_W.csv``...: for each data model and each
      nodal attribute it stores, a row per time and a column per node.

    A node is written ``12``, or ``panel:12`` when it is of the submodel ``panel``.
    The names of the columns and files say the units, and the values have ten
    significant digits. The histories of the couplings are only in the file of
    :func:`~pycanha.io.save_results`.

    Parameters
    ----------
    model
        A :class:`~pycanha.ThermalModel` or its TMM.
    directory
        The folder for the files, created if needed. Files of the same names are
        replaced.
    models
        Names of the data models in ``tmm.thermal_data.models`` to write. All of
        them by default; an empty sequence writes none.
    network
        Also write the nodes and the couplings.
    celsius
        Write the temperatures in Celsius: ``T_C`` in place of ``T_K``.

    Returns
    -------
    list[Path]
        The files written.

    Raises
    ------
    KeyError
        If a name in ``models`` is not a data model of ``model``.
    ValueError
        If the name of a data model cannot be part of the name of a file.
    """
    tmm = tmm_of(model)
    names = named_models(tmm, models)
    for name in names:
        check_file_name(name)
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)

    written = _write_network(tmm, folder, celsius=celsius) if network else []
    for name in names:
        data = tmm.thermal_data.models.get_model(name)
        heading = ["time_s", *node_keys.column_labels(data)]
        for attribute, times, values in dense_series(name, data):
            path = folder / f"{name}_{with_unit(attribute, celsius=celsius)}.csv"
            shown = values - ZERO_CELSIUS if celsius and attribute == "T" else values
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle, lineterminator="\n").writerow(heading)
                np.savetxt(handle, np.column_stack([times, shown]), fmt="%.10g", delimiter=",")
            written.append(path)
    return written


def with_unit(entity: str, *, celsius: bool = False) -> str:
    """The name of a column of an entity: ``"QI_W"``, ``"T_K"``, or ``"EPS"`` without a unit."""
    unit = "C" if celsius and entity == "T" else _UNITS.get(entity)
    return entity if unit is None else f"{entity}_{unit}"


def check_file_name(name: str) -> None:
    """Refuse the name of a data model that a file cannot have."""
    if not name or _NOT_IN_FILE_NAMES & set(name):
        msg = f"Data model name {name!r} cannot be part of the name of a file"
        raise ValueError(msg)


def dense_series(
    name: str, data: pcc.tmm.DataModel
) -> list[tuple[str, NDArray[np.float64], NDArray[np.float64]]]:
    """The name, the times and the values (time, node) of each nodal attribute stored.

    Warns of times that go back: the solver makes room for every time before it starts,
    and leaves zeros after the last one it solved when it is interrupted.
    """
    found = []
    for attribute in data.populated_attributes:
        if attribute.name not in pcc.tmm.NodeAttribute.__members__:
            continue  # The histories of the couplings and of the Jacobian.
        series = data.get_dense_attribute(attribute)
        found.append((attribute.name, np.asarray(series.times), np.asarray(series.values)))
    if any(np.any(np.diff(times) < 0.0) for _, times, _ in found):
        log.warning(f"Data model {name!r}: its times go back; was its run interrupted?")
    return found


def _write_network(tmm: Any, folder: Path, *, celsius: bool) -> list[Path]:
    keys = node_keys.keys(tmm)
    labels = {key: node_keys.label(tmm, key) for key in keys}
    kinds = pcc.tmm.NodeType
    diffusive = int(tmm.nodes.num_diff_nodes)  # Every one of them before the boundary nodes.
    types = [(kinds.DIFFUSIVE if i < diffusive else kinds.BOUNDARY).name for i in range(len(keys))]
    attributes = pcc.tmm.NodeAttribute.__members__
    values = {name: np.asarray(tmm.nodes.get_values(one)) for name, one in attributes.items()}
    if celsius:
        values["T"] = values["T"] - ZERO_CELSIUS
    columns = [with_unit(name, celsius=celsius) for name in values]
    written = [folder / "nodes.csv"]
    _write_rows(
        written[0],
        ["node", "type", *columns],
        zip(labels.values(), types, *values.values(), strict=True),
    )

    couplings = {"GL": tmm.conductive_couplings, "GR": tmm.radiative_couplings}
    ends = {name: node_keys.coupling_keys(store) for name, store in couplings.items()}
    if hasattr(tmm, "one_way_couplings"):  # Not every pycanha-core has them.
        ends["GF"] = node_keys.one_way_couplings(tmm)
    for name, (first, second, value) in ends.items():
        written.append(folder / f"{name}.csv")
        nodes = ([labels[key] for key in np.asarray(end).tolist()] for end in (first, second))
        _write_rows(
            written[-1], ["node_1", "node_2", with_unit(name)], zip(*nodes, value, strict=True)
        )
    return written


def _write_rows(path: Path, heading: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(heading)
        writer.writerows(
            [cell if isinstance(cell, str) else f"{cell:.10g}" for cell in row] for row in rows
        )
