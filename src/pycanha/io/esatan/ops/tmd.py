"""Thermal model data dumps: ``DMPTMD``.

``DMPTMD(ZLABEL, ENTS, CNAME, FNAME)`` writes the state of the model to a TMD
file (HDF5) in the :class:`~.output.Output` directory, with the groups,
datasets and attributes of the TMD files ESATAN-TMS writes, so that the
readers of TMD files (pycanha's among them) take it:

* ``ENTS`` names ``NODES``, ``CONDUCTORS`` and ``CONSTANTS`` (blank: all
  three); ``NODES(T, QI)`` and ``CONDUCTORS(GL)`` keep only the entities
  listed.  ``NODES`` writes the nodes of group ``ZLABEL`` with sixteen real
  attributes (temperature in the deck's units, capacitance, heat sources,
  area, absorptivity, emissivity, incident fluxes, coordinates), their type
  and label; ``CONDUCTORS`` the GL and GR conductors whose two nodes are in
  the group; ``CONSTANTS`` the user constants and the control constants.
* The file is ``<FNAME>.TMD``, or ``<model name>.TMD`` for a blank
  ``FNAME``.  A later call with the same ``FNAME`` adds a time to the file
  when ``TIMEN`` has grown since the last one, and otherwise starts the next
  solution's file, ``<FNAME>.TMD2``, ``.TMD3``...  The entities must stay the
  same within a file.
* A submodel is listed after the model, as a part of it; pycanha's submodels
  hold no others (``MID:LEAF`` of a deck is one of them, under its own name).

pycanha holds no incident fluxes (``QAI``, ``QEI``, ``QSI``): they are
written as 0.  A control constant the run never set is written with
its documented default (:data:`~.entities.CONTROL_DEFAULTS`), or as unset
(NaN, 2147483647, blank) when it has none; what only an ESATAN solver computes
(``ENBALA``, ``CSGMIN``...) stays at that value.  User nodal entities are
not written.  The attribute ``ESATAN_version`` holds ``pycanha``.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from pycanha.tmm import keys as node_keys

from . import utilities
from .entities import CONTROL_DEFAULTS
from .errors import OpsRuntimeError, OpsUnsupportedError
from .fluxes import DEFAULT_STEFAN, DEFAULT_TABS, control_value
from .ftypes import FType
from .groups import group_nodes
from .library import Param, Routine
from .model import Network, NodeStatus
from .network import conductors_between
from .nodes import node_table
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from .library import CallContext
    from .model import ModelView
    from .output import Output
    from .storage import CName, FArray

__all__ = ["ROUTINES"]

#: The real node attributes of a TMD file, in their order, by ESATAN entity.
REAL_ATTRIBUTES = (
    ("T", "Temperature"),
    ("C", "Capacitance"),
    ("QA", "Total_Albedo_Heat_Source"),
    ("QE", "Total_Earth_Heat_Source"),
    ("QI", "Total_Internal_Heat_Source"),
    ("QR", "Total_Rest_Heat_Source"),
    ("QS", "Total_Solar_Heat_Source"),
    ("A", "Area"),
    ("ALP", "Solar_Absorptivity"),
    ("EPS", "Infra-Red_Emissivity"),
    ("QAI", "Incident_Albedo_Heat_Source"),
    ("QEI", "Incident_Earth_Heat_Source"),
    ("QSI", "Incident_Solar_Heat_Source"),
    ("FX", "X_Coordinate"),
    ("FY", "Y_Coordinate"),
    ("FZ", "Z_Coordinate"),
)
_NOT_HELD = frozenset({"QAI", "QEI", "QSI"})
#: The control constants a TMD file lists, by type.
REAL_CONTROLS = (
    *("ARITH", "CSGMIN", "DAMPM", "DAMPT", "DTCOUR", "DTIMEI", "DTIMEU", "DTIMIF", "DTIMUT"),
    *("DTINP", "DTIST", "DTMAX", "DTMIN", "DTPINP", "DTPIST", "DTPMAX", "DTROCA", "DTROCC"),
    *("ENBALA", "ENBALR", "ENBNDM", "FCSGMN", "FRLXCA", "FRLXCC", "GRAVX", "GRAVY", "GRAVZ"),
    *("INBALA", "INBALR", "INBNDM", "MINDP", "MINFLO", "OUTINT", "PABS", "PPOWER", "RELXCA"),
    *("RELXCC", "RELXMA", "RELXMB", "RELXMC", "RLCOUR", "STEFAN", "TABS", "TIMEM", "TIMEN"),
    *("TIMEND", "TIMENT", "TIMEO", "TIMEOT"),
)
INTEGER_CONTROLS = (
    *("FLLPCT", "FNCSGM", "FSTEPS", "LENGTH", "LOOPCT", "METHOD", "MLEVEL", "MODEL", "MSHORT"),
    *("NCSGMN", "NDTROC", "NFRLXC", "NLOOP", "NLOOPH", "NLOOPT", "NRLXCC", "NRLXMC", "PRGFBK"),
    *("PYRO", "STEPCT", "SUMFLL", "SUMTHL", "THLPCT", "TRACE", "WIDTH"),
)
STRING_CONTROLS = (
    *("FORMAT", "HEADER", "LINTYP", "MFFB", "MODULE", "OPBLOK", "OUTIME", "PARNAM", "QTRSOL"),
    *("RESULT", "SOLTYP", "SOLVER", "TFORM", "TFORMF", "THEAD", "TIMELA"),
)
_UNSET_INTEGER = 2_147_483_647
_BLOCK_RE = re.compile(r"(NODES|CONDUCTORS|CONSTANTS)\s*(?:\(([^)]*)\))?")
_MONTHS = (
    *("January", "February", "March", "April", "May", "June", "July"),
    *("August", "September", "October", "November", "December"),
)
_MODEL_TYPE = [("modelName", "S24"), ("parentId", "<i4"), ("modelPath", "S2474")]
_CONSTANT_TYPE = [("name", "S18"), ("modelId", "<i4")]


def _text(arg: Ref | FArray | CName) -> str:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a CHARACTER argument")
    return str(arg.get())


def _bytes(values: Sequence[str], size: int) -> np.ndarray:
    return np.array([v.encode("latin-1") for v in values], dtype=f"S{size}")


def _parse(ents: str) -> dict[str, list[str] | None]:
    """The blocks ``ENTS`` asks for, each with its entity list (``None``: all)."""
    text = ents.upper().strip()
    if not text:
        return {"NODES": None, "CONDUCTORS": None, "CONSTANTS": None}
    blocks: dict[str, list[str] | None] = {}
    for match in _BLOCK_RE.finditer(text):
        listed = match.group(2)
        blocks[match.group(1)] = None if listed is None else [e.strip() for e in listed.split(",")]
    if not blocks:
        raise OpsRuntimeError(f"DMPTMD: {ents!r} names no NODES, CONDUCTORS or CONSTANTS")
    return blocks


class _Snapshot:
    """What one call writes: the static tables and the data of one time."""

    def __init__(self, context: CallContext, zlabel: str, blocks: dict[str, list[str] | None]):
        model = context.model
        if model is None:  # pragma: no cover - node_table() refuses a call without a model
            raise OpsRuntimeError("DMPTMD needs a model")
        self.model: ModelView = model
        #: The submodels, listed after the model itself: each is a part of it.
        self.submodels: dict[int, str] = getattr(model, "submodel_names", dict)()
        self.static: dict[str, Any] = {}
        self.data: dict[str, Any] = {}
        numbers = group_nodes(node_table(context), zlabel)
        if "NODES" in blocks:
            self._nodes(numbers, blocks["NODES"])
        if "CONDUCTORS" in blocks:
            self._conductors(numbers, blocks["CONDUCTORS"])
        if "CONSTANTS" in blocks:
            self._constants()

    def _value(self, entity: str, number: int) -> float:
        if entity in _NOT_HELD:
            return 0.0
        found = self.model.lookup(f"{entity}{number}")
        if not isinstance(found, Ref):  # pragma: no cover - every node has these entities
            raise OpsRuntimeError(f"DMPTMD: no {entity} for node {number}")
        return float(found.get())

    def _nodes(self, numbers: list[int], listed: list[str] | None) -> None:
        known = dict(REAL_ATTRIBUTES)
        if listed is None:
            real = [e for e, _ in REAL_ATTRIBUTES]
            strings = ["Type", "Label"]
        else:
            unknown = [e for e in listed if e not in known and e != "L"]
            if unknown:
                raise OpsUnsupportedError(f"DMPTMD entity {unknown[0]}", f"DMPTMD of {unknown}")
            real = [e for e in listed if e in known]
            strings = ["Type", *(["Label"] if "L" in listed else [])]
        model = self.model
        status = model.node_status if isinstance(model, NodeStatus) else None
        place = {node_keys.ROOT: 1} | {submodel: i + 2 for i, submodel in enumerate(self.submodels)}
        nodes = [node_keys.split(key) for key in numbers]
        self.static["thermalNodes"] = np.array([[n, place[s]] for n, s in nodes], dtype="<i4")
        self.static["thermalNodesRealAttributes"] = _bytes([known[e] for e in real], 32)
        self.static["thermalNodesStringAttributes"] = _bytes(strings, 32)
        self.data["thermalNodesRealData"] = np.array(
            [[self._value(e, n) for e in real] for n in numbers], dtype="<f8"
        )
        rows = []
        for n in numbers:
            row = [status(n) if status is not None else "D"]
            if "Label" in strings:
                label = model.lookup(f"L{n}")
                row.append(str(label.get()) if isinstance(label, Ref) else "")
            rows.append(row)
        self.data["thermalNodesStringData"] = np.array(
            [[s.encode("latin-1") for s in row] for row in rows], dtype="S24"
        )

    def _conductors(self, numbers: list[int], listed: list[str] | None) -> None:
        kinds = ["GL", "GR"] if listed is None else listed
        refused = [k for k in kinds if k not in ("GL", "GR")]
        if refused:
            raise OpsUnsupportedError(f"DMPTMD of {refused[0]}", f"pycanha holds no {refused[0]}")
        if not isinstance(self.model, Network):
            raise OpsUnsupportedError("conductors without a network", "DMPTMD of conductors")
        nodes = np.array(numbers, dtype=np.int64)
        for kind in kinds:
            first, second, value = conductors_between(self.model, kind, numbers, numbers)
            once = first < second  # each conductor comes from both of its nodes
            i, j = (np.searchsorted(nodes, end[once]) + 1 for end in (first, second))
            if not len(i):
                continue
            order = np.lexsort((j, i))
            ones = np.ones(len(i), dtype=np.int64)
            self.static[f"conductors{kind}"] = np.stack([i, j, ones, ones], 1)[order].astype("<i4")
            self.data[f"conductorData{kind}"] = np.stack([value[once], ones], 1)[order]

    def _constants(self) -> None:
        model = self.model
        listing = getattr(model, "user_constants", None)
        names: list[str] = list(listing()) if listing is not None else []
        real: list[tuple[str, float]] = []
        integer: list[tuple[str, int]] = []
        string: list[tuple[str, bytes]] = []
        for name in sorted(names, key=str.upper):
            found = model.lookup(name)
            if not isinstance(found, Ref):  # pragma: no cover - the view lists its own names
                continue
            if found.ftype is FType.INTEGER:
                integer.append((name, int(found.get())))
            elif found.ftype in (FType.DOUBLE, FType.REAL):
                real.append((name, float(found.get())))
            elif found.ftype is FType.CHARACTER:
                string.append((name, str(found.get()).rstrip().encode("latin-1")))
        for label, values, dtype in (
            ("Real", real, "<f8"),
            ("Integer", integer, "<i4"),
            ("String", string, "S132"),
        ):
            if values:
                self.static[f"userConstants{label}"] = np.array(
                    [(n.upper().encode("latin-1"), 1) for n, _ in values], dtype=_CONSTANT_TYPE
                )
                self.data[f"userConstants{label}Data"] = np.array(
                    [v for _, v in values], dtype=dtype
                )
        control = getattr(model, "control", {})

        def given(name: str) -> Any:
            return control.get(name, CONTROL_DEFAULTS.get(name))

        self.static["controlConstantsReal"] = _bytes(REAL_CONTROLS, 6)
        self.data["controlConstantsRealData"] = np.array(
            [math.nan if given(n) is None else float(given(n)) for n in REAL_CONTROLS], dtype="<f8"
        )
        self.static["controlConstantsInteger"] = _bytes(INTEGER_CONTROLS, 6)
        self.data["controlConstantsIntegerData"] = np.array(
            [_UNSET_INTEGER if given(n) is None else int(given(n)) for n in INTEGER_CONTROLS],
            dtype="<i4",
        )
        self.static["controlConstantsString"] = _bytes(STRING_CONTROLS, 6)
        self.data["controlConstantsStringData"] = _bytes(
            [str(given(n) or "").strip() for n in STRING_CONTROLS], 132
        )


def _create(path: Path, name: str, number: int, snap: _Snapshot, time: float) -> None:
    now = utilities.now()
    model = snap.model
    with h5py.File(path, "w") as handle:
        handle.attrs["Description"] = _bytes([name], 24)
        handle.attrs["FileVersion"] = _bytes(["01.00"], 5)
        analysis = handle.create_group("AnalysisSet1")
        analysis.attrs["Date"] = _bytes(
            [f"{now.day:2d} {_MONTHS[now.month - 1]:<9} {now.year}"], 17
        )
        analysis.attrs["Description"] = _bytes([name], 24)
        analysis.attrs["PAbs"] = np.float64(control_value(model, "PABS", 0.0))
        analysis.attrs["StefanBoltzmann"] = np.float64(
            control_value(model, "STEFAN", DEFAULT_STEFAN)
        )
        analysis.attrs["TAbs"] = np.float64(control_value(model, "TABS", DEFAULT_TABS))
        group = analysis.create_group("DataGroup1")
        group.attrs["Description"] = _bytes([f"Solution number {number}"], 100)
        group.attrs["ESATAN_version"] = _bytes(["pycanha"], 20)
        group.attrs["Time"] = _bytes([now.strftime("%H:%M:%S")], 8)
        models = [(name, 0, name)]
        models += [(sub, 1, f"{name}:{sub}") for sub in snap.submodels.values()]
        table = np.array(models, dtype=_MODEL_TYPE)
        analysis.create_dataset("models", data=table, maxshape=table.shape, chunks=table.shape)
        for key, table in snap.static.items():
            analysis.create_dataset(key, data=table, maxshape=table.shape, chunks=table.shape)
        group.create_dataset("times", data=np.array([time]), maxshape=(None,), chunks=(10,))
        for key, values in snap.data.items():
            group.create_dataset(
                key,
                data=values[np.newaxis],
                maxshape=(None, *values.shape),
                chunks=(10, *values.shape),
            )


def _dataset(group: h5py.Group, key: str, path: Path) -> h5py.Dataset:
    found = group.get(key)
    if not isinstance(found, h5py.Dataset):
        msg = f"DMPTMD: {path.name} was started with other entities (no {key})"
        raise OpsRuntimeError(msg, code="OPS_BAD_FILE")
    return found


def _append(path: Path, snap: _Snapshot, time: float) -> None:
    with h5py.File(path, "a") as handle:
        group = handle.get("AnalysisSet1/DataGroup1")
        if not isinstance(group, h5py.Group):
            raise OpsRuntimeError(f"DMPTMD: {path.name} is not a TMD file", code="OPS_BAD_FILE")
        times = _dataset(group, "times", path)
        size = times.shape[0]
        datasets = {key: _dataset(group, key, path) for key in snap.data}
        for key, values in snap.data.items():
            if datasets[key].shape[1:] != values.shape:
                msg = f"DMPTMD: {path.name} was started with other entities ({key})"
                raise OpsRuntimeError(msg, code="OPS_BAD_FILE")
        times.resize((size + 1,))
        times[size] = time
        for key, values in snap.data.items():
            datasets[key].resize((size + 1, *values.shape))
            datasets[key][size] = values


def _dmptmd(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    output: Output | None = context.output
    if output is None:
        raise OpsUnsupportedError(
            "file output without an Output",
            "DMPTMD writes a file: give the interpreter an Output with a directory",
        )
    snap = _Snapshot(context, _text(args[0]), _parse(_text(args[1])))
    name = str(getattr(snap.model, "name", "") or "")
    base = _text(args[3]).strip() or name
    time = control_value(snap.model, "TIMEN", 0.0)
    number, last = output.dumps.get(base, (0, math.nan))
    if number and time > last:
        _append(
            output.file(f"{base}.TMD" + (str(number) if number > 1 else ""), "DMPTMD"), snap, time
        )
    else:
        number += 1
        path = output.file(f"{base}.TMD" + (str(number) if number > 1 else ""), "DMPTMD")
        path.parent.mkdir(parents=True, exist_ok=True)
        _create(path, name, number, snap, time)
    output.dumps[base] = (number, time)


#: The data dump, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine(
        "DMPTMD",
        (FType.CHARACTER, FType.CHARACTER, Param.CNAME, FType.CHARACTER),
        _dmptmd,
        doc="Dump to a TMD file",
    ),
)
