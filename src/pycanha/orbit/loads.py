"""Loads per node over a time line.

A node's load may depend on its temperature through the absorptance of its
faces: a coating whose solar absorptivity (sunlight, albedo) or infrared
emissivity (planet infrared) is a table of temperature. The trace that
produced the loads used fixed absorptances; :class:`TabledShares` keeps,
per node and table, the part of the load its tabled faces absorbed, so the
load can follow the temperature without a new trace
(:meth:`NodeLoads.rescaled`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import pycanha_core as pcc
    from numpy.typing import ArrayLike, NDArray

__all__ = ["NodeLoads", "RescaledLoads", "TabledColumns", "TabledShares"]


def traced_absorptance(value: float) -> float:
    """The absorptance a trace used, as the shortest decimal its single-precision value reads as.

    A ray tracer holds optical properties in single precision, so 0.3 is
    traced as 0.30000001192...; the decimal 0.3 is what the user gave, and
    it is what makes a table that returns 0.3 leave the load unchanged bit
    for bit.
    """
    return float(np.format_float_positional(np.float32(value), unique=True, trim="-"))


@dataclass(frozen=True, eq=False, kw_only=True)
class TabledColumns:
    """Which node, table and traced absorptance each tabled column stands for.

    Column ``k`` belongs to node ``nodes[k]`` and to the faces of that node
    whose absorptance in the load's band is the table ``tables[k]`` of the
    thermal model's parameters (against the node's temperature [K]); the
    trace used the absorptance ``reference[k]``. A node may have several
    columns, one per table and traced value.
    """

    nodes: NDArray[np.int64]
    tables: tuple[str, ...]
    reference: NDArray[np.float64]

    def __post_init__(self) -> None:
        nodes = np.array(self.nodes, dtype=np.int64).reshape(-1)
        reference = np.array(self.reference, dtype=np.float64).reshape(-1)
        tables = tuple(str(t) for t in self.tables)
        if not (nodes.size == reference.size == len(tables)):
            msg = "tabled columns need one node, one table and one reference each"
            raise ValueError(msg)
        if any(not t for t in tables):
            msg = "a tabled column needs a table name"
            raise ValueError(msg)
        if not (np.all(np.isfinite(reference)) and np.all(reference > 0.0)):
            msg = "the traced absorptance of a tabled column must be positive"
            raise ValueError(msg)
        keys = {
            (int(n), t.lower(), float(r)) for n, t, r in zip(nodes, tables, reference, strict=True)
        }
        if len(keys) != nodes.size:
            msg = "tabled columns must not repeat a (node, table, reference)"
            raise ValueError(msg)
        for name, arr in (("nodes", nodes), ("reference", reference)):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        object.__setattr__(self, "tables", tables)

    def __len__(self) -> int:
        return int(self.nodes.size)


#: Per band: the material table's list of table names and the column of the absorptance.
_BAND_TABLES = {"solar": ("absorptivity_solar_tables", 3), "infrared": ("emissivity_ir_tables", 0)}


class _MaterialTable(Protocol):
    """What the grouping of tabled faces reads of a scene's material table (``materials()``)."""

    @property
    def properties(self) -> ArrayLike:
        """The (materials, 6) optical properties; column 0 the IR emissivity, 3 the solar."""
        ...

    @property
    def face_material(self) -> ArrayLike:
        """The row of ``properties`` of each face, or -1."""
        ...

    @property
    def face_active(self) -> ArrayLike:
        """Whether each face emits and receives."""
        ...


@dataclass(frozen=True, eq=False)
class _FaceGroups:
    """The faces of a scene whose absorptance in a band is a table, grouped into tabled columns."""

    columns: TabledColumns | None
    faces: NDArray[np.intp]  # the faces in a column
    column: NDArray[np.intp]  # the column of each of them
    rows: NDArray[np.intp]  # the material rows they use
    traced: NDArray[np.float32]  # the absorptance of those rows the trace used
    band: str = "solar"

    def unchanged(self, materials: _MaterialTable) -> bool:
        """Whether a material table still gives the traced absorptance to every tabled row."""
        if self.columns is None:
            return True
        return bool(
            np.array_equal(_absorptance_column(materials, self.rows, self.band), self.traced)
        )


def _absorptance_column(
    materials: _MaterialTable, rows: NDArray[np.intp], band: str
) -> NDArray[np.float32]:
    column = _BAND_TABLES[band][1]
    properties = np.asarray(materials.properties, dtype=np.float32)
    return np.asarray(properties[rows, column], dtype=np.float32)


def _face_groups(materials: object | None, faces: NDArray[np.int64], band: str) -> _FaceGroups:
    """Group the faces with a tabled absorptance per (node, table, traced value).

    ``materials`` is a radiative material table (or ``None``), ``faces`` the
    node of each face (negative for none).
    """
    empty = np.zeros(0, dtype=np.intp)
    nothing = _FaceGroups(None, empty, empty, empty, np.zeros(0, dtype=np.float32), band)
    names: list[str] = list(getattr(materials, _BAND_TABLES[band][0], ()) or ())
    if materials is None or not any(names):
        return nothing
    # read as a material table: the scene's own, or any object with its attributes
    table = cast("_MaterialTable", materials)
    rows = np.asarray(table.face_material, dtype=np.int64)
    active = np.asarray(table.face_active, dtype=np.bool_)
    absorptance = _absorptance_column(table, np.arange(len(names), dtype=np.intp), band)
    keys: dict[tuple[int, str, float], int] = {}
    chosen: list[int] = []
    column: list[int] = []
    for face in np.flatnonzero((faces >= 0) & (rows >= 0) & active).tolist():
        table = names[rows[face]]
        if not table:
            continue
        key = (int(faces[face]), table, traced_absorptance(float(absorptance[rows[face]])))
        chosen.append(face)
        column.append(keys.setdefault(key, len(keys)))
    if not keys:
        return nothing
    ordered = sorted(keys, key=keys.__getitem__)
    columns = TabledColumns(
        nodes=np.array([k[0] for k in ordered], dtype=np.int64),
        tables=tuple(k[1] for k in ordered),
        reference=np.array([k[2] for k in ordered], dtype=np.float64),
    )
    used = np.unique(rows[np.array(chosen)]).astype(np.intp)
    return _FaceGroups(
        columns,
        np.array(chosen, dtype=np.intp),
        np.array(column, dtype=np.intp),
        used,
        absorptance[used],
        band,
    )


@dataclass(frozen=True, eq=False, kw_only=True)
class TabledShares:
    """The part of the loads [W] absorbed by faces whose absorptance is a table.

    ``values[:, k]`` is, at each position, what the faces of column ``k``
    (:class:`TabledColumns`) absorbed in the trace; it is already part of
    the node's load.
    """

    columns: TabledColumns
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        values = np.array(self.values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.columns):
            msg = f"tabled values must be (positions, {len(self.columns)}), got {values.shape}"
            raise ValueError(msg)
        values.setflags(write=False)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, eq=False, kw_only=True)
class RescaledLoads:
    """Loads at the temperatures given, and the bound of what the rescaling misses [W].

    ``values`` is (positions, nodes) like the loads; ``bound[k]`` bounds the
    sum over every node of the error at position ``k``.
    """

    values: NDArray[np.float64]
    bound: NDArray[np.float64]


@dataclass(frozen=True, eq=False, kw_only=True)
class NodeLoads:
    """Absorbed power [W] per position (row) and node (column), read-only.

    ``time`` is the mission clock of the positions and ``nodes`` the node
    numbers of the columns. ``tabled`` (optional) holds the share of the
    loads that faces with a tabled absorptance took. The arrays given are
    copied.
    """

    time: NDArray[np.float64]
    nodes: NDArray[np.int64]
    values: NDArray[np.float64]
    tabled: TabledShares | None = None

    def __post_init__(self) -> None:
        self._set(
            np.array(self.time, dtype=np.float64).reshape(-1),
            np.array(self.nodes, dtype=np.int64).reshape(-1),
            np.array(self.values, dtype=np.float64),
            self.tabled,
        )

    def _set(
        self,
        time: NDArray[np.float64],
        nodes: NDArray[np.int64],
        values: NDArray[np.float64],
        tabled: TabledShares | None = None,
    ) -> None:
        if values.shape != (time.size, nodes.size):
            msg = (
                f"values must be (positions, nodes) = ({time.size}, {nodes.size}), "
                f"got {values.shape}"
            )
            raise ValueError(msg)
        if tabled is not None:
            if tabled.values.shape[0] != time.size:
                msg = f"tabled values have {tabled.values.shape[0]} positions, not {time.size}"
                raise ValueError(msg)
            if not np.all(np.isin(tabled.columns.nodes, nodes)):
                msg = "every tabled column must belong to a node of the loads"
                raise ValueError(msg)
        for name, arr in (("time", time), ("nodes", nodes), ("values", values)):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        object.__setattr__(self, "tabled", tabled)

    @classmethod
    def _own(
        cls,
        time: NDArray[np.float64],
        nodes: NDArray[np.int64],
        values: NDArray[np.float64],
        tabled: TabledShares | None = None,
    ) -> NodeLoads:
        """Loads that take over an array made for them, without a copy (internal use)."""
        loads = object.__new__(cls)
        loads._set(
            np.array(time, dtype=np.float64).reshape(-1),
            np.array(nodes, dtype=np.int64).reshape(-1),
            np.asarray(values, dtype=np.float64),
            tabled,
        )
        return loads

    def rescaled(
        self,
        temperature: ArrayLike,
        absorptance: Mapping[str, Callable[[NDArray[np.float64]], ArrayLike]] | object,
    ) -> RescaledLoads:
        """The loads at other temperatures, without a new trace, and the bound of the error.

        ``temperature`` [K] is (positions, nodes) in the order of
        :attr:`nodes`, or (nodes,) for every position. ``absorptance`` is the
        thermal model whose parameters hold the tables (a ``ThermalModel``, a
        ``ThermalMathematicalModel`` or its ``Parameters``), or a mapping from
        each table name of :attr:`tabled` to a function that returns the
        absorptance at an array of temperatures. A tabled column adds
        ``share / reference * (a(T) - reference)`` to its node: exact for the
        light its faces take straight from the source or through specular and
        transmitted paths. What it misses is the light other faces now
        reflect diffusely more or less; ``bound`` is, per position,
        ``sum |a(T) - reference| * share / reference``, an upper bound of the
        summed error over the nodes for any geometry. Trace again (with the
        absorptances at the temperatures reached) when it is too large.
        """
        values = np.array(self.values, dtype=np.float64)
        bound = np.zeros(self.time.size)
        if self.tabled is None:
            return RescaledLoads(values=values, bound=bound)
        t = np.asarray(temperature, dtype=np.float64)
        if t.shape == (self.nodes.size,):
            t = np.broadcast_to(t, values.shape)
        if t.shape != values.shape:
            msg = f"temperature must be (positions, nodes) = {values.shape} or ({self.nodes.size},)"
            raise ValueError(msg)
        columns = self.tabled.columns
        functions = _absorptance_functions(absorptance, columns.tables)
        order = np.argsort(self.nodes)
        index = order[np.searchsorted(self.nodes, columns.nodes, sorter=order)]
        for k, table in enumerate(columns.tables):
            node = int(index[k])
            a = np.asarray(functions[table](t[:, node]), dtype=np.float64)
            incident = self.tabled.values[:, k] / columns.reference[k]
            change = a - columns.reference[k]
            values[:, node] += incident * change
            bound += np.abs(incident * change)
        return RescaledLoads(values=values, bound=bound)

    def node(self, number: int) -> NDArray[np.float64]:
        """The load of one node at every position."""
        hits = np.flatnonzero(self.nodes == number)
        if hits.size == 0:
            msg = f"node {number} has no load column"
            raise KeyError(msg)
        return np.asarray(self.values[:, hits[0]], dtype=np.float64)

    def total(self) -> NDArray[np.float64]:
        """The sum over nodes at every position."""
        return np.asarray(self.values.sum(axis=1), dtype=np.float64)

    def mean(self) -> NDArray[np.float64]:
        """Time average of each node over the time line (trapezoidal in time).

        A time line of a single position returns that position's loads.
        """
        if self.time.size == 1:
            return np.asarray(self.values[0], dtype=np.float64)
        span = self.time[-1] - self.time[0]
        integral = np.trapezoid(self.values, self.time, axis=0)
        return np.asarray(integral / span, dtype=np.float64)


def _absorptance_functions(
    source: object, tables: tuple[str, ...]
) -> dict[str, Callable[[NDArray[np.float64]], ArrayLike]]:
    """One function of temperature per table: from a mapping, or from a thermal model's tables."""
    if isinstance(source, Mapping):
        # the caller's mapping, of table names to functions as rescaled() documents
        given = cast("Mapping[str, Callable[[NDArray[np.float64]], ArrayLike]]", source)
        missing = [t for t in tables if t not in given]
        if missing:
            msg = f"no absorptance function for the table {missing[0]!r}"
            raise KeyError(msg)
        return {t: given[t] for t in tables}
    # a model's Parameters, found as model.tmm.parameters, tmm.parameters or given as such
    parameters = cast(
        "pcc.parameters.Parameters",
        getattr(getattr(source, "tmm", source), "parameters", source),
    )
    functions: dict[str, Callable[[NDArray[np.float64]], ArrayLike]] = {}
    for name in tables:
        table = parameters.find_table(name)
        if table is None:
            msg = f"the model has no table {name!r}"
            raise KeyError(msg)
        functions[name] = np.vectorize(table.evaluate, otypes=[np.float64])
    return functions
