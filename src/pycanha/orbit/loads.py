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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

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
        absorptance: Mapping[str, Callable[[NDArray[np.float64]], ArrayLike]],
    ) -> RescaledLoads:
        """The loads at other temperatures, without a new trace, and the bound of the error.

        ``temperature`` [K] is (positions, nodes) in the order of
        :attr:`nodes`, or (nodes,) for every position; ``absorptance`` maps
        each table name of :attr:`tabled` to a function that returns the
        absorptance at an array of temperatures. A tabled column adds
        ``share * (a(T) / reference - 1)`` to its node: exact for the light
        its faces take straight from the source or through specular and
        transmitted paths. What it misses is the light other faces now
        reflect diffusely more or less; ``bound`` is, per position,
        ``sum |a(T) / reference - 1| * share``, an upper bound of the summed
        error over the nodes for any geometry. Trace again (with the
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
        index = np.searchsorted(self.nodes, columns.nodes, sorter=np.argsort(self.nodes))
        index = np.argsort(self.nodes)[index]
        for k, table in enumerate(columns.tables):
            if table not in absorptance:
                msg = f"no absorptance function for the table {table!r}"
                raise KeyError(msg)
            node = int(index[k])
            a = np.asarray(absorptance[table](t[:, node]), dtype=np.float64)
            factor = a / columns.reference[k] - 1.0
            share = self.tabled.values[:, k]
            values[:, node] += share * factor
            bound += np.abs(factor * share)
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
