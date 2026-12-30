"""Heat that goes from one group of nodes to another, and the conductors it goes through.

Name the groups and see what joins them::

    from pycanha import flows

    groups = {"Battery": "100-110", "Radiator": "200 panel:5", "Space": 99999}
    table = flows.evaluate(model, groups)
    print(table)
    table.to_csv("flows.csv")
    table["Battery", "Radiator"].total  # [W], from the first to the second

A flow is the sum over the conductors that join a node of the first group with one of
the second, positive when heat leaves the first::

    conductive = sum of GL (T1 - T2)
    radiative  = sum of GR sigma (T1^4 - T2^4)
    one-way    = sum of GF (T1 - T2), of the couplings from the first to the second

What a one-way coupling carries is received by the second group and not taken from the
first, as in the balance of the nodes.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pycanha_core as pcc
from scipy import sparse

from pycanha import _tables, log
from pycanha.tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from numpy.typing import NDArray

__all__ = ["Flow", "FlowTable", "GroupedNetwork", "default_groups", "evaluate"]

_KINDS = ("conductive", "radiative", "one_way")
_COLUMNS = (
    *("from", "to", "GL_W_per_K", "GR_m2", "GF_W_per_K"),
    *("conductive_W", "radiative_W", "one_way_W", "total_W"),
)
_HEADING = ("From", "To", "GL", "GR", "GF", "Conductive", "Radiative", "One-way", "Total")
_UNITS = ("", "", "W/K", "m2", "W/K", "W", "W", "W", "W")
#: The columns of the one-way couplings, printed only in a model that has them.
_ONE_WAY = (4, 7)
#: What the mesh has for a face without a node.
_NO_NODE = -1


@dataclass(frozen=True)
class Flow:
    """What goes from one group to another: the conductors that join them and the heat.

    Of a transient, the averages over its times.
    """

    first: str
    second: str
    #: Sum of the conductive [W/K] and radiative [m2] couplings between the two groups.
    GL: float = 0.0
    GR: float = 0.0
    #: Sum of the one-way couplings [W/K] from the first group to the second.
    GF: float = 0.0
    #: Heat [W] through each of them, negative when it goes to the first group.
    conductive: float = 0.0
    radiative: float = 0.0
    one_way: float = 0.0

    @property
    def total(self) -> float:
        """The heat [W] through all the conductors."""
        return self.conductive + self.radiative + self.one_way


@dataclass(frozen=True)
class FlowTable:
    """The flows between groups; ``print`` shows it as a table.

    There is a row for each two groups with a conductor between them, in the order the
    groups were given. A one-way coupling against that order has a row of its own.
    """

    groups: tuple[str, ...]
    rows: tuple[Flow, ...]
    #: The times [s] of the results the flows are of; ``None`` for the state of the model.
    times: NDArray[np.float64] | None
    #: The conductors that the results did not store, taken as the model has them now.
    from_model: tuple[str, ...]
    #: Heat [W] by time, row and kind.
    watts: NDArray[np.float64] = field(repr=False)

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[Flow]:
        return iter(self.rows)

    def __getitem__(self, pair: tuple[str, str]) -> Flow:
        """The flow from the first group of ``pair`` to the second, whichever comes first."""
        first, second = pair
        own, other = self._row(first, second), self._row(second, first)
        flow = Flow(first, second) if own is None else self.rows[own]
        if other is None:
            return flow
        back = self.rows[other]
        return Flow(
            first,
            second,
            flow.GL + back.GL,
            flow.GR + back.GR,
            flow.GF,
            flow.conductive - back.conductive,
            flow.radiative - back.radiative,
            flow.one_way,
        )

    def history(self, first: str, second: str, kind: str = "total") -> NDArray[np.float64]:
        """The heat [W] from one group to another at each of ``times``.

        ``kind`` is ``"conductive"``, ``"radiative"``, ``"one_way"`` or ``"total"``.
        """
        if kind != "total" and kind not in _KINDS:
            msg = f"{kind!r} is not a kind of flow: {', '.join(_KINDS)} or total"
            raise ValueError(msg)
        found = np.zeros((len(self.watts), len(_KINDS)))
        own, other = self._row(first, second), self._row(second, first)
        if own is not None:
            found += self.watts[:, own]
        if other is not None:
            found[:, :2] -= self.watts[:, other, :2]  # The one-way couplings do not go back.
        return found.sum(axis=1) if kind == "total" else found[:, _KINDS.index(kind)]

    def to_csv(self, filepath: str | Path) -> None:
        """Write the table as CSV, a row per flow, replacing the file."""
        with Path(filepath).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(_COLUMNS)
            for row in self.rows:
                numbers = (f"{value:.10g}" for value in _numbers(row))
                writer.writerow((row.first, row.second, *numbers))

    def __str__(self) -> str:
        lines = [_HEADING, _UNITS, *(_line(row) for row in self.rows)]
        if not any(row.GF for row in self.rows):
            lines = [tuple(c for i, c in enumerate(x) if i not in _ONE_WAY) for x in lines]
        text = _tables.aligned(lines, left=(0, 1))
        when = ""
        if self.times is not None and len(self.times) == 1:
            when = f", at {self.times[0]:.10g} s"
        elif self.times is not None:
            when = f", average from {self.times[0]:.10g} to {self.times[-1]:.10g} s"
        text.append(f"Heat from the first group to the second{when}; negative, the other way.")
        if self.note:
            text.append(f"{self.note}.")
        return "\n".join(text)

    @property
    def note(self) -> str:
        """Which conductors are not those of the results, in words; empty for none."""
        if not self.from_model:
            return ""
        *others, last = self.from_model
        names = f"{', '.join(others)} and {last}" if others else last
        return f"{names} as the model has them now: the results do not store them"

    def _row(self, first: str, second: str) -> int | None:
        for name in (first, second):
            if name not in self.groups:
                msg = f"no group {name!r}; there are {', '.join(self.groups)}"
                raise KeyError(msg)
        pairs = ((row.first, row.second) for row in self.rows)
        return next((i for i, pair in enumerate(pairs) if pair == (first, second)), None)


def evaluate(
    model: Any,
    groups: Mapping[str, str | int | Sequence[int | str]],
    results: str | pcc.tmm.DataModel | None = None,
    *,
    time: float | None = None,
    start: float | None = None,
    end: float | None = None,
    rest: str | None = "rest",
) -> FlowTable:
    """The conductors between groups of nodes and the heat that goes through them.

    Parameters
    ----------
    model
        A :class:`~pycanha.ThermalModel` or its TMM.
    groups
        The nodes of each group, by its name: a number, a sequence, or text, in which
        ``"100-110 200 panel:5"`` is every node of the model from 100 to 110, node 200,
        and node 5 of the submodel ``panel``.
    results
        A data model of ``model``, or its name, for the temperatures of a transient.
        Without it, the flows are those of the temperatures the nodes hold now, such as
        those a steady-state solver leaves.
    time
        The stored time of the results to look at [s], or the nearest one to it.
    start, end
        Without ``time``, the flows are the average over the stored times between these
        two [s], such as those of the last orbit; by default, over all of them.
    rest
        The name of a last group with every other node, so that the flows of a group add
        up to all it gives; ``None`` for leaving those nodes out.

    Notes
    -----
    The conductors of a transient are those its solver stored (``KL`` and ``KR`` in its
    ``output_attributes``). Those it did not store, and the one-way couplings, are taken
    as the model has them now, and the table says so: they are those of the run only if
    nothing has changed them since it started. Nodes that the results have and the model
    does not are left out.

    Raises
    ------
    ValueError
        If a group has a node that is not in the model or is in another group, or the
        results are not of this model, have no temperatures at these times or were left
        by an interrupted run.
    KeyError
        If the model has no data model with that name.
    """
    network = GroupedNetwork(model, groups, rest=rest)
    return network.evaluate(results, time=time, start=start, end=end)


class _Conductors(NamedTuple):
    """The conductors of a kind that join two groups, added up."""

    #: Each two groups with any, as ``first * number of groups + second``, in order.
    pairs: NDArray[np.int64]
    #: The sum of those of each pair.
    values: NDArray[np.float64]
    #: What gives the heat of each pair (rows) from the potential of each node (columns).
    heat: sparse.csr_array


class GroupedNetwork:
    """A model by groups of nodes, for several evaluations.

    The arguments are those of :func:`evaluate`, which is enough for one of them. The
    conductors are read in the first evaluation and kept: make another one for a model
    that changes.
    """

    def __init__(
        self,
        model: Any,
        groups: Mapping[str, str | int | Sequence[int | str]],
        *,
        rest: str | None = "rest",
    ) -> None:
        self._tmm = model.tmm if hasattr(model, "tmm") else model
        self._keys = np.array(node_keys.keys(self._tmm), dtype=np.int64)
        self._labels = [node_keys.label(self._tmm, key) for key in self._keys.tolist()]
        self.names, self._group = _assign(groups, self._labels, rest)
        self._version = self._tmm.nodes.structure_version

    def evaluate(
        self,
        results: str | pcc.tmm.DataModel | None = None,
        *,
        time: float | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> FlowTable:
        """The flows of a state or of a transient, as :func:`evaluate` gives them."""
        self._check_nodes()
        if results is None:
            if any(one is not None for one in (time, start, end)):
                msg = "time, start and end are for the results of a transient: give results too"
                raise ValueError(msg)
            values = self._tmm.nodes.get_values(pcc.tmm.NodeAttribute.T)
            temperatures = np.asarray(values, dtype=np.float64).reshape(1, -1)
            sigma = float(self._tmm.stefan_boltzmann)
            conductors = {name: [one] for name, one in self._conductors.items()}
            return self._table(temperatures, sigma, conductors, None, ())

        data, name = self._data_model(results)
        times, temperatures = _tables.stored_temperatures(data, name)
        steps = _steps(times, time, start, end, name)
        return self._stored_table(data, name, times, temperatures, steps)

    def at_step(self, results: str | pcc.tmm.DataModel, step: int) -> FlowTable:
        """The flows at one of the stored times, by its place among them.

        For results with several states at the same time, which ``time`` does not tell apart.
        """
        self._check_nodes()
        data, name = self._data_model(results)
        times, temperatures = _tables.stored_temperatures(data, name)
        if not 0 <= step < len(times):
            msg = f"{name} has {len(times)} times, and none in place {step}"
            raise ValueError(msg)
        return self._stored_table(data, name, times, temperatures, np.array([step]))

    def _check_nodes(self) -> None:
        """The groups are of the nodes as they were: refuse others."""
        if self._tmm.nodes.structure_version != self._version:
            msg = "the nodes of the model have changed since they were put in groups"
            raise ValueError(msg)

    def _stored_table(
        self,
        data: pcc.tmm.DataModel,
        name: str,
        times: NDArray[np.float64],
        temperatures: NDArray[np.float64],
        steps: NDArray[np.int64],
    ) -> FlowTable:
        """The table of some of the stored times."""
        columns = self._columns(data, name)
        conductors = {}
        for kind, series in (("GL", data.conductive_couplings), ("GR", data.radiative_couplings)):
            if series.num_timesteps:
                if series.rows != temperatures.shape[1] or not np.array_equal(series.times, times):
                    msg = f"{name} has its couplings at other nodes or times than its temperatures"
                    raise ValueError(msg)
                conductors[kind] = self._stored(series, steps, columns, name)
        left = [kind for kind, one in self._conductors.items() if kind not in conductors]
        return self._table(
            temperatures[np.ix_(steps, columns)],
            float(data.stefan_boltzmann),
            conductors | {kind: [self._conductors[kind]] for kind in left},
            times[steps],
            tuple(kind for kind in left if len(self._conductors[kind].pairs)),
        )

    @cached_property
    def _conductors(self) -> dict[str, _Conductors]:
        """Those of the model, by kind."""
        ends = {
            "GL": node_keys.coupling_keys(self._tmm.conductive_couplings),
            "GR": node_keys.coupling_keys(self._tmm.radiative_couplings),
            "GF": node_keys.one_way_couplings(self._tmm),
        }
        return {
            kind: self._between(
                _places(first, self._keys),
                _places(second, self._keys),
                values,
                one_way=kind == "GF",
            )
            for kind, (first, second, values) in ends.items()
        }

    def group_of(self, keys: NDArray[np.int64]) -> NDArray[np.int64]:
        """The place in ``names`` of the group of each node, given by key; -1 for none."""
        places = _places(keys, self._keys)
        found = self._keys[places] == keys
        return np.where(found, self._group[places], -1)

    def _between(
        self,
        first: NDArray[np.int64],
        second: NDArray[np.int64],
        values: NDArray[np.float64],
        *,
        one_way: bool = False,
    ) -> _Conductors:
        """Those of the conductors between two nodes that join two groups."""
        groups = self._group[first], self._group[second]
        kept = (groups[0] >= 0) & (groups[1] >= 0) & (groups[0] != groups[1])
        first, second = first[kept], second[kept]
        one, other = groups[0][kept], groups[1][kept]
        if not one_way:  # From the group given first to the one given later.
            swap = one > other
            first, second = np.where(swap, second, first), np.where(swap, first, second)
            one, other = np.where(swap, other, one), np.where(swap, one, other)
        values = values[kept]
        pairs, rows = np.unique(one * len(self.names) + other, return_inverse=True)
        places = np.concatenate([rows, rows]), np.concatenate([first, second])
        shape = len(pairs), len(self._keys)
        heat = sparse.csr_array((np.concatenate([values, -values]), places), shape=shape)
        return _Conductors(pairs, np.bincount(rows, values, len(pairs)), heat)

    def _table(
        self,
        temperatures: NDArray[np.float64],
        sigma: float,
        conductors: Mapping[str, Sequence[_Conductors]],
        times: NDArray[np.float64] | None,
        from_model: tuple[str, ...],
    ) -> FlowTable:
        """The table of ``temperatures``, by time and node of the model.

        ``conductors`` has those of each time or, when they do not change, only one.
        """
        weights = _weights(times)
        found = np.unique(
            np.concatenate([one.pairs for chosen in conductors.values() for one in chosen])
        )
        potentials = {"GL": temperatures, "GR": sigma * temperatures**4, "GF": temperatures}
        history = np.zeros((len(temperatures), len(found), len(potentials)))
        sums = np.zeros((len(potentials), len(found)))
        for place, (kind, potential) in enumerate(potentials.items()):
            chosen = conductors[kind]
            for i, one in enumerate(chosen):
                every = len(chosen) == 1
                rows = slice(None) if every else slice(i, i + 1)
                at = np.searchsorted(found, one.pairs)
                history[rows, at, place] = (one.heat @ potential[rows].T).T
                sums[place, at] += one.values * (1.0 if every else weights[i])
        average = np.tensordot(weights, history, axes=1)
        rows_of = zip(*np.divmod(found, len(self.names)), sums.T, average, strict=True)
        return FlowTable(
            self.names,
            tuple(
                Flow(
                    self.names[first],
                    self.names[second],
                    *(float(one) for one in joined),
                    *(float(one) for one in heat),
                )
                for first, second, joined, heat in rows_of
            ),
            times,
            from_model,
            history,
        )

    def _data_model(self, results: str | pcc.tmm.DataModel) -> tuple[pcc.tmm.DataModel, str]:
        """The data model of ``results`` and how the errors call it."""
        if not isinstance(results, str):
            return results, "the data model"
        store = self._tmm.thermal_data.models
        if not store.has_model(results):
            msg = f"no data model {results!r} in the model; it has {list(store.model_names)}"
            raise KeyError(msg)
        return store.get_model(results), f"the data model {results!r}"

    def _columns(self, data: pcc.tmm.DataModel, name: str) -> NDArray[np.int64]:
        """The column of the results of each node of the model."""
        columns = {label: i for i, label in enumerate(node_keys.column_labels(data))}
        found = [columns.get(label, -1) for label in self._labels]
        if -1 in found:
            msg = f"{name} is not of this model: it has no node {self._labels[found.index(-1)]}"
            raise ValueError(msg)
        return np.array(found, dtype=np.int64)

    def _stored(
        self,
        series: Any,
        steps: NDArray[np.int64],
        columns: NDArray[np.int64],
        name: str,
    ) -> list[_Conductors]:
        """The conductors that the results have at each of ``steps``."""
        places = np.full(series.rows, -1, dtype=np.int64)
        places[columns] = np.arange(len(columns))
        found = []
        for step in steps.tolist():
            matrix = sparse.coo_array(series.at(step))
            upper = matrix.row < matrix.col  # Each coupling is there twice.
            if 2 * np.count_nonzero(upper) != np.count_nonzero(matrix.row != matrix.col):
                msg = f"{name} does not have each of its couplings from both nodes"
                raise ValueError(msg)
            first, second = places[matrix.row[upper]], places[matrix.col[upper]]
            kept = (first >= 0) & (second >= 0)
            found.append(self._between(first[kept], second[kept], matrix.data[upper][kept]))
        return found


def default_groups(model: pcc.tmm.ThermalModel) -> dict[str, list[str]]:
    """Groups for a look at a whole model, as :func:`evaluate` takes them.

    One for each part directly under the root of the geometry (or, where the root has
    only a group, under that group), with the nodes of its faces; one for each submodel;
    and one for each boundary node in none of them, such as that of space. A node that
    several parts share goes with the first one, and a warning says so.
    """
    keys = node_keys.keys(model)
    labels = [node_keys.label(model, key) for key in keys]
    owners, _ = _tables.split_labels(labels)
    groups: dict[str, list[str]] = {}
    left = dict(zip(keys, labels, strict=True))
    known = set(keys)
    shared: set[int] = set()
    for name, nodes in _part_nodes(model.gmm):
        shared.update(node for node in nodes if node in known and node not in left)
        mine = [left.pop(node) for node in nodes if node in left]
        if mine:
            groups[_unused(name, groups)] = mine
    if shared:
        log.warning(
            f"flows: {len(shared)} of the nodes are in several parts; each goes with the first"
        )
    submodels = {name: _unused(name, groups) for name in dict.fromkeys(owners.tolist()) if name}
    boundary = set(keys[int(model.tmm.nodes.num_diff_nodes) :])
    for key, owner in zip(keys, owners.tolist(), strict=True):
        if key in left and owner:
            groups.setdefault(submodels[owner], []).append(left[key])
        elif key in left and key in boundary:
            groups[_unused(f"node {left[key]}", groups)] = [left[key]]
    return groups


def _part_nodes(gmm: Any) -> Iterator[tuple[str, list[int]]]:
    """The name and the nodes of each part of a geometry, in the order of its tree."""
    parts = list(gmm.children)
    while len(parts) == 1 and _is_group(parts[0]):
        parts = list(parts[0].children)
    mesh = gmm.mesh
    numbers = np.asarray(mesh.node_numbers, dtype=np.int64)
    items = np.full(len(numbers), -1, dtype=np.int64)
    for item, first, last in mesh.primitives:  # Both sides; a later range wins.
        items[int(first) : int(last) + 2] = int(item)
    # The faces with a node, by part.
    part_of = np.full(max(int(items.max(initial=-1)), 0) + 2, -1, dtype=np.int64)
    for place, part in enumerate(parts):
        part_of[[item for item in _items(part) if item < len(part_of) - 1]] = place
    owners = part_of[items]  # A face of no item looks at the last one, which is of no part.
    kept = (owners >= 0) & (numbers != _NO_NODE)
    owners, numbers = owners[kept], numbers[kept]
    order = np.argsort(owners, kind="stable")
    ends = np.searchsorted(owners[order], np.arange(len(parts) + 1))
    for place, part in enumerate(parts):
        nodes = np.unique(numbers[order[ends[place] : ends[place + 1]]])
        yield part.name or "<anonymous>", nodes.tolist()


def _is_group(geometry: Any) -> bool:
    cut = isinstance(geometry, pcc.gmm.GeometryGroupCutted)
    return isinstance(geometry, pcc.gmm.GeometryGroup) and not cut


def _items(geometry: Any) -> list[int]:
    """The ids of the items of a geometry that have faces."""
    if isinstance(geometry, pcc.gmm.GeometryItem):
        return [int(geometry.id)]
    inside = geometry.children if _is_group(geometry) else geometry.targets
    return [item for one in inside for item in _items(one)]


def _unused(name: str, taken: Mapping[str, Any]) -> str:
    """``name``, or ``name (2)``, ``name (3)``... when it is taken."""
    found, count = name, 1
    while found in taken:
        count += 1
        found = f"{name} ({count})"
    return found


def _assign(
    groups: Mapping[str, str | int | Sequence[int | str]], labels: list[str], rest: str | None
) -> tuple[tuple[str, ...], NDArray[np.int64]]:
    """The names of the groups and the place of the group of each node, -1 for none."""
    names = list(groups)
    if not names:
        msg = "no groups to look at"
        raise ValueError(msg)
    of_model = _tables.NodePlaces(*_tables.split_labels(labels))
    group = np.full(len(labels), -1, dtype=np.int64)
    for place, (name, nodes) in enumerate(groups.items()):
        try:
            found, missing = of_model.find(_tables.parse_nodes(nodes))
        except ValueError as error:
            msg = f"{name}: {error}"
            raise ValueError(msg) from error
        if missing is not None:
            msg = f"{name}: the model has no node {missing}"
            raise ValueError(msg)
        both = found[group[found] >= 0]
        if len(both):
            node = int(both[0])
            msg = f"{name}: node {labels[node]} is also in {names[group[node]]}"
            raise ValueError(msg)
        group[found] = place
    if rest is not None and np.any(group < 0):
        group[group < 0] = len(names)
        names.append(_unused(rest, groups))
    return tuple(names), group


def _places(nodes: NDArray[np.int64], keys: NDArray[np.int64]) -> NDArray[np.int64]:
    """The place in ``keys`` of each node, or some place for one that is not there."""
    order = np.argsort(keys)
    near = np.minimum(np.searchsorted(keys[order], nodes), len(keys) - 1)
    return np.asarray(order[near], dtype=np.int64)


def _steps(
    times: NDArray[np.float64],
    time: float | None,
    start: float | None,
    end: float | None,
    name: str,
) -> NDArray[np.int64]:
    """The places of the stored times that are asked for."""
    if not len(times):
        msg = f"{name} has no temperatures"
        raise ValueError(msg)
    if start is not None and end is not None and start > end:
        msg = f"start ({start:.10g} s) is after end ({end:.10g} s)"
        raise ValueError(msg)
    low = -np.inf if start is None else start - _tables.time_tolerance(start)
    high = np.inf if end is None else end + _tables.time_tolerance(end)
    if time is not None:
        if start is not None or end is not None:
            msg = "give either time, or start and end"
            raise ValueError(msg)
        near = _tables.time_tolerance(time)
        if times[0] - near <= time <= times[-1] + near:
            return np.array([np.argmin(np.abs(times - time))], dtype=np.int64)
        low, high = np.inf, -np.inf
    found = np.flatnonzero((times >= low) & (times <= high))
    if not len(found):
        asked = "at the time" if time is not None else "stored between the times"
        msg = (
            f"{name} has no temperatures {asked} asked for;"
            f" they go from {times[0]:.10g} to {times[-1]:.10g} s"
        )
        raise ValueError(msg)
    return found


def _weights(times: NDArray[np.float64] | None) -> NDArray[np.float64]:
    """What each time counts for in an average over them, linear from one to the next."""
    count = 1 if times is None else len(times)
    if times is None or times[-1] <= times[0]:
        return np.full(count, 1.0 / count)
    halves = np.diff(times) / 2.0 / (times[-1] - times[0])
    weights: NDArray[np.float64] = np.append(halves, 0.0) + np.append(0.0, halves)
    return weights


def _numbers(row: Flow) -> tuple[float, ...]:
    """The numbers of a row, in the order of the columns."""
    return row.GL, row.GR, row.GF, row.conductive, row.radiative, row.one_way, row.total


def _line(row: Flow) -> tuple[str, ...]:
    """The cells of a row of the printed table."""
    conductors, heat = _numbers(row)[:3], _numbers(row)[3:]
    joined = (*(value != 0.0 for value in conductors), True)
    return (
        row.first,
        row.second,
        *(_tables.short(value, 4) if value else "-" for value in conductors),
        # The sum with zero is for not writing -0.00.
        *(f"{round(q, 2) + 0.0:.2f}" if one else "-" for q, one in zip(heat, joined, strict=True)),
    )
