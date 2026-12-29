"""SLCRNC's forward step: the temperatures ESATAN starts a step's iterations from.

Before the iterations that solve a time step's end, ESATAN's ``SLCRNC`` takes
one point-implicit step from the start temperatures ``T°``; its records of
synthetic decks run in ESATAN-TMS 2026 give, to rounding, for a node ``i``
with capacitance ``C`` over a step ``dt``::

    P_i = (C_i / dt T°_i + Q_i + sum_j g_ij T°_j) / (C_i / dt + sum_j g_ij)

with ``Q`` the node's loads and ``g`` the conductors to its neighbours: ``GL``,
and for a radiative conductor ``GR sigma (T_i^2 + T_j^2)(T_i + T_j)`` at the
start temperatures (absolute: the deck's plus ``TABS``), the exchange
``GR sigma (T_j^4 - T_i^4)`` written as a conductance.  A node without
capacitance then balances its loads and its neighbours, the nodes with one
already at ``P``, in node order.  Boundary nodes keep their temperature.

:meth:`ForwardStep.apply` writes ``P`` into the model's temperatures, where
the ``$VARIABLES1`` of the first iteration reads it and pycanha's
Crank-Nicolson solver takes it as its first iterate; the step's start stays
what the solver stored before.  The layout of the network (node order, which
nodes move, the conductors' ends) is read again only when its structure
changes, and the conductors of each node without capacitance are looked up
again only when the layout or the set of those nodes does.  The values of the
conductors are read at every step, and their sums taken some thousands at a
time, which the processor holds in its cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

from pycanha.tmm import keys as node_keys

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .entities import ThermalModelView

__all__ = ["ForwardStep"]

_LOADS = ("QS", "QA", "QE", "QR", "QI")
_TABS = 273.15
_STEFAN = 5.6686e-8
#: How many conductors are summed at a time.
_TOGETHER = 8192


@dataclass(frozen=True)
class _Layout:
    """The nodes and the ends of every conductor, the ``linear`` conductive ones first."""

    numbers: NDArray[np.int64]
    moving: NDArray[np.bool_]
    i: NDArray[np.intp]
    j: NDArray[np.intp]
    linear: int


@dataclass(frozen=True)
class _Balances:
    """The conductors of the nodes without capacitance, grouped by node.

    ``groups`` has, for each of ``nodes`` in their order, the node, its part of
    ``conductances`` (a view) and the nodes at the other ends.  ``conductances``
    is what each step fills with the values of the conductors ``conductors``
    (positions in the network's list, the conductive ones first).
    """

    nodes: NDArray[np.intp]
    conductors: NDArray[np.intp]
    conductances: NDArray[np.float64]
    groups: list[tuple[int, NDArray[np.float64], NDArray[np.intp]]]

    @classmethod
    def of(
        cls, nodes: NDArray[np.intp], i: NDArray[np.intp], j: NDArray[np.intp], size: int
    ) -> _Balances:
        balanced = np.zeros(size, dtype=bool)
        balanced[nodes] = True
        from_i, from_j = np.flatnonzero(balanced[i]), np.flatnonzero(balanced[j])
        owners = np.concatenate((i[from_i], j[from_j]))
        order = np.argsort(owners, kind="stable")
        starts = np.append(np.searchsorted(owners[order], nodes), len(owners))
        conductors = np.concatenate((from_i, from_j))[order]
        others = np.concatenate((j[from_i], i[from_j]))[order]
        conductances = np.empty(len(conductors))
        groups = [
            (node, conductances[start:end], others[start:end])
            for node, (start, end) in zip(nodes.tolist(), pairwise(starts.tolist()), strict=True)
        ]
        return cls(nodes, conductors, conductances, groups)


def _sums(
    layout: _Layout,
    g: NDArray[np.float64],
    temps: NDArray[np.float64],
    absolute: NDArray[np.float64],
    stefan: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """At each node, the sum of its conductances and that of each times the
    temperature at the other end.

    ``g`` holds the values of the conductors, and of the radiative ones their
    conductances at the ``absolute`` temperatures when this returns.
    """
    size, count, linear = len(layout.numbers), len(g), layout.linear
    # The conductors that have the node first, and those that have it second.
    total, weighted = np.zeros((2, size)), np.zeros((2, size))
    cuts = [*range(0, linear, _TOGETHER), *range(linear, count, _TOGETHER), count]
    for start, end in pairwise(cuts):
        i, j, part = layout.i[start:end], layout.j[start:end], g[start:end]
        if start >= linear:
            t_i, t_j = absolute[i], absolute[j]
            part *= stefan
            part *= t_i * t_i + t_j * t_j
            part *= t_i + t_j
        from_j, from_i = part * temps[j], part * temps[i]
        with np.errstate(all="ignore"):  # a diverged step is told by its temperatures
            np.add.at(total[0], i, part)
            np.add.at(total[1], j, part)
            np.add.at(weighted[0], i, from_j)
            np.add.at(weighted[1], j, from_i)
    return total[0] + total[1], weighted[0] + weighted[1]


class ForwardStep:
    """The forward step of one model, its layout kept while the structure stays."""

    def __init__(self) -> None:
        self._key: object = None
        self._layout: _Layout | None = None
        self._balances: _Balances | None = None

    def _layout_of(self, tmm: Any) -> _Layout:
        versions = getattr(tmm, "structure_versions", None)
        key = versions() if callable(versions) else None
        if self._layout is not None and key is not None and key == self._key:
            return self._layout
        # Nodes by key: a node of ROOT by its number (pycanha.tmm.keys).
        numbers = np.array(sorted(node_keys.keys(tmm)), dtype=np.int64)
        boundary = pcc.tmm.NodeType.BOUNDARY
        moving = np.array(
            [node_keys.node_type(tmm, int(n)) != boundary for n in numbers], dtype=bool
        )
        linear, radiative = (
            node_keys.coupling_keys(couplings)[:2]
            for couplings in (tmm.conductive_couplings, tmm.radiative_couplings)
        )
        i, j = (
            np.searchsorted(numbers, np.concatenate(k)) for k in zip(linear, radiative, strict=True)
        )
        self._key, self._layout = key, _Layout(numbers, moving, i, j, len(linear[0]))
        self._balances = None
        return self._layout

    def _balances_of(self, nodes: NDArray[np.intp], layout: _Layout) -> _Balances:
        """The conductors of ``nodes``, kept until the layout or the nodes change."""
        if self._balances is None or not np.array_equal(self._balances.nodes, nodes):
            self._balances = _Balances.of(nodes, layout.i, layout.j, len(layout.numbers))
        return self._balances

    def predict(
        self, tmm: Any, step: float, *, offset: float, tabs: float = _TABS, stefan: float = _STEFAN
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """The node numbers that move and their forward-step temperatures, in the model's units.

        ``offset`` is what the model's temperatures add to the deck's (the
        model view's ``temperature_offset``), ``tabs`` and ``stefan`` the
        deck's ``TABS`` and ``STEFAN``.
        """
        layout = self._layout_of(tmm)
        numbers, kind = layout.numbers, pcc.tmm.NodeAttribute
        temps = node_keys.get_values(tmm, kind.T, numbers)
        capacity = node_keys.get_values(tmm, kind.C, numbers) / step
        loads = np.sum(
            [node_keys.get_values(tmm, getattr(kind, name), numbers) for name in _LOADS], axis=0
        )
        g = np.concatenate(
            [
                node_keys.coupling_values(couplings)
                for couplings in (tmm.conductive_couplings, tmm.radiative_couplings)
            ]
        )
        if len(g) != len(layout.i):
            raise ValueError("A ForwardStep serves one model: this one has other conductors.")
        total, weighted = _sums(layout, g, temps, temps - offset + tabs, stefan)
        result = temps.copy()
        diffusive = layout.moving & (capacity > 0.0)
        result[diffusive] = ((capacity * temps + loads + weighted) / (capacity + total))[diffusive]
        balances = self._balances_of(np.flatnonzero(layout.moving & (capacity <= 0.0)), layout)
        # "clip" because "raise" fills a copy first; every position is one of g.
        np.take(g, balances.conductors, out=balances.conductances, mode="clip")
        for node, conductances, others in balances.groups:  # in node order
            weight = np.add.reduce(conductances)
            if weight > 0.0:
                near = result[others]
                result[node] = (loads[node] + float(conductances @ near)) / weight
        return numbers[layout.moving], result[layout.moving]

    def apply(self, model: Any, view: ThermalModelView, step: float) -> None:
        """Write the forward step into the model's temperatures."""
        tmm = getattr(model, "tmm", model)
        control = view.control
        tabs = float(control.get("TABS", _TABS))
        stefan = float(control.get("STEFAN", _STEFAN))
        offset = view.temperature_offset
        numbers, temps = self.predict(tmm, step, offset=offset, tabs=tabs, stefan=stefan)
        node_keys.set_values(tmm, pcc.tmm.NodeAttribute.T, numbers, temps)
