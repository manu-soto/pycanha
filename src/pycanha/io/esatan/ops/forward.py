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
again only when the layout or the set of those nodes does.
"""

from __future__ import annotations

from dataclasses import dataclass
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
# Every key at or above this one is a node of a submodel (pycanha-core, submodels.hpp).
_FIRST_SUBMODEL_KEY = 2**48


@dataclass(frozen=True)
class _Layout:
    numbers: NDArray[np.int64]
    moving: NDArray[np.bool_]
    conductive: tuple[NDArray[np.intp], NDArray[np.intp]]
    radiative: tuple[NDArray[np.intp], NDArray[np.intp]]


@dataclass(frozen=True)
class _Balances:
    """The conductors of the nodes without capacitance, grouped by node.

    The group of ``nodes[n]`` is ``starts[n]:starts[n + 1]`` of ``conductors``
    (positions in the network's list, the conductive ones first) and of
    ``others`` (the node at the other end of each).
    """

    nodes: NDArray[np.intp]
    starts: NDArray[np.intp]
    conductors: NDArray[np.intp]
    others: NDArray[np.intp]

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
        return cls(nodes, starts, conductors, others)


def _values(nodes: Any, attribute: str, numbers: NDArray[np.int64]) -> NDArray[np.float64]:
    name = attribute if attribute in {"T", "C"} else attribute.lower()
    if numbers.size and int(numbers.max()) >= _FIRST_SUBMODEL_KEY:
        # Nodes of submodels, by key (pycanha.tmm.keys): one by one.
        return np.array([node_keys.get(nodes, name, int(k)) for k in numbers], dtype=np.float64)
    if hasattr(nodes, "get_values"):
        kind = getattr(pcc.tmm.NodeAttribute, attribute)
        return np.asarray(nodes.get_values(kind, numbers), dtype=np.float64)
    getter = getattr(nodes, f"get_{name}")  # pragma: no cover - older cores
    return np.array([float(getter(int(n))) for n in numbers], dtype=np.float64)  # pragma: no cover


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
        ends = []
        for couplings in (tmm.conductive_couplings, tmm.radiative_couplings):
            a, b, _ = node_keys.coupling_keys(couplings)
            ends.append((np.searchsorted(numbers, np.asarray(a)), np.searchsorted(numbers, b)))
        self._key, self._layout = key, _Layout(numbers, moving, ends[0], ends[1])
        self._balances = None
        return self._layout

    def _balances_of(
        self, nodes: NDArray[np.intp], i: NDArray[np.intp], j: NDArray[np.intp], size: int
    ) -> _Balances:
        """The conductors of ``nodes``, kept until the layout or the nodes change."""
        if self._balances is None or not np.array_equal(self._balances.nodes, nodes):
            self._balances = _Balances.of(nodes, i, j, size)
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
        nodes, numbers, size = tmm.nodes, layout.numbers, len(layout.numbers)
        temps = _values(nodes, "T", numbers)
        capacity = _values(nodes, "C", numbers) / step
        loads = np.sum([_values(nodes, name, numbers) for name in _LOADS], axis=0)
        absolute = temps - offset + tabs
        i_l, j_l = layout.conductive
        i_r, j_r = layout.radiative
        g_l = node_keys.coupling_keys(tmm.conductive_couplings)[2]
        g_r = node_keys.coupling_keys(tmm.radiative_couplings)[2]
        t_i, t_j = absolute[i_r], absolute[j_r]
        g_r = g_r * stefan * (t_i * t_i + t_j * t_j) * (t_i + t_j)
        i, j, g = np.concatenate((i_l, i_r)), np.concatenate((j_l, j_r)), np.concatenate((g_l, g_r))
        total = np.bincount(i, g, size) + np.bincount(j, g, size)
        weighted = np.bincount(i, g * temps[j], size) + np.bincount(j, g * temps[i], size)
        result = temps.copy()
        diffusive = layout.moving & (capacity > 0.0)
        result[diffusive] = ((capacity * temps + loads + weighted) / (capacity + total))[diffusive]
        balances = self._balances_of(np.flatnonzero(layout.moving & (capacity <= 0.0)), i, j, size)
        conductances = g[balances.conductors]
        ends = zip(balances.starts[:-1], balances.starts[1:], strict=True)
        for k, (start, end) in zip(balances.nodes, ends, strict=True):  # in node order
            weights = conductances[start:end]
            weight = weights.sum()
            if weight > 0.0:
                near = result[balances.others[start:end]]
                result[k] = (loads[k] + float(weights @ near)) / weight
        return numbers[layout.moving], result[layout.moving]

    def apply(self, model: Any, view: ThermalModelView, step: float) -> None:
        """Write the forward step into the model's temperatures."""
        tmm = getattr(model, "tmm", model)
        control = view.control
        tabs = float(control.get("TABS", _TABS))
        stefan = float(control.get("STEFAN", _STEFAN))
        offset = view.temperature_offset
        numbers, temps = self.predict(tmm, step, offset=offset, tabs=tabs, stefan=stefan)
        nodes = tmm.nodes
        if numbers.size and int(numbers.max()) >= _FIRST_SUBMODEL_KEY:
            for key, value in zip(numbers, temps, strict=True):
                node_keys.set_value(nodes, "T", int(key), float(value))
            return
        if hasattr(nodes, "set_values"):
            nodes.set_values(pcc.tmm.NodeAttribute.T, numbers, temps)
            return
        for number, value in zip(numbers, temps, strict=True):  # pragma: no cover - older cores
            nodes.set_T(int(number), float(value))
