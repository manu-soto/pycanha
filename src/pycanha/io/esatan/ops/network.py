"""The conductors between two sets of nodes, found without reading them all.

A block of reports asks for hundreds of heat flows between small node groups,
and a radiative network holds hundreds of thousands of conductors.
:class:`CouplingIndex` sorts the conductors of one kind by node once for a
network structure, so a request costs what the nodes asked for have attached.
It holds no conductor value: values change between requests, and are read from
the network at each one.

:func:`conductors_between` answers for any :class:`~.model.Network`: through
the view's own ``conductors_between`` when it has one (as
:class:`~.entities.ThermalModelView` does), otherwise by reading
``couplings``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Collection

    from .model import Network

    type Conductors = tuple[np.ndarray, np.ndarray, np.ndarray]

__all__ = ["CouplingIndex", "conductors_between"]


class CouplingIndex:
    """The conductors ``first[k] -- second[k]`` of a network, by node."""

    def __init__(self, first: np.ndarray, second: np.ndarray) -> None:
        ends = np.concatenate([first, second])
        # Every conductor is seen from both of its ends: the end k + count is
        # the second node of conductor k.
        self.count = len(first)
        self.nodes, place = np.unique(ends, return_inverse=True)
        self._order = np.argsort(place, kind="stable")
        self._starts = np.zeros(len(self.nodes) + 1, dtype=np.intp)
        np.cumsum(np.bincount(place, minlength=len(self.nodes)), out=self._starts[1:])
        self._other = np.roll(place, self.count)[self._order]

    def _places(self, nodes: Collection[int]) -> np.ndarray:
        """Where ``nodes`` are in :attr:`nodes`, without those that have no conductor."""
        wanted = np.unique(np.fromiter(nodes, dtype=np.int64, count=len(nodes)))
        place = np.searchsorted(self.nodes, wanted)
        inside = place < len(self.nodes)
        place, wanted = place[inside], wanted[inside]
        found: np.ndarray = place[self.nodes[place] == wanted]
        return found

    def between(
        self, first: Collection[int], second: Collection[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(i, j, k)``: conductor ``k`` joins node ``i`` of ``first`` and node
        ``j`` of ``second``.  A conductor with both nodes in both sets comes
        twice, once from each end."""
        places = self._places(first), self._places(second)
        degrees = [int((self._starts[p + 1] - self._starts[p]).sum()) for p in places]
        near = 0 if degrees[0] <= degrees[1] else 1  # go through the set with fewer conductors
        mine, wanted = places[near], places[1 - near]
        starts = self._starts[mine]
        lengths = self._starts[mine + 1] - starts
        run = np.arange(degrees[near]) + np.repeat(starts - (np.cumsum(lengths) - lengths), lengths)
        chosen = np.zeros(len(self.nodes), dtype=bool)
        chosen[wanted] = True
        keep = chosen[self._other[run]]
        here = self.nodes[np.repeat(mine, lengths)[keep]]
        there = self.nodes[self._other[run][keep]]
        conductor = self._order[run[keep]] % max(self.count, 1)
        return (here, there, conductor) if near == 0 else (there, here, conductor)


def conductors_between(
    network: Network, kind: str, first: Collection[int], second: Collection[int]
) -> Conductors:
    """``(i, j, value)`` arrays of the ``kind`` conductors between a node ``i``
    of ``first`` and a node ``j`` of ``second``; one with both nodes in both
    sets comes twice, once from each end."""
    own = getattr(network, "conductors_between", None)
    if own is not None:
        found: Conductors = own(kind, first, second)
        return found
    rows = network.couplings(kind)
    a, b = (np.array([row[end] for row in rows], dtype=np.int64) for end in (0, 1))
    values = np.array([row[2] for row in rows], dtype=np.float64)
    i, j, conductor = CouplingIndex(a, b).between(first, second)
    return i, j, values[conductor]
