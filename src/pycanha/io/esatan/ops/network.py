"""The conductors between two sets of nodes, found without reading them all.

A block of reports asks for hundreds of heat flows between small node groups,
and a radiative network holds hundreds of thousands of conductors.
:class:`CouplingIndex` sorts the conductors of one kind by node once for a
network structure, so a request costs what the nodes asked for have attached,
and keeps what it finds: a report asks for the same flows at every output.
It holds no conductor value: values change between requests, and are read from
the network at each one.

:func:`joined_nodes` answers for any :class:`~.model.Network`: through the
view's own ``joined_nodes`` when it has one (as
:class:`~.entities.ThermalModelView` does) or its own ``conductors_between``,
otherwise by reading ``couplings``.  :func:`conductors_between` gives the same
as plain arrays.
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Collection

    from .model import Network

    type Conductors = tuple[np.ndarray, np.ndarray, np.ndarray]

__all__ = ["CouplingIndex", "Joined", "conductors_between", "joined_nodes"]

#: The most nodes and conductors of the requests an index keeps: some 50 MB.
KEPT = 1_000_000


class Joined:
    """The conductors between two sets of nodes, without their values.

    Conductor ``conductor[k]`` of the network joins node ``first[k]`` of the
    first set and node ``second[k]`` of the second.
    """

    def __init__(self, first: np.ndarray, second: np.ndarray, conductor: np.ndarray) -> None:
        for array in (first, second, conductor):
            array.flags.writeable = False  # Whoever asks again gets the same arrays.
        self.first, self.second, self.conductor = first, second, conductor

    @cached_property
    def ends(self) -> tuple[list[int], np.ndarray, np.ndarray]:
        """The nodes, each once, and the places among them of ``first`` and of ``second``."""
        nodes, place = np.unique(np.concatenate([self.first, self.second]), return_inverse=True)
        return nodes.tolist(), place[: len(self.first)], place[len(self.first) :]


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
        self._joined: dict[tuple[frozenset[int], frozenset[int]], Joined] = {}
        self._kept = 0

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
        found = self.joined(first, second)
        return found.first, found.second, found.conductor

    def joined(self, first: Collection[int], second: Collection[int]) -> Joined:
        """What :meth:`between` gives, kept for the next request of the same sets."""
        sets = frozenset(first), frozenset(second)
        found = self._joined.get(sets)
        if found is None:
            found = Joined(*self._between(*sets))
            size = len(sets[0]) + len(sets[1]) + len(found.first)
            if self._kept + size > KEPT:
                self._joined, self._kept = {}, 0
            if size <= KEPT:
                self._joined[sets] = found
                self._kept += size
        return found

    def _between(
        self, first: Collection[int], second: Collection[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    joined, values = joined_nodes(network, kind, first, second)
    return joined.first, joined.second, values


def joined_nodes(
    network: Network, kind: str, first: Collection[int], second: Collection[int]
) -> tuple[Joined, np.ndarray]:
    """The ``kind`` conductors between ``first`` and ``second``, and their present values."""
    own = getattr(network, "joined_nodes", None)
    if own is not None:
        found: tuple[Joined, np.ndarray] = own(kind, first, second)
        return found
    between = getattr(network, "conductors_between", None)
    if between is not None:
        i, j, values = between(kind, first, second)
        return Joined(np.array(i), np.array(j), np.arange(len(values))), values
    rows = network.couplings(kind)
    a, b = (np.array([row[end] for row in rows], dtype=np.int64) for end in (0, 1))
    values = np.array([row[2] for row in rows], dtype=np.float64)
    joined = CouplingIndex(a, b).joined(first, second)
    return joined, values[joined.conductor]
