"""Loads per node over a time line."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["NodeLoads"]


@dataclass(frozen=True, eq=False, kw_only=True)
class NodeLoads:
    """Absorbed power [W] per position (row) and node (column), read-only.

    ``time`` is the mission clock of the positions and ``nodes`` the node
    numbers of the columns. The arrays given are copied.
    """

    time: NDArray[np.float64]
    nodes: NDArray[np.int64]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        self._set(
            np.array(self.time, dtype=np.float64).reshape(-1),
            np.array(self.nodes, dtype=np.int64).reshape(-1),
            np.array(self.values, dtype=np.float64),
        )

    def _set(
        self, time: NDArray[np.float64], nodes: NDArray[np.int64], values: NDArray[np.float64]
    ) -> None:
        if values.shape != (time.size, nodes.size):
            msg = (
                f"values must be (positions, nodes) = ({time.size}, {nodes.size}), "
                f"got {values.shape}"
            )
            raise ValueError(msg)
        for name, arr in (("time", time), ("nodes", nodes), ("values", values)):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    @classmethod
    def _own(
        cls, time: NDArray[np.float64], nodes: NDArray[np.int64], values: NDArray[np.float64]
    ) -> NodeLoads:
        """Loads that take over an array made for them, without a copy (internal use)."""
        loads = object.__new__(cls)
        loads._set(
            np.array(time, dtype=np.float64).reshape(-1),
            np.array(nodes, dtype=np.int64).reshape(-1),
            np.asarray(values, dtype=np.float64),
        )
        return loads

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
