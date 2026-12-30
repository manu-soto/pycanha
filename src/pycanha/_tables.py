"""What the tables of :mod:`pycanha.margins` and :mod:`pycanha.flows` share.

The nodes of a row written as text, the temperatures of a data model and the columns of
the printed text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    import pycanha_core as pcc
    from numpy.typing import NDArray

#: ``12``, ``100-110`` and the same of a submodel, ``panel:12``.
_NODES_RE = re.compile(r"(?:(?P<owner>.+):)?(?P<first>-?\d+)(?:-(?P<last>-?\d+))?")


class NodeRange(NamedTuple):
    """Nodes as written, the name of their submodel ("" for none) and their numbers."""

    text: str
    owner: str
    first: int
    last: int


def node_tokens(nodes: str | int | Sequence[int | str]) -> list[str]:
    """Each node or range of nodes of a text, a number or a sequence of either."""
    if isinstance(nodes, str):
        return nodes.split()
    return [str(node).strip() for node in (nodes if isinstance(nodes, Iterable) else [nodes])]


def parse_nodes(nodes: str | int | Sequence[int | str]) -> list[NodeRange]:
    """The nodes of a text such as ``"100-110 200 panel:5"``, or of a sequence of them."""
    found = []
    for text in node_tokens(nodes):
        match = _NODES_RE.fullmatch(text)
        if match is None:
            msg = f"{text!r} is not a node, such as 12, 100-110 or panel:12"
            raise ValueError(msg)
        first = int(match["first"])
        # The names of the submodels do not tell upper from lower case, and are kept in lower.
        owner = (match["owner"] or "").lower()
        found.append(NodeRange(text, owner, first, int(match["last"] or first)))
    if not found:
        msg = "it has no nodes"
        raise ValueError(msg)
    return found


def split_labels(labels: Sequence[str]) -> tuple[NDArray[np.str_], NDArray[np.int64]]:
    """The submodel ("" for none) and the number of nodes written ``"12"`` or ``"panel:12"``."""
    if not labels:  # numpy does not split none.
        return np.empty(0, dtype=np.str_), np.empty(0, dtype=np.int64)
    owners, _, numbers = np.strings.rpartition(np.array(labels, dtype=np.str_), ":")
    return owners, numbers.astype(np.int64)


class NodePlaces:
    """Finds nodes, given as :func:`split_labels` leaves them, by their number."""

    def __init__(self, owners: NDArray[np.str_], numbers: NDArray[np.int64]) -> None:
        names, inverse = np.unique(owners, return_inverse=True)
        order = np.lexsort((numbers, inverse))
        ends = np.searchsorted(inverse[order], np.arange(len(names) + 1))
        #: By submodel, the places of its nodes in the order of their numbers, and these.
        self._sorted = {
            str(name): (order[first:last], numbers[order[first:last]])
            for name, first, last in zip(names, ends[:-1], ends[1:], strict=True)
        }

    def find(self, ranges: Sequence[NodeRange]) -> tuple[NDArray[np.int64], str | None]:
        """The places, in order, of the nodes in any of the ranges.

        And the text of the first range without any, or None.
        """
        found = []
        for one in ranges:
            if one.owner not in self._sorted:
                return np.empty(0, dtype=np.int64), one.text
            places, numbers = self._sorted[one.owner]
            first = np.searchsorted(numbers, one.first, side="left")
            last = np.searchsorted(numbers, one.last, side="right")
            if first >= last:
                return np.empty(0, dtype=np.int64), one.text
            found.append(places[first:last])
        return np.unique(np.concatenate(found)).astype(np.int64), None


def stored_temperatures(
    data: pcc.tmm.DataModel, name: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The times of a data model and its temperatures, a row per time; ``name`` is for errors."""
    temperatures = np.asarray(data.T.values, dtype=np.float64)
    # The solver makes room for every time before it starts. One node tells which times to look at.
    if temperatures.size and not np.all(np.any(temperatures[temperatures[:, 0] == 0.0], axis=1)):
        msg = f"{name} has times at 0 K: was its run interrupted?"
        raise ValueError(msg)
    return np.asarray(data.T.times, dtype=np.float64), temperatures


def time_tolerance(time: float) -> float:
    """How far a stored time may be from ``time``: output times are sums of time steps."""
    return 1e-9 * max(1.0, abs(time))


def short(value: float, digits: int) -> str:
    """A number with that many significant digits, all the whole ones when it has more."""
    text = f"{value:.{digits}g}"
    return f"{value:.0f}" if "e+" in text else text


def aligned(lines: Sequence[Sequence[str]], left: Collection[int]) -> list[str]:
    """Rows of cells as text in columns, those of ``left`` aligned to the left."""
    widths = [max(map(len, column)) for column in zip(*lines, strict=True)]
    return [
        "  ".join(
            cell.ljust(width) if place in left else cell.rjust(width)
            for place, (cell, width) in enumerate(zip(line, widths, strict=True))
        ).rstrip()
        for line in lines
    ]
