"""What the interpreter needs from a thermal model.

The interpreter resolves a name to a local variable first; what is left goes to
a :class:`ModelView`.  :mod:`.entities` implements it on a pycanha
:class:`~pycanha.ThermalModel`; tests and other front ends can provide their
own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ftypes import Value
    from .storage import FArray, Ref

__all__ = ["ModelView", "Network", "NodeStatus", "NodeTable"]


class ModelView(Protocol):
    """The model names an operations block can reach."""

    def lookup(self, name: str) -> Ref | FArray | None:
        """A bare name: a node entity (``T12``), a constant, or a whole array.

        ``None`` when the model has no such name; a name the model refuses
        (a form it recognises but cannot provide) raises instead.
        """
        ...

    def lookup_applied(self, name: str, args: Sequence[Value]) -> Ref | None:
        """A reference with arguments that is not an array element:
        ``GL(1, 2)``, ``T10(5)``.  ``None`` when ``name`` is not such a form.
        """
        ...


@runtime_checkable
class NodeTable(Protocol):
    """The node list a model view offers to the routines working on node groups."""

    def node_numbers(self) -> Sequence[int]:
        """Every node number of the model, ascending."""
        ...

    def node_label(self, number: int) -> str | None:
        """The label of a node; ``None`` when the view holds no labels."""
        ...


@runtime_checkable
class Network(Protocol):
    """The conductors a model view offers to the routines computing heat flows."""

    def couplings(self, kind: str) -> list[tuple[int, int, float]]:
        """Every ``kind`` (``"GL"``, ``"GR"``) conductor as (node, node, value)."""
        ...


@runtime_checkable
class NodeStatus(Protocol):
    """Node status as ESATAN names it: ``"D"`` diffusive, ``"B"`` boundary."""

    def node_status(self, number: int) -> str:
        """The status of a node."""
        ...

    def set_node_status(self, number: int, status: str) -> None:
        """Make a node diffusive (``"D"``) or a boundary (``"B"``)."""
        ...
