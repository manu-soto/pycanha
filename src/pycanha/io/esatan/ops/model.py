"""What the interpreter needs from a thermal model.

The interpreter resolves a name to a local variable first; what is left goes to
a :class:`ModelView`.  :mod:`.entities` implements it on a pycanha
:class:`~pycanha.ThermalModel`; tests and other front ends can provide their
own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ftypes import Value
    from .storage import FArray, Ref

__all__ = ["ModelView"]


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
