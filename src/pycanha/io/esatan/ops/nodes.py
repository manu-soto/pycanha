"""Internal node numbers: ``INTNOD`` and the node identifiers ``Dn``.

ESATAN numbers the nodes of a model internally from 1: in ascending order of
their user numbers, whatever the order of their definitions and whether they
are diffusive or boundary nodes (ESATAN-TMS 2026 gives nodes defined as 20,
5 (boundary), 10, 1 the internal numbers 4, 2, 3, 1).  Routines that take a
node reference (``GETGL``, ``SETGR``, ``FLUXL``...) take this number, which a
block writes either as ``INTNOD(CURRENT, n)`` or as the node identifier
``Dn``; ``Dn`` is also a plain INTEGER value in an expression.  ``Bn`` and
``Xn`` name node ``n`` as well, whatever its type: ESATAN-TMS 2026 gives the
same number for ``B5`` and ``D5`` of a boundary node, and for ``D10``,
``B10`` and ``X10`` of a diffusion node.

``INTNOD(CNAME, NODE)`` returns the internal number of user node ``NODE``,
and 0 for a number that is not a node of the model, without a message, as
ESATAN-TMS does.  The submodel designator is that of :mod:`.groups`.
"""

from __future__ import annotations

import bisect
from typing import TYPE_CHECKING

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .library import Param, Routine
from .model import NodeTable
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .ftypes import Value
    from .library import CallContext
    from .storage import CName, FArray

__all__ = ["ROUTINES", "internal_number", "node_table", "user_number"]


def internal_number(numbers: Sequence[int], number: int) -> int:
    """The internal number of user node ``number`` among the ascending
    ``numbers``; 0 when it is not one of them."""
    position = bisect.bisect_left(numbers, number)
    if position < len(numbers) and numbers[position] == number:
        return position + 1
    return 0


def user_number(numbers: Sequence[int], internal: int) -> int | None:
    """The user number of the node with internal number ``internal``; ``None``
    when no node has it."""
    if not 1 <= internal <= len(numbers):
        return None
    return numbers[internal - 1]


def node_table(context: CallContext) -> NodeTable:
    """The calling block's model view, which must list its nodes."""
    model = context.model
    if not isinstance(model, NodeTable):
        raise OpsUnsupportedError(
            "node references without a node table",
            f"{context.name} needs a model view that lists its nodes",
        )
    return model


def node_places(table: NodeTable) -> Sequence[int]:
    """The nodes in the order of their internal numbers.

    An inactive node has its place too, in a view that knows them.
    """
    places: Callable[[], Sequence[int]] = getattr(table, "node_places", table.node_numbers)
    return places()


def node_name(table: object, number: int) -> str:
    """A node as a report names it: its number, or ``panel:3`` for one of a submodel."""
    name: Callable[[int], str] = getattr(table, "node_name", str)
    return name(number)


def _integer(arg: Ref | FArray | CName) -> int:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected an INTEGER argument")
    return int(arg.get())


def _intnod(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    return internal_number(node_places(node_table(context)), _integer(args[1]))


#: The node-numbering routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine(
        "INTNOD",
        (Param.CNAME, FType.INTEGER),
        _intnod,
        result=FType.INTEGER,
        doc="Internal node number",
    ),
)
