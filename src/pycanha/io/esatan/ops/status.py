"""Node status: ``STATST`` and ``STATRP``.

``STATST('N12', 'B')`` makes node 12 a boundary node, ``STATST('N12', 'D')``
a diffusive one again; ``STATRP('N12')`` returns ``'D'`` or ``'B'``.  The
node keeps its values; the network's structure changes, which a solver set up
before must notice (pycanha's ``structure_version``).  Setting the status a
node already has is no error.  A GL or GR conductor of the model is ``'ON'``
(``STATRP('GL(1,2)')``, as ESATAN returns for a conductor in use), and
setting it ON does nothing.

Refused by name: inactive status ``'X'``, the fluid statuses, a conductor
set OFF, and entities named through a submodel.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .library import Routine
from .model import NodeStatus
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ftypes import Value
    from .library import CallContext
    from .storage import CName, FArray

__all__ = ["ROUTINES"]

_NODE_RE = re.compile(r"\s*N\s*([0-9]+)\s*", re.IGNORECASE)
_CONDUCTOR_RE = re.compile(
    r"\s*(GL|GR)\s*\(\s*([0-9]+)\s*,\s*([0-9]+)\s*(?:,\s*([0-9]+)\s*)?\)\s*", re.IGNORECASE
)
_FLUID_STATUSES = frozenset({"F", "J", "R", "K", "H"})


def _text(arg: Ref | FArray | CName) -> str:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a CHARACTER argument")
    return str(arg.get())


def _conductor(context: CallContext, zent: str) -> bool:
    """True when ``zent`` names a GL or GR conductor of the model (which is ON)."""
    match = _CONDUCTOR_RE.fullmatch(zent)
    if match is None or context.model is None:
        return False
    kind, first, second, sequence = match.groups()
    args: list[Value] = [int(first), int(second)]
    if sequence is not None:
        args.append(int(sequence))
    return context.model.lookup_applied(kind.upper(), args) is not None


def _node(context: CallContext, zent: str) -> tuple[NodeStatus, int]:
    model = context.model
    if not isinstance(model, NodeStatus):
        raise OpsUnsupportedError(
            "node status without a model view that sets it",
            f"{context.name} needs a model view that holds node status",
        )
    match = _NODE_RE.fullmatch(zent)
    if match is not None:
        return model, int(match.group(1))
    text = zent.strip().upper()
    if ":" in text:
        construct = "submodel reference"
    elif text.startswith(("G", "M")):
        construct = "conductor or submodel status"
    else:
        msg = f"{context.name}: {zent!r} does not name a node (N12)"
        raise OpsRuntimeError(msg, code="OPS_CALL")
    raise OpsUnsupportedError(construct, f"{context.name}({zent!r}) is not supported")


def _statst(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    status = _text(args[1]).strip().upper()
    if _conductor(context, _text(args[0])):
        if status == "ON":  # pycanha's conductors are always on
            return
        raise OpsUnsupportedError(
            f"conductor status {status}", f"conductor status {status!r} is not held by pycanha"
        )
    model, number = _node(context, _text(args[0]))
    if status in {"D", "B"}:
        model.set_node_status(number, status)
        return
    if status == "X" or status in _FLUID_STATUSES:
        raise OpsUnsupportedError(
            f"node status {status}", f"node status {status!r} is not held by pycanha"
        )
    msg = f"STATST: {status!r} is not a node status"
    raise OpsRuntimeError(msg, code="OPS_CALL")


def _statrp(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    if _conductor(context, _text(args[0])):
        return "ON "
    model, number = _node(context, _text(args[0]))
    return model.node_status(number).ljust(3)  # STATRP is CHARACTER*3


_C = FType.CHARACTER

#: The status routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("STATST", (_C, _C), _statst, doc="Set a node's status"),
    Routine("STATRP", (_C,), _statrp, result=_C, doc="A node's status"),
)
