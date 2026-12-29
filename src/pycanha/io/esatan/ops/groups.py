"""Node groups and the routines working on them: ``GRPSUM``, ``GRPAVE``,
``GRPMIN``, ``GRPMAX`` and ``SETNDR``.

A group (ESATAN's ``ZLABEL`` argument) is one of:

* a single blank: every node of the model;
* ``'#'`` followed by node numbers and ranges, ``'#1-5, 12'``: the nodes of
  the model among them (a number with no node selects nothing);
* any other text: the nodes whose label holds it.  Labels come from the deck
  (:class:`~.entities.ThermalModelView` ``labels``); without them such a
  group is refused.

The submodel designator (``CNAME``) may be ``CURRENT``, the whole model, or
``ONLY`` in a model without submodels, where it is the same; submodel parts of
a list (``'#sub:1-5'``) and node aliases in a list are refused.  The entity
(``ZENT``) is a node entity the model view holds (``T``, ``C``, ``QI``...).  As
a run of ESATAN-TMS 2026 shows: ``GRPAVE`` is the plain mean over the nodes,
boundary nodes included; a group that selects no node gives NaN for the four functions, with a
warning (ESATAN reports a failure and goes on), and ``SETNDR`` on it sets
nothing.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .library import Param, Routine
from .model import NodeTable
from .nodes import values_together
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .ftypes import Value
    from .library import CallContext
    from .model import ModelView
    from .storage import CName, FArray

__all__ = ["ROUTINES", "group_nodes"]

_ITEM_RE = re.compile(r"\s*([0-9]+)\s*(?:-\s*([0-9]+)\s*)?")


def group_nodes(table: NodeTable, zlabel: str) -> list[int]:
    """The node numbers a ``ZLABEL`` group selects, ascending."""
    numbers = table.node_numbers()
    text = zlabel.strip()
    if not text:
        return list(numbers)
    if text.startswith("#"):
        return _listed(numbers, text[1:], zlabel)
    labels = {n: table.node_label(n) for n in numbers}
    if any(label is None for label in labels.values()):
        raise OpsUnsupportedError(
            "node group by label",
            f"group {zlabel!r} selects by node label, and the model view holds no labels",
        )
    # A CHARACTER variable holding the group is padded with blanks; they do
    # not belong to the text searched for.
    return [n for n in numbers if zlabel.rstrip() in (labels[n] or "")]


def _listed(numbers: Sequence[int], text: str, zlabel: str) -> list[int]:
    wanted: set[int] = set()
    for part in text.split(";"):
        if ":" in part:
            raise OpsUnsupportedError("submodel reference", f"group {zlabel!r} names a submodel")
        for item in part.split(","):
            match = _ITEM_RE.fullmatch(item)
            if match is None:
                raise OpsUnsupportedError(
                    "node alias in a group",
                    f"{item.strip()!r} in group {zlabel!r} is not a node number or range",
                )
            first = int(match.group(1))
            last = int(match.group(2)) if match.group(2) else first
            low, high = min(first, last), max(first, last)
            wanted.update(numbers[bisect_left(numbers, low) : bisect_right(numbers, high)])
    return sorted(wanted)


def _text(arg: Ref | FArray | CName) -> str:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a CHARACTER argument")
    return str(arg.get())


def _group(context: CallContext, zlabel: str) -> tuple[ModelView, list[int]]:
    model = context.model
    if model is None or not isinstance(model, NodeTable):
        raise OpsUnsupportedError(
            "node groups without a node table",
            f"{context.name} needs a model view that lists its nodes",
        )
    return model, group_nodes(model, zlabel)


def _members(context: CallContext, model: ModelView, entity: str, numbers: list[int]) -> list[Ref]:
    refs: list[Ref] = []
    for number in numbers:
        found = model.lookup(f"{entity}{number}")
        if not isinstance(found, Ref):
            msg = f"{context.name}: {entity!r} is not a node entity"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NAME")
        refs.append(found)
    return refs


def _statistic(reduce: Callable[[list[float]], float]) -> Callable[..., Value]:
    def run(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
        zlabel, entity = _text(args[0]), _text(args[1]).strip().upper()
        model, numbers = _group(context, zlabel)
        values = values_together(model, entity, numbers)
        if values is None:
            refs = _members(context, model, entity, numbers)
            values = [float(ref.get()) for ref in refs]
        if not values:
            # ESATAN returns its undefined value, reports a failure and goes on.
            context.warn("OPS_EMPTY_GROUP", f"group {zlabel!r} selects no node: NaN")
            return math.nan
        return reduce(values)

    return run


def _setndr(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    zlabel, value = _text(args[0]), args[2]
    if not isinstance(value, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("SETNDR needs a value")
    entity = _text(args[1]).strip().upper()
    model, numbers = _group(context, zlabel)
    members = _members(context, model, entity, numbers)
    if not members:  # ESATAN sets nothing and says nothing
        context.note("OPS_EMPTY_GROUP", f"group {zlabel!r} selects no node")
    for ref in members:
        ref.set(value.get())


_C, _D, _N = FType.CHARACTER, FType.DOUBLE, Param.CNAME

#: The node-group routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("GRPSUM", (_C, _C, _N), _statistic(sum), result=_D, doc="Sum over a group"),
    Routine(
        "GRPAVE",
        (_C, _C, _N),
        _statistic(lambda v: sum(v) / len(v)),
        result=_D,
        doc="Mean over a group",
    ),
    Routine("GRPMIN", (_C, _C, _N), _statistic(min), result=_D, doc="Minimum over a group"),
    Routine("GRPMAX", (_C, _C, _N), _statistic(max), result=_D, doc="Maximum over a group"),
    Routine("SETNDR", (_C, _C, _D, _N), _setndr, doc="Set an entity over a group"),
)
