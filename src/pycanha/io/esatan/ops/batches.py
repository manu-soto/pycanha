"""Simple assignments of a block that follow one another, run together.

The routine a radiative tool writes for ``$VARIABLES1`` gives every load of
every node in a statement of its own, thousands of them, at each iteration::

    QS101 = 12.5D0
    QA101 = INTCYC(TIMEM, ORBTIM, PA101, 1, PERIOD, 0.0D0)

A :class:`Stretch` is what follows one another in a statement list.  The
interpreter runs its statements one by one the first time; from then on, the
runs of simple ones among them are each a :class:`Batch`, which gives all
their values at the place of the first.  A statement is simple when

* its target is a load of a node (``QS``, ``QA``, ``QE``, ``QI``, ``QR``)
  that no expression of the data blocks gives or reads;
* its value is arithmetic of literals, or a call of ``INTERP`` or ``INTCYC``
  on arrays of the model with names or literals for the other arguments, none
  of them a node's.

No simple statement reads what another assigns, so they give the same values
together as one by one, to the last bit: the interpolation is the library's
own.  For the same reason a batch that has given nothing yet can leave its
statements to the interpreter.  It does whenever one of them would raise an
error or a diagnostic, or its names no longer are what they were.
"""

from __future__ import annotations

from operator import is_
from typing import TYPE_CHECKING, NamedTuple, TypeGuard

import numpy as np
import pycanha_core as pcc

from ....tmm import keys as node_keys
from . import ir
from .entities import NodeEntity, ThermalModelView
from .errors import OpsRuntimeError
from .interpolation import ON_TABLES, Tables
from .library import CallContext, Routine
from .storage import FArray

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from numpy.typing import NDArray

    from .ftypes import Value
    from .library import Library
    from .model import ModelView
    from .storage import CName, Ref

__all__ = ["Batch", "Calls", "Stretch", "stretches_of"]

#: The fewest statements worth a batch.
SHORTEST = 8

_LOADS = {name: getattr(pcc.tmm.NodeAttribute, name) for name in ("QS", "QA", "QE", "QI", "QR")}
_TABLE = 2
"""The argument of the interpolation routines that differs from call to call, ARRY."""


class _Simple(NamedTuple):
    """A simple statement: its target, the names in it, its value or the call that gives it."""

    line: int
    target: NodeEntity
    names: tuple[str, ...]
    """The target's first."""
    value: float = 0.0
    routine: Routine | None = None
    table: str = ""
    args: tuple[ir.Expr, ...] = ()


class Calls(NamedTuple):
    """The calls of a batch that differ only in their table."""

    routine: Routine
    args: tuple[ir.Expr, ...]
    """Of the first of them."""
    lines: list[int]
    where: NDArray[np.intp]
    """The places of their values among those of the batch."""
    tables: Tables


class Batch:
    """Simple statements that follow one another."""

    def __init__(self, stop: int, simple: list[_Simple], view: ThermalModelView) -> None:
        self.stop = stop
        """The index of the statement after them."""
        self.stale = False
        """Whether a name was found to be something else than when the batch was made."""
        self._view, self._version = view, view.names_version()
        self._nodes = simple[0].target.nodes
        self._names = frozenset(name.upper() for one in simple for name in one.names)
        # The arrays of the names in the calls; what is of none, as the routine's name, stays so.
        used = {name for one in simple for name in one.names[1:]}
        used |= {view.array_name(name) for name in used}  # In another case, it may be.
        self._arrays = {name: view.arrays.get(name) for name in used}
        # The values of all the statements; those of the literals stay.
        self._values = np.array([one.value for one in simple])
        entities: dict[str, list[int]] = {}
        alike: dict[object, list[int]] = {}
        for i, one in enumerate(simple):
            entities.setdefault(one.target.entity, []).append(i)
            if one.routine is not None:
                but_the_table = (one.routine.name, one.args[:_TABLE], one.args[_TABLE + 1 :])
                alike.setdefault(but_the_table, []).append(i)
        self._calls = [_calls(where, simple, view) for where in alike.values()]
        self._loads = [
            (
                _LOADS[entity],
                np.array(where),
                *node_keys.split_arrays([simple[i].target.number for i in where]),
            )
            for entity, where in entities.items()
        ]

    def run(
        self,
        model: ModelView | None,
        library: Library,
        local: Iterable[str],
        argument: Callable[[Calls, int], Ref | FArray | CName],
    ) -> bool:
        """Give the values of the statements; ``False``, and nothing done, to run them one by one.

        ``local`` are the names of the block that are not the model's, and
        ``argument`` gives an argument of the calls as the interpreter passes
        it, or raises if it would say something of one of them.
        """
        try:
            self.stale = not self._current(model, library)
            if self.stale or not self._names.isdisjoint(local):
                return False
            with _no_warnings():
                for calls in self._calls:
                    actuals = [
                        calls.tables if i == _TABLE else argument(calls, i)
                        for i in range(len(calls.args))
                    ]
                    name, line = calls.routine.name, calls.lines[0]
                    context = CallContext(name, line, "", model, _not_plain, _not_plain)
                    self._values[calls.where] = calls.routine.run(context, actuals)
        except Exception:  # Whatever it is, the interpreter raises it from its statement.
            return False
        values = self._values + 0.0  # -0.0 is stored as 0.0, as NodeEntity does.
        for load, where, numbers, submodels in self._loads:
            self._nodes.set_values(load, numbers, values[where], submodel=submodels)
        return True

    def _current(self, model: ModelView | None, library: Library) -> bool:
        """Whether the names are still what the batch was made from."""
        view = self._view
        return (
            model is view
            and view.names_version() == self._version
            and all(map(is_, map(view.arrays.get, self._arrays), self._arrays.values()))
            and all(library.get(calls.routine.name) is calls.routine for calls in self._calls)
        )


def _calls(where: list[int], simple: list[_Simple], view: ThermalModelView) -> Calls:
    first = simple[where[0]]
    assert first.routine is not None  # noqa: S101 - they are calls
    tables = Tables([view.arrays[view.array_name(simple[i].table)] for i in where])
    lines = [simple[i].line for i in where]
    return Calls(first.routine, first.args, lines, np.array(where), tables)


def _no_warnings() -> np.errstate:
    """An error for what numpy warns of, as it does of a statement's REAL numbers."""
    return np.errstate(over="raise", divide="raise", invalid="raise")


def _not_plain(code: str, message: str) -> None:
    """The routine has something to say about a statement: the interpreter runs it."""
    raise OpsRuntimeError(message, code=code)


class Stretch:
    """Assignments to names that follow one another, none but the first with a label."""

    def __init__(self, start: int, statements: tuple[ir.Stmt, ...]) -> None:
        self._start = start
        self._statements = statements
        self._reached = False
        self._batches: dict[int, Batch] | None = None

    def batches(
        self, model: ModelView | None, library: Library, evaluate: Callable[[ir.Expr], Value]
    ) -> dict[int, Batch]:
        """The batches by the index of their first statement, when the stretch is about to run.

        ``evaluate`` gives the value of an expression of literals.  A stretch
        that runs only once is not worth its batches.
        """
        if not self._reached:
            self._reached = True
            return {}
        if self._batches is None or any(batch.stale for batch in self._batches.values()):
            self._batches = self._found(model, library, evaluate)
        return self._batches

    def _found(
        self, model: ModelView | None, library: Library, evaluate: Callable[[ir.Expr], Value]
    ) -> dict[int, Batch]:
        found: dict[int, Batch] = {}
        if type(model) is not ThermalModelView:  # Another may give the names its own way.
            return found
        run: list[_Simple] = []
        for i, stmt in enumerate((*self._statements, ir.Continue()), self._start):
            simple = _simple(stmt, model, library, evaluate)
            if simple is not None:
                run.append(simple)
                continue
            if len(run) >= SHORTEST:
                found[i - len(run)] = Batch(i, run, model)
            run = []
        return found


def stretches_of(body: tuple[ir.Stmt, ...]) -> dict[int, Stretch]:
    """The stretches of a statement list that may hold a batch, by the index of their first."""
    found: dict[int, Stretch] = {}
    start = 0
    for i, stmt in enumerate((*body, ir.Continue())):
        assigns = isinstance(stmt, ir.Assign) and isinstance(stmt.target, ir.Name)
        if not assigns or stmt.label is not None:
            if i - start >= SHORTEST:
                found[start] = Stretch(start, body[start:i])
            start = i if assigns else i + 1
    return found


def _simple(
    stmt: ir.Stmt, view: ThermalModelView, library: Library, evaluate: Callable[[ir.Expr], Value]
) -> _Simple | None:
    """What a batch needs of ``stmt``; ``None`` if it is not simple."""
    if not isinstance(stmt, ir.Assign) or not isinstance(stmt.target, ir.Name):
        return None
    name, value = stmt.target.name, stmt.value
    try:
        target = view.lookup(name)
        if not isinstance(target, NodeEntity) or target.entity not in _LOADS or target.note:
            return None
        if _of_literals(value):
            with _no_warnings():
                return _Simple(stmt.line, target, (name,), float(evaluate(value)))
        if isinstance(value, ir.Apply):
            simple = _Simple(stmt.line, target, (name,))
            return _interpolated(simple, value, view, library)
    except Exception:  # The interpreter raises it.
        return None
    return None


def _interpolated(
    simple: _Simple, value: ir.Apply, view: ThermalModelView, library: Library
) -> _Simple | None:
    """``simple`` with the call that gives the load; ``None`` if that is not simple."""
    routine = library.get(value.name)
    if routine is None or routine not in ON_TABLES or view.lookup(value.name) is not None:
        return None
    args = [arg for arg in value.args if isinstance(arg, ir.Name) or _of_literals(arg)]
    used = [arg.name for arg in args if isinstance(arg, ir.Name)]
    # A name the model does not have is a local of the block; that of a node may be a load.
    if len(args) < len(value.args) or any(
        isinstance(view.lookup(one), NodeEntity | None) for one in used
    ):
        return None
    table = args[_TABLE]
    if not isinstance(table, ir.Name) or not isinstance(view.lookup(table.name), FArray):
        return None
    names = (*simple.names, value.name, *used)
    return simple._replace(names=names, routine=routine, table=table.name, args=tuple(args))


def _of_literals(expr: ir.Expr | ir.Slice) -> TypeGuard[ir.Expr]:
    """Whether ``expr`` is arithmetic of numbers written in the statement."""
    if isinstance(expr, ir.IntConst | ir.RealConst):
        return True
    if isinstance(expr, ir.Unary):
        return expr.op in ("+", "-") and _of_literals(expr.operand)
    if isinstance(expr, ir.Binary):
        return (
            expr.op in ("+", "-", "*", "/", "**")
            and _of_literals(expr.left)
            and _of_literals(expr.right)
        )
    return False
