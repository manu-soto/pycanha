"""What a model's operations blocks ask for that cannot be run, found without running them.

A block refuses an unsupported construct when it reaches it, which may be
hours into a solution, and stops at the first one.  :func:`check` goes
through every block, and every routine of ``$SUBROUTINES`` they can call,
and returns all of them at once, with the errors that need no values to be
seen: a node or a conductor that does not exist, a routine nobody defines, a
call with the wrong number of arguments.

It asks the same places the interpreter asks -- the model view, the library,
the solvers' own refusals -- so a construct is named the same way here and
there.  A statement is checked whether or not the run would reach it.  What
depends on values is left to the run: a conductor between nodes given by
variables, an argument's type, a control constant given by an expression.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from . import ir
from .errors import OpsError, OpsRuntimeError, OpsUnsupportedError
from .fortran_intrinsics import INTRINSICS
from .ftypes import FType
from .interpreter import refuse_known_name, submodel_designator
from .library import Param
from .run import TRANSIENT_SOLVERS_REFUSED, refused_control, refused_solver
from .storage import Constant, FArray

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from .entities import ThermalModelView
    from .ftypes import Value
    from .interpreter import Interpreter
    from .subroutines import UserRoutine

__all__ = ["check"]

#: Conductor kinds a model never holds, whatever nodes they join.
_NEVER_HELD = frozenset({"GF", "GV", "GP", "M"})
_CONDUCTORS = frozenset({"GL", "GR"})


def check(
    interpreter: Interpreter,
    view: ThermalModelView,
    blocks: Iterable[ir.Block],
    routines: Sequence[UserRoutine] = (),
) -> list[OpsError]:
    """Every construct of ``blocks`` that ``interpreter`` cannot run, in reading order.

    ``view`` is the interpreter's model; ``routines`` are those of the model's
    ``$SUBROUTINES``, already defined in the interpreter, and are checked when
    a block can reach them.  An :class:`~.errors.OpsUnsupportedError` is
    something a deck may ask and this package does not do; any other error is
    a mistake of the deck.
    """
    preflight = _Preflight(interpreter, view, routines)
    return preflight.run(list(blocks))


class _Preflight:
    def __init__(
        self, interpreter: Interpreter, view: ThermalModelView, routines: Sequence[UserRoutine]
    ) -> None:
        self.interpreter = interpreter
        self.view = view
        self.library = interpreter.library
        self.routines = {routine.name.upper(): routine for routine in routines}
        #: The routines found called, in the order they are checked.
        self.reached: list[str] = []
        #: What is wrong with each bare name looked up so far.
        self.names: dict[str, OpsError | None] = {}

    def run(self, blocks: Sequence[ir.Block]) -> list[OpsError]:
        found = [error for block in blocks for error in self._block(block, frozenset())]
        for name in self.reached:  # It grows as the routines call others.
            routine = self.routines[name]
            if routine.fortran:
                error = OpsUnsupportedError(
                    "LANG = FORTRAN routine",
                    f"{routine.name} is written in Fortran, whose names are not the model's",
                )
                found.append(error.at(routine.line, routine.body.source))
                continue
            own = [*routine.params, *([routine.name] if routine.function else [])]
            found += self._block(routine.body, frozenset(name.upper() for name in own))
        return found + self._deck_controls(blocks)

    def _block(self, block: ir.Block, bound: frozenset[str]) -> Iterator[OpsError]:
        """The errors of one block; ``bound`` are a routine's dummies and its result."""
        local = bound | _declared(block)
        for stmt in block.statements():
            for error in self._statement(stmt, local, bound):
                yield error.at(stmt.line, block.source)

    def _statement(
        self, stmt: ir.Stmt, local: frozenset[str], bound: frozenset[str]
    ) -> Iterator[OpsError]:
        if isinstance(stmt, ir.Refused):
            yield OpsUnsupportedError(stmt.construct)
        elif isinstance(stmt, ir.Declaration):
            yield from self._declaration(stmt, bound)
        elif isinstance(stmt, ir.Call):
            yield from self._call(stmt.name, stmt.args, stmt.line, as_function=False)
        elif isinstance(stmt, ir.Assign) and isinstance(stmt.target, ir.Name):
            # A control constant given a literal with which SLCRNC does not run.
            given = _constant(stmt.value)
            if given is not None:
                yield from _some(refused_control(stmt.target.name.upper(), given.value))
        for expr in _expressions(stmt):
            if isinstance(expr, ir.Name) and expr.name.upper() not in local:
                yield from _some(self._name(expr.name))
            elif isinstance(expr, ir.Apply) and expr.name.upper() not in local:
                yield from self._apply(expr, stmt.line)

    # -- names -----------------------------------------------------------------

    def _name(self, name: str) -> OpsError | None:
        """Why the model refuses ``name``; one it does not know is a new local variable."""
        if name not in self.names:
            self.names[name] = _error_of(lambda: self.view.lookup(name))
        return self.names[name]

    def _declaration(self, stmt: ir.Declaration, bound: frozenset[str]) -> Iterator[OpsError]:
        for item in stmt.items:
            if item.name.upper() in bound or self._name(item.name) is not None:
                continue
            if self.view.lookup(item.name) is not None:
                yield OpsUnsupportedError(
                    "local declaration of a model name",
                    f"{item.name} is a model name; declaring it as a local is refused",
                )

    def _apply(self, expr: ir.Apply, line: int) -> Iterator[OpsError]:
        """``name(args)``, in the order the interpreter resolves it."""
        name, key = expr.name, expr.name.upper()
        error = self._name(name)
        if error is not None:
            yield error
            return
        found = self.view.lookup(name)
        if isinstance(found, FArray) or (found is not None and found.ftype is FType.CHARACTER):
            return  # An array element or a substring.
        if key in INTRINSICS:
            return
        if key in self.routines or key in self.library:
            yield from self._call(name, expr.args, line, as_function=True)
            return
        args = [] if key in _NEVER_HELD else _constants(expr.args)
        if args is None:
            if found is not None or key in _CONDUCTORS:
                return  # A node or a conductor given by a variable: the run finds it.
            args = []
        yield from _some(_error_of(partial(self._applied, name, args)))

    def _applied(self, name: str, args: Sequence[Value]) -> None:
        """Read the conductor or node ``name(args)`` once."""
        found = self.view.lookup_applied(name, args)
        if found is None:
            refuse_known_name(name)
            msg = f"{name}(...) is not an array, a function or a model reference"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NAME")
        found.get()

    # -- calls -----------------------------------------------------------------

    def _call(
        self, name: str, args: Sequence[ir.Expr | ir.Slice], line: int, *, as_function: bool
    ) -> Iterator[OpsError]:
        key = name.upper()
        user = self.routines.get(key)
        if user is not None:
            if key not in self.reached:
                self.reached.append(key)
        elif key in TRANSIENT_SOLVERS_REFUSED:
            yield refused_solver(key)
            return
        routine = self.library.get(key)
        if routine is None:
            msg = f"CALL {name}: no such routine in the library or the model"
            unknown = OpsRuntimeError(msg, code="OPS_UNKNOWN_ROUTINE")
            yield _error_of(lambda: refuse_known_name(name)) or unknown
            return
        yield from _some(_error_of(lambda: routine.check_call(len(args), as_function=as_function)))
        params = routine.params if user is None else user.param_types()
        for i, (arg, param) in enumerate(zip(args, params, strict=False)):
            where = f"argument {i + 1} of {routine.name}"
            given = _constant(arg)
            if param is Param.CNAME:
                yield from _some(_error_of(partial(submodel_designator, arg, where)))
            elif given is not None and isinstance(param, FType):
                bind = partial(self.interpreter.bind_argument, given, param, where, line)
                yield from _some(_error_of(bind))

    def _deck_controls(self, blocks: Sequence[ir.Block]) -> list[OpsError]:
        """The ``$CONTROL`` constants SLCRNC does not run with, if a block calls it.

        One that a block assigns is left to that statement.
        """
        bodies = [*blocks, *(self.routines[name].body for name in self.reached)]
        statements = [stmt for body in bodies for stmt in body.statements()]
        if not any(isinstance(s, ir.Call) and s.name.upper() == "SLCRNC" for s in statements):
            return []
        assigned = {
            s.target.name.upper()
            for s in statements
            if isinstance(s, ir.Assign) and isinstance(s.target, ir.Name)
        }
        found = [
            refused_control(name, value)
            for name, value in self.view.control.items()
            if name not in assigned
        ]
        return [error for error in found if error is not None]


def _some(error: OpsError | None) -> list[OpsError]:
    return [] if error is None else [error]


def _error_of(action: Callable[[], object]) -> OpsError | None:
    try:
        action()
    except OpsError as error:
        return error
    return None


def _declared(block: ir.Block) -> frozenset[str]:
    """The names a block declares, or gives a value with PARAMETER."""
    names: set[str] = set()
    for stmt in block.statements():
        if isinstance(stmt, ir.Declaration):
            names.update(item.name.upper() for item in stmt.items)
        elif isinstance(stmt, ir.Parameter):
            names.update(name.upper() for name, _ in stmt.items)
    return frozenset(names)


def _expressions(node: Any) -> Iterator[ir.Expr]:
    """Every name and reference in the expressions of a statement, not of those it holds."""
    if isinstance(node, tuple):
        for item in node:
            if not isinstance(item, ir.Stmt):
                yield from _expressions(item)
        return
    if isinstance(node, ir.Name | ir.Apply):
        yield node
    if is_dataclass(node):
        for one in fields(node):
            yield from _expressions(getattr(node, one.name))


def _constants(args: Sequence[ir.Expr | ir.Slice]) -> list[Value] | None:
    """The values of ``args`` when all of them are literals."""
    found = [given.value for arg in args if (given := _constant(arg)) is not None]
    return found if len(found) == len(args) else None


def _constant(expr: ir.Expr | ir.Slice) -> Constant | None:
    """A literal, with its sign if it has one, as the constant a routine is passed."""
    if isinstance(expr, ir.IntConst):
        return Constant(expr.value, FType.INTEGER)
    if isinstance(expr, ir.RealConst):
        value = float(expr.text.upper().replace("D", "E"))
        return Constant(value, FType.DOUBLE if expr.double else FType.REAL)
    if isinstance(expr, ir.CharConst):
        return Constant(expr.value, FType.CHARACTER)
    if isinstance(expr, ir.LogicalConst):
        return Constant(expr.value, FType.LOGICAL)
    if isinstance(expr, ir.Unary) and expr.op in "+-":
        given = _constant(expr.operand)
        if given is not None and not isinstance(given.value, str | bool):
            return given if expr.op == "+" else Constant(-given.value, given.ftype)
    return None
