"""What a model's operations blocks ask for that cannot be run, found without running them.

A block refuses an unsupported construct when it reaches it, which may be
hours into a solution, and stops at the first one.  :func:`check` goes
through every block, and every routine of ``$SUBROUTINES`` they can call,
and returns all of them at once, with the errors that need no values to be
seen: a node or a conductor that does not exist, a routine nobody defines, a
call with the wrong number of arguments, a literal index out of its array.

It asks the same places the interpreter asks -- the model view, the library,
the solvers' own refusals -- so a construct is named the same way here and
there.  A statement is checked whether or not the run would reach it.  What
depends on values is left to the run: a conductor between nodes given by
variables, the type of an argument or a DO bound that is not a literal, a
control constant a block assigns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from ..attributes import ESATAN_NODE_ATTRS
from . import ir
from .entities import Conductor, NodeEntity
from .errors import OpsError, OpsRuntimeError, OpsUnsupportedError
from .fortran_intrinsics import INTRINSICS
from .ftypes import FType, implicit_type
from .heaters import DEFINITIONS, NODE_LISTS, nodes_of
from .interpreter import (
    refuse_known_name,
    refused_in_submodel,
    submodel_designator,
    whole_model_array,
)
from .library import Param
from .run import (
    TIME_CONTROLS,
    TRANSIENT_SOLVERS_REFUSED,
    damping,
    refused_control,
    refused_solver,
    time_step,
)
from .storage import Constant, FArray

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from .entities import Place, ThermalModelView
    from .ftypes import Value
    from .interpreter import Interpreter
    from .library import Library
    from .subroutines import UserRoutine

__all__ = ["changed_names", "changed_places", "check", "reached_routines", "read_places"]

#: Statements after which the next one may not run.
_LEAVES = (ir.GoTo, ir.Return, ir.Stop, ir.Refused)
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


def changed_names(
    blocks: Iterable[ir.Block], routines: Sequence[UserRoutine], library: Library
) -> list[tuple[ir.Block, ir.Stmt, str]]:
    """Every name of the model that ``blocks`` and ``routines`` give a value, upper case.

    A statement does by assigning it, or by passing it to a routine, of theirs
    or of ``library``, that assigns its dummy argument.  The names a block
    declares are not the model's.
    """
    params = {routine.name.upper(): routine.params for routine in routines}
    assigned: dict[str, set[int]] = {name: set() for name in params}

    def outputs(name: str) -> Iterable[int]:
        if name in assigned:
            return assigned[name]
        routine = library.get(name)
        return () if routine is None else routine.outputs

    def names(stmt: ir.Stmt) -> Iterator[str]:
        if isinstance(stmt, ir.Assign):
            yield stmt.target.name.upper()
        calls: list[ir.Apply | ir.Call] = [stmt] if isinstance(stmt, ir.Call) else []
        calls += [expr for expr in _expressions(stmt) if isinstance(expr, ir.Apply)]
        for call in calls:
            for i in outputs(call.name.upper()):
                if i < len(call.args) and isinstance(arg := call.args[i], ir.Name | ir.Apply):
                    yield arg.name.upper()

    grows = True
    while grows:  # A routine may pass its dummy on to another one.
        grows = False
        for routine in routines:
            set_here = {name for stmt in routine.body.statements() for name in names(stmt)}
            found = {i for i, dummy in enumerate(routine.params) if dummy.upper() in set_here}
            known = assigned[routine.name.upper()]
            grows = grows or not found <= known
            known |= found
    bodies = [(block, {*_declared(block)}) for block in blocks]
    bodies += [
        (r.body, {*_declared(r.body), *(dummy.upper() for dummy in r.params)}) for r in routines
    ]
    return [
        (body, stmt, name)
        for body, own in bodies
        for stmt in body.statements()
        for name in names(stmt)
        if name not in own
    ]


#: What a library routine sets of the model without being given its name.
_SET_BY = {
    "FETCHT": ("T",),
    "SETGL": ("GL",),
    "SETGR": ("GR",),
    "STATST": ("T",),  # Of a node with an expression of T.
}


def changed_places(
    blocks: Iterable[ir.Block],
    routines: Sequence[UserRoutine],
    library: Library,
    view: ThermalModelView,
) -> set[Place]:
    """What :func:`changed_names` finds, as :func:`read_places` gives it, and what a CALL sets.

    ``("", "QLD")`` is a constant; ``("QI",)`` stands for ``QI9(1)``, counted
    from node 9 to one the text does not say.
    """
    blocks = list(blocks)
    found: set[Place] = set()
    for body in (*blocks, *(routine.body for routine in routines)):
        for call in (stmt for stmt in body.statements() if isinstance(stmt, ir.Call)):
            found.update((kind,) for kind in _SET_BY.get(call.name.upper(), ()))
            if call.name.upper() == "SETNDR":
                kind = call.args[1] if len(call.args) > 1 else None
                if isinstance(kind, ir.CharConst):
                    found.add((kind.value.strip().upper(),))
                else:
                    found.update((one,) for one in ESATAN_NODE_ATTRS)
    for _, stmt, name in changed_names(blocks, routines, library):
        try:
            ref = view.lookup(name)
        except OpsError:
            continue  # check() reports it.
        if isinstance(ref, NodeEntity) and any(
            isinstance(expr, ir.Apply) and expr.name.upper() == name for expr in _expressions(stmt)
        ):
            found.add((ref.entity,))
        elif isinstance(ref, NodeEntity | Conductor):
            found.add(ref.place)
        else:
            found |= {("", name), (name.partition(":")[0],)}
    return found


def reached_routines(
    blocks: Iterable[ir.Block], routines: Sequence[UserRoutine]
) -> list[UserRoutine]:
    """Those of ``routines`` that a statement of ``blocks`` can lead to."""
    by_name = {routine.name.upper(): routine for routine in routines}
    reached: dict[str, UserRoutine] = {}
    bodies = list(blocks)
    for body in bodies:  # It grows as the routines call others.
        for stmt in body.statements():
            calls: list[ir.Apply | ir.Call] = [stmt] if isinstance(stmt, ir.Call) else []
            calls += [expr for expr in _expressions(stmt) if isinstance(expr, ir.Apply)]
            for key in (call.name.upper() for call in calls):
                if key in by_name and key not in reached:
                    reached[key] = by_name[key]
                    bodies.append(by_name[key].body)
    return list(reached.values())


#: What a library routine reads of the model without being given its name.
_READ_BY = {
    "GETGL": ("GL",),
    "GETGR": ("GR",),
    **dict.fromkeys(("FLUXGL", "FLUXL"), ("T", "GL")),
    **dict.fromkeys(("FLUXGR", "FLUXR"), ("T", "GR")),
    **dict.fromkeys(("FLUXGT", "FLUXT"), ("T", "GL", "GR")),
}


def read_places(
    blocks: Iterable[ir.Block], routines: Sequence[UserRoutine], view: ThermalModelView
) -> set[Place]:
    """The node entities and conductors ``blocks`` and the routines they reach name.

    ``("QI", 3)``; and the kind alone, ``("QI",)``, where the text does not say
    which: ``GL(N, 9)``, the ``'QI'`` a library routine is given, or what the
    routine reads by itself (:data:`_READ_BY`).
    """
    blocks = list(blocks)
    found: set[Place] = set()
    for body in [*blocks, *(routine.body for routine in reached_routines(blocks, routines))]:
        for stmt in body.statements():
            for expr in (*_expressions(stmt), *([stmt] if isinstance(stmt, ir.Call) else [])):
                args = () if isinstance(expr, ir.Name) else expr.args
                found.update(
                    (word,)
                    for arg in args
                    if isinstance(arg, ir.CharConst)
                    for word in re.findall(r"\w+", arg.value.upper())
                )
                found.update((kind,) for kind in _READ_BY.get(expr.name.upper(), ()))
                try:
                    given = _constants(args)
                    ref = view.lookup(expr.name)
                    if ref is None and args and given is not None:
                        ref = view.lookup_applied(expr.name, given)
                    elif ref is None and args:
                        found.add((re.sub(r"\d+$", "", expr.name.upper()),))
                except OpsError:
                    continue  # check() reports it.
                if isinstance(ref, NodeEntity | Conductor):
                    found.add(ref.place)
    return found


def _always_calls(
    body: Iterable[ir.Stmt],
    name: str,
    routines: Mapping[str, UserRoutine],
    seen: frozenset[str] = frozenset(),
) -> bool:
    """Whether running ``body`` calls ``name`` whatever its conditions give."""
    for stmt in body:
        if isinstance(stmt, ir.Call):
            key = stmt.name.upper()
            if key == name:
                return True
            routine = routines.get(key) if key not in seen else None
            if routine is not None and _always_calls(
                routine.body.body, name, routines, seen | {key}
            ):
                return True
        inside = stmt.body if isinstance(stmt, ir.DoLoop) and _runs(stmt) else ()
        if _always_calls(inside, name, routines, seen):
            return True
        if any(isinstance(one, _LEAVES) for one in ir.walk((stmt,))):
            return False
    return False


def _runs(loop: ir.DoLoop) -> bool:
    """Whether a DO loop's bounds are literals that make it run once at least."""
    given = _constants([loop.start, loop.stop, *([loop.step] if loop.step is not None else [])])
    if given is None or not all(type(value) is int for value in given):
        return False
    start, stop, step = (*(int(value) for value in given), 1)[:3]
    return step != 0 and (stop - start + step) // step > 0


def _may_call(body: Iterable[ir.Stmt], name: str, routines: Mapping[str, UserRoutine]) -> bool:
    """Whether running ``body`` can lead to a CALL of ``name``."""
    bodies, seen = [body], set[str]()
    for one in bodies:  # It grows as the routines call others.
        for stmt in ir.walk(tuple(one)):
            key = stmt.name.upper() if isinstance(stmt, ir.Call) else ""
            if key == name:
                return True
            if key in routines and key not in seen:
                seen.add(key)
                bodies.append(routines[key].body.body)
    return False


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
        #: The names the statement's block declares, and the submodel it is of.
        self.declared: dict[str, _Declared] = {}
        self.submodel = ""
        #: Whether the deck calls SLCRNC whatever its conditions give.  If it only
        #: may, the solver itself says what it does not run with.
        self.transient = False

    def run(self, blocks: Sequence[ir.Block]) -> list[OpsError]:
        self.transient = any(_always_calls(block.body, "SLCRNC", self.routines) for block in blocks)
        found = [error for block in blocks for error in self._block(block, frozenset())]
        if self.transient:
            found += self._assigned_controls(blocks)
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
        self.declared = _declared(block)
        self.submodel = block.submodel
        local = bound | self.declared.keys()
        for stmt in block.statements():
            for error in self._statement(stmt, local, bound):
                yield error.at(stmt.line, block.source)
        yield from self._without_value(block, bound)

    def _without_value(self, block: ir.Block, bound: frozenset[str]) -> Iterator[OpsError]:
        """The block's own variables that it reads and never gives a value."""
        given = set(bound)
        read: dict[str, int] = {}
        for stmt in block.statements():
            target = stmt.target if isinstance(stmt, ir.Assign) else None
            read.update(
                (name.name.upper(), stmt.line)
                for name in _single_names(stmt)
                if name is not target and name.name.upper() not in read
            )
            if target is not None:
                given.add(target.name.upper())
            elif isinstance(stmt, ir.DoLoop):
                given.add(stmt.variable.upper())
            elif isinstance(stmt, ir.Parameter):
                given.update(name.upper() for name, _ in stmt.items)
            elif isinstance(stmt, ir.Refused):
                given.update(re.findall(r"\w+", stmt.text.upper()))
            calls: list[ir.Call | ir.Apply] = [stmt] if isinstance(stmt, ir.Call) else []
            calls += [e for e in _expressions(stmt) if isinstance(e, ir.Apply)]
            for call in calls:
                given.update(arg.name.upper() for arg in call.args if isinstance(arg, ir.Name))
        for name, line in read.items():
            if name not in given and self._name(name) is None and self.view.lookup(name) is None:
                msg = (
                    f"{name} has no value: nothing in the block gives it one, and it is no name "
                    "of the model" + (" that the submodel sees" if block.submodel else "")
                )
                yield OpsRuntimeError(msg, code="OPS_UNDEFINED").at(line, block.source)

    def _assigned_controls(self, blocks: Sequence[ir.Block]) -> list[OpsError]:
        """The control constants assigned a value SLCRNC does not run with.

        A value of ``$INITIAL`` or ``$EXECUTION`` that a later statement
        replaces before SLCRNC is called does not count.
        """
        found: list[OpsError] = []
        before = [block for block in blocks if block.name in ("$INITIAL", "$EXECUTION")]
        waiting: dict[str, OpsError] = {}
        for block in before:
            for stmt in block.body:
                if _may_call((stmt,), "SLCRNC", self.routines):
                    found += waiting.values()
                    waiting.clear()
                for one in ir.walk((stmt,)):
                    if isinstance(one, ir.Assign):
                        waiting.pop(one.target.name.upper(), None)
                waiting.update(_refused_value(stmt, block))
        for block in blocks:
            if block not in before:
                for stmt in block.body:
                    found += _refused_value(stmt, block).values()
        return found

    def _statement(
        self, stmt: ir.Stmt, local: frozenset[str], bound: frozenset[str]
    ) -> Iterator[OpsError]:
        if isinstance(stmt, ir.Refused):
            whole = "" if stmt.executable else "; to go on without it leaves out its whole block"
            message = f"{stmt.construct} is not supported in operations blocks yet{whole}"
            yield OpsUnsupportedError(stmt.construct, message)
        elif isinstance(stmt, ir.Declaration):
            yield from self._declaration(stmt, bound)
        elif isinstance(stmt, ir.Call):
            yield from self._call(stmt.name, stmt.args, stmt.line, local, as_function=False)
        elif isinstance(stmt, ir.DoLoop):
            yield from self._do_loop(stmt, local)
        yield from self._used(stmt, local, bound)

    def _used(
        self, stmt: ir.Stmt, local: frozenset[str], bound: frozenset[str]
    ) -> Iterator[OpsError]:
        """The names and references in a statement's expressions."""
        for expr in _expressions(stmt):
            key = expr.name.upper()
            if key not in local:
                refused = refused_in_submodel(expr, self.submodel)
                if refused is not None:
                    yield refused
                elif isinstance(expr, ir.Name):
                    yield from _some(self._name(expr.name))
                else:
                    yield from self._apply(expr, stmt.line, local)
            elif isinstance(expr, ir.Apply) and key not in bound and self._is_function(key):
                yield from self._call(expr.name, expr.args, stmt.line, local, as_function=True)
        for name in _single_names(stmt):
            if name.name.upper() not in local and self._array(name.name) is not None:
                msg = f"array {name.name} needs subscripts here"
                yield OpsRuntimeError(msg, code="OPS_TYPE")

    def _do_loop(self, stmt: ir.DoLoop, local: frozenset[str]) -> Iterator[OpsError]:
        """The DO variable and the literal bounds the interpreter refuses."""
        key = stmt.variable.upper()
        declared = self.declared.get(key)
        ftype = implicit_type(key) if declared is None else declared.ftype
        of_model = key not in local and self._held(stmt.variable)
        if of_model or ftype is not FType.INTEGER:
            yield OpsUnsupportedError(
                "DO variable that is not a local INTEGER",
                f"the DO variable {stmt.variable} must be a local INTEGER variable",
            )
        bounds = [_constant(e) for e in (stmt.start, stmt.stop, stmt.step) if e is not None]
        if any(bound is not None and bound.ftype is not FType.INTEGER for bound in bounds):
            yield OpsUnsupportedError("DO loop with non-INTEGER bounds")

    # -- names -----------------------------------------------------------------

    def _name(self, name: str) -> OpsError | None:
        """Why the model refuses ``name``; one it does not know is a new local variable."""
        if name not in self.names:
            self.names[name] = _error_of(lambda: self.view.lookup(name))
        return self.names[name]

    def _held(self, name: str) -> bool:
        """Whether the model has something called ``name``."""
        return self._name(name) is None and self.view.lookup(name) is not None

    def _array(self, name: str) -> FArray | None:
        found = self.view.lookup(name) if self._name(name) is None else None
        return found if isinstance(found, FArray) else None

    def _is_function(self, key: str) -> bool:
        """Whether ``key(...)`` calls a function whose type the block declares."""
        declared = self.declared.get(key)
        plain = declared is not None and not declared.indexed
        return plain and (key in self.routines or key in self.library) and key not in INTRINSICS

    def _declaration(self, stmt: ir.Declaration, bound: frozenset[str]) -> Iterator[OpsError]:
        for item in stmt.items:
            key = item.name.upper()
            if key not in bound and not any(item is one for one in self.declared[key].items):
                yield OpsUnsupportedError("a name declared twice", f"{item.name} is declared twice")
                continue
            if item.name.upper() in bound or self._name(item.name) is not None:
                continue
            if self.view.lookup(item.name) is not None:
                yield OpsUnsupportedError(
                    "local declaration of a model name",
                    f"{item.name} is a model name; declaring it as a local is refused",
                )

    def _apply(self, expr: ir.Apply, line: int, local: frozenset[str]) -> Iterator[OpsError]:
        """``name(args)``, in the order the interpreter resolves it."""
        name, key = expr.name, expr.name.upper()
        error = self._name(name)
        if error is not None:
            yield error
            return
        found = self.view.lookup(name)
        if isinstance(found, FArray):
            indices = _constants(expr.args)
            if indices is not None and all(type(i) is int for i in indices):
                yield from _some(_error_of(lambda: found.element([int(i) for i in indices])))
            return
        if found is not None and found.ftype is FType.CHARACTER:
            return  # A substring.
        if key in INTRINSICS:
            return
        if key in self.routines or key in self.library:
            yield from self._call(name, expr.args, line, local, as_function=True)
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
        self,
        name: str,
        args: Sequence[ir.Expr | ir.Slice],
        line: int,
        local: frozenset[str],
        *,
        as_function: bool,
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
        yield from _some(refused_in_submodel(routine, self.submodel))
        yield from _some(_error_of(lambda: routine.check_call(len(args), as_function=as_function)))
        params = routine.params if user is None else user.param_types()
        for i, (arg, param) in enumerate(zip(args, params, strict=False)):
            where = f"argument {i + 1} of {routine.name}"
            given = _constant(arg)
            if user is not None and isinstance(arg, ir.Name) and arg.name.upper() not in local:
                array, dummy = self._array(arg.name), user.params[i].upper()
                if array is not None and dummy in _elements_read(user.body):
                    yield whole_model_array(dummy, array)
            if param is Param.CNAME:
                yield from _some(_error_of(partial(submodel_designator, arg, where, self.view)))
            elif key in DEFINITIONS and i in NODE_LISTS and isinstance(arg, ir.CharConst):
                nodes = partial(nodes_of, self.view, routine.name, arg.value)
                yield from _some(_error_of(nodes))
            elif given is not None and isinstance(param, FType):
                bind = partial(self.interpreter.bind_argument, given, param, where, line)
                yield from _some(_error_of(bind))

    def _deck_controls(self, blocks: Sequence[ir.Block]) -> list[OpsError]:
        """The ``$CONTROL`` constants SLCRNC does not run with, if a block calls it.

        One that a block assigns, or passes to a routine, is left to the run.
        """
        if not self.transient:
            return []
        reached = [self.routines[name] for name in self.reached]
        changed = {name for _, _, name in changed_names(blocks, reached, self.library)}
        control = self.view.control
        found: list[OpsError | None] = [
            refused_control(name, value) for name, value in control.items() if name not in changed
        ]
        if "DAMPT" not in changed:
            found.append(_error_of(lambda: damping(control)))
        if TIME_CONTROLS.isdisjoint(changed):
            found.append(_error_of(lambda: time_step(control)))
        return [error for error in found if error is not None]


def _refused_value(stmt: ir.Stmt, block: ir.Block) -> dict[str, OpsError]:
    """The control constant a statement gives a literal SLCRNC does not run with, if so."""
    if not isinstance(stmt, ir.Assign) or not isinstance(stmt.target, ir.Name):
        return {}
    name, given = stmt.target.name.upper(), _constant(stmt.value)
    refused = None if given is None else refused_control(name, given.value)
    return {} if refused is None else {name: refused.at(stmt.line, block.source)}


def _elements_read(body: ir.Block) -> set[str]:
    """The names ``body`` follows with subscripts, or uses as one value."""
    found: set[str] = set()
    for stmt in body.statements():
        if not isinstance(stmt, ir.Declaration):
            found.update(e.name.upper() for e in _expressions(stmt) if isinstance(e, ir.Apply))
            found.update(name.name.upper() for name in _single_names(stmt))
    return found


def _some(error: OpsError | None) -> list[OpsError]:
    return [] if error is None else [error]


def _error_of(action: Callable[[], object]) -> OpsError | None:
    try:
        action()
    except OpsError as error:
        return error
    return None


@dataclass(frozen=True)
class _Declared:
    """A name a block declares, by its declaration or by a type and a DIMENSION statement."""

    items: tuple[ir.Declarator, ...]
    ftype: FType
    indexed: bool = False
    typed: bool = True

    def with_other(self, other: _Declared) -> _Declared:
        """Both halves of the declaration, or this one alone when the other is not its half."""
        halves = all(one.items and bool(one.items[0].dims) != one.typed for one in (self, other))
        if len(self.items) != 1 or not halves or self.typed == other.typed:
            return self
        ftype = self.ftype if self.typed else other.ftype
        return _Declared((*self.items, *other.items), ftype, indexed=True)


def _declared(block: ir.Block) -> dict[str, _Declared]:
    """The names a block declares, or gives a value with PARAMETER."""
    names: dict[str, _Declared] = {}
    for stmt in block.statements():
        if isinstance(stmt, ir.Declaration):
            for item in stmt.items:
                key = item.name.upper()
                ftype = FType(stmt.type) if stmt.type is not None else implicit_type(key)
                indexed = bool(item.dims) or ftype is FType.CHARACTER
                new = _Declared((item,), ftype, indexed, typed=stmt.type is not None)
                names[key] = names[key].with_other(new) if key in names else new
        elif isinstance(stmt, ir.Parameter):
            for name, _ in stmt.items:
                names.setdefault(name.upper(), _Declared((), implicit_type(name.upper())))
    return names


def _single_names(node: Any) -> Iterator[ir.Name]:
    """The bare names a statement reads or sets as one value: not those it passes to a routine."""
    if isinstance(node, tuple):
        for item in node:
            if not isinstance(item, ir.Stmt):
                yield from _single_names(item)
        return
    if isinstance(node, ir.Name):
        yield node
    elif isinstance(node, ir.Apply | ir.Call):
        yield from _single_names(tuple(arg for arg in node.args if not isinstance(arg, ir.Name)))
    elif is_dataclass(node):
        for one in fields(node):
            yield from _single_names(getattr(node, one.name))


def _expressions(node: Any) -> Iterator[ir.Name | ir.Apply]:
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
