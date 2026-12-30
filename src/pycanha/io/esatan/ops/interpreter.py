"""Run an operations block, statement by statement, against a model.

Simple assignments that follow one another run together, with the same effect (:mod:`.batches`).

Names resolve in this order: a ``PARAMETER`` or a variable of the block; a
name of the model (:class:`~.model.ModelView`: node and conductor entities,
constants, arrays); a Fortran intrinsic; a library routine
(:class:`~.library.Library`).  A name found nowhere is a new local variable
of its implicit type (I-N INTEGER, otherwise DOUBLE PRECISION), with a
warning, as ESATAN's preprocessor does.  Every run of a block starts with no
local values: the compiled blocks keep nothing between calls, so a value read
before it is assigned is an error, not the previous run's value.

Control flow follows Fortran 77 and Mortran: block and logical IF, DO with an
iteration count fixed on entry, DO WHILE, ``WHILE``/``REPEAT`` (at most 99 000
passes, ESATAN's limit), ``SELECT CASE``, and ``GOTO`` to a label in the same
or an enclosing statement list, forwards or backwards.  ``.AND.`` and
``.OR.`` stop at their first operand when it decides the result.
"""

from __future__ import annotations

import re
from functools import lru_cache
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal

from ..lang.diagnostics import DiagnosticCollector as EsatanCollector
from . import ir
from .batches import Batch, Calls, stretches_of
from .errors import OpsError, OpsRuntimeError, OpsSyntaxError, OpsUnsupportedError
from .fortran_intrinsics import INTRINSICS, UNSUPPORTED_INTRINSICS
from .ftypes import (
    FType,
    Value,
    arithmetic,
    compare,
    concatenate,
    convert,
    implicit_type,
    integer,
    logical,
    negate,
    real_literal,
    type_of,
)
from .library import CallContext, Library, Param, Routine
from .library_names import ESATAN_LIBRARY
from .storage import (
    ArrayElement,
    ArraySection,
    CName,
    Constant,
    FArray,
    Ref,
    SingleValue,
    Substring,
    Table,
    Variable,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from ...diagnostics import DiagnosticCollector
    from .model import ModelView
    from .output import Output

__all__ = [
    "Interpreter",
    "OpsStop",
    "refuse_known_name",
    "refused_in_submodel",
    "submodel_designator",
]

#: Most passes of a WHILE or REPEAT loop ESATAN allows.
LOOP_LIMIT = 99_000

_TYPES = {
    "INTEGER": FType.INTEGER,
    "REAL": FType.REAL,
    "DOUBLE PRECISION": FType.DOUBLE,
    "LOGICAL": FType.LOGICAL,
    "CHARACTER": FType.CHARACTER,
}
#: Submodel designators passed to library routines by name.
_CNAMES = frozenset({"CURRENT", "ONLY"})
#: The subroutines ESATAN makes of the blocks, which a statement may call.
_BLOCK_ROUTINES = frozenset({"INITIAL", "EXECUTION", "VARIABLES1", "VARIABLES2", "OUTPUTS"})
_NODE_IDENTIFIER_RE = re.compile(r"[DBX][0-9]+", re.IGNORECASE)


class OpsStop(Exception):  # noqa: N818 - it ends a run; it is not an error
    """A ``STOP`` statement ran: the solution ends there."""

    def __init__(self, code: str = "", *, line: int = 0) -> None:
        self.code = code
        self.line = line
        super().__init__(f"STOP {code}".strip())


class _Jump(Exception):  # noqa: N818 - control flow, not an error
    def __init__(self, label: int, line: int) -> None:
        self.label = label
        self.line = line


class _Return(Exception):  # noqa: N818 - control flow, not an error
    pass


@lru_cache(maxsize=4096)
def _literal(text: str, double: bool) -> Value:
    if double:
        return float(text.upper().replace("D", "E"))
    return real_literal(text)


def submodel_designator(
    arg: ir.Expr | ir.Slice, where: str, model: ModelView | None = None
) -> CName:
    """The submodel designator ``arg``, argument ``where`` of a routine.

    ``CURRENT`` is the model the block belongs to with its submodels, ``ONLY``
    without them: the same thing in a ``model`` that has none.  Any other is
    refused by name.
    """
    if isinstance(arg, ir.Slice):  # SUB:ONLY
        raise OpsUnsupportedError(
            "submodel designator other than CURRENT",
            f"{where} names a submodel; a routine runs here on the whole model (CURRENT)",
        )
    if not isinstance(arg, ir.Name):
        msg = f"{where} must be a submodel designator such as CURRENT"
        raise OpsRuntimeError(msg, code="OPS_CALL")
    if arg.name.upper() not in _CNAMES:
        raise OpsUnsupportedError(
            "submodel designator other than CURRENT",
            f"{where} is {arg.name}; a routine runs here on the whole model (CURRENT)",
        )
    names: Callable[[], object] | None = getattr(model, "submodel_names", None)
    if arg.name.upper() == "ONLY" and names is not None and names():
        raise OpsUnsupportedError(
            "submodel designator other than CURRENT",
            f"{where} is ONLY, the model without its submodels; a routine runs here on the "
            "whole model (CURRENT)",
        )
    return CName(arg.name.upper())


def whole_model_array(dummy: str, array: FArray) -> OpsUnsupportedError:
    """A routine that reads elements of the model array it is passed whole.

    What ESATAN passes for a model array named without subscripts is a number
    that says where it is, which its library takes; as an array of the
    routine's own, its elements are not the array's.
    """
    first = ", ".join(str(lower) for lower, _ in array.bounds)
    return OpsUnsupportedError(
        "elements of a model array passed whole to a routine",
        f"the routine's {dummy} is passed the model's array {array.name}, whose elements it does "
        f"not get in ESATAN; it does if it is passed {array.name}({first})",
    )


def refused_in_submodel(
    used: ir.Name | ir.Apply | Routine, submodel: str
) -> OpsUnsupportedError | None:
    """Why a block of ``submodel`` cannot use a name, a reference or a library routine, if so.

    In such a block node numbers, node texts and ``CURRENT`` are the
    submodel's.  The reader writes the references it finds in the text for
    the whole model; these are the ones it cannot tell.
    """
    if not submodel:
        return None
    if isinstance(used, Routine):
        if FType.CHARACTER not in used.params and Param.CNAME not in used.params:
            return None
        construct = "library routine on the nodes of a submodel"
        what = f"{used.name} would work on the whole model"
    elif isinstance(used, ir.Name):
        if _NODE_IDENTIFIER_RE.fullmatch(used.name) is None:
            return None
        construct, what = "node identifier in a submodel", f"{used.name} would be the main model's"
    elif used.name.upper() in ("GL", "GR"):
        if all(isinstance(arg, ir.CharConst) for arg in used.args[:2]):  # As the reader writes it.
            return None
        construct = "conductor of a submodel by variables"
        what = f"{used.name}(...) would be between nodes of the main model"
    else:
        return None
    return OpsUnsupportedError(
        construct,
        f"{what}, and this block belongs to submodel {submodel}; only the main model's do that",
    )


def refuse_known_name(name: str) -> None:
    """Refuse by name an ESATAN routine or Fortran intrinsic not implemented here."""
    key = name.upper()
    block = key.rpartition(":")[2]
    if block in _BLOCK_ROUTINES:
        msg = f"CALL {key}: a block cannot run another one here"
        raise OpsUnsupportedError(f"CALL of the {block} block", msg)
    if key in ESATAN_LIBRARY:
        msg = f"the ESATAN library routine {key} is not implemented yet"
        raise OpsUnsupportedError(key, msg, code="OPS_UNSUPPORTED_ROUTINE")
    if key in UNSUPPORTED_INTRINSICS:
        msg = f"the intrinsic function {key} is not implemented"
        raise OpsUnsupportedError(key, msg, code="OPS_UNSUPPORTED_INTRINSIC")


class _Frame:
    """The local state of one run of one block."""

    def __init__(self, block: ir.Block) -> None:
        self.source = block.source
        self.submodel = block.submodel
        self.names: dict[str, Ref | FArray] = {}
        self.parameters: dict[str, Value] = {}
        self.declared: set[int] = set()
        #: Dummy arguments and a function's result: their declarations are allowed.
        self.bound: set[str] = set()
        #: The name of the function that runs, whose own declaration gives its type.
        self.result = ""
        #: The names with only a type, or only a DIMENSION: the other may follow.
        self.typed: set[str] = set()
        self.dimensioned: set[str] = set()


def _first_elements(body: ir.Block, bindings: dict[str, Ref | FArray]) -> dict[str, Ref | FArray]:
    """What each dummy argument is: of a local array passed to one that is none, its first element.

    ESATAN takes an array of the model without subscripts only for one.
    """
    if not any(isinstance(place, FArray) and not place.linear for place in bindings.values()):
        return dict(bindings)
    arrays = {
        item.name.upper()
        for stmt in body.statements()
        if isinstance(stmt, ir.Declaration)
        for item in stmt.items
        if item.dims
    }
    return {
        key: place.element([lower for lower, _ in place.bounds])
        if isinstance(place, FArray) and not place.linear and key not in arrays
        else place
        for key, place in bindings.items()
    }


class _Converted(Ref):
    """An argument of another type than the parameter, converted both ways."""

    def __init__(self, place: Ref, ftype: FType) -> None:
        self.place = place
        self.ftype = ftype

    def describe(self) -> str:
        return self.place.describe()

    def get(self) -> Value:
        return convert(self.place.get(), self.ftype)

    def _store(self, value: Value) -> None:
        self.place.set(value)


def _argument_name(routine: Routine, index: int) -> str:
    return f"argument {index + 1} of {routine.name}"


def _conversion(line: int, where: str) -> tuple[str, str, int, str]:
    """What tells the warning of an argument that is converted from the others."""
    return ("OPS_ARGUMENT_CONVERTED", "", line, where)


class _Once[K, V]:
    """What ``make`` gives for each object, made once and found by the object's identity.

    For the blocks and their statement lists, whose hash would read all their statements.
    """

    def __init__(self, make: Callable[[K], V]) -> None:
        self._make = make
        self._made: dict[int, tuple[K, V]] = {}

    def __call__(self, of: K) -> V:
        found = self._made.get(id(of))
        if found is None:  # The object is kept as well, so nothing else takes its identity.
            found = self._made[id(of)] = (of, self._make(of))
        return found[1]


def _labels(body: tuple[ir.Stmt, ...]) -> dict[int, int]:
    """The place of each label of a statement list."""
    return {stmt.label: i for i, stmt in enumerate(body) if stmt.label is not None}


def _refused_specification(block: ir.Block) -> ir.Refused | None:
    """The first refused statement that keeps the whole block from running."""
    return next((refused for refused in block.refused() if not refused.executable), None)


class Interpreter:
    """Runs operations blocks.

    ``model`` gives the model's names (``None``: a block of local variables
    only).  ``library`` holds the routines a block may call.  ``genmor`` runs
    the data-block code where a block says ``GENMOR``; without it, reaching
    ``GENMOR`` is refused.  ``argument_mismatch`` says what to do when an
    argument's type differs from the routine's parameter (see
    :mod:`.library`).  Warnings go to ``diagnostics``.  ``output`` is where
    the output routines write their reports and files (:mod:`.output`).
    ``skip`` names the unsupported constructs (or codes) whose statements may
    be left out; reaching any other raises.  Without it, the diagnostics
    decide for all of them: a strict collector raises, another skips them.
    """

    def __init__(
        self,
        model: ModelView | None = None,
        *,
        library: Library | None = None,
        diagnostics: DiagnosticCollector | None = None,
        genmor: Callable[[], None] | None = None,
        argument_mismatch: Literal["refuse", "convert"] = "refuse",
        loop_limit: int = LOOP_LIMIT,
        output: Output | None = None,
        skip: Collection[str] | None = None,
    ) -> None:
        if diagnostics is None:
            diagnostics = EsatanCollector(operation="Run ESATAN operations blocks")
        self.model = model
        self.library = library if library is not None else Library()
        self.diagnostics = diagnostics
        self.genmor = genmor
        self.argument_mismatch = argument_mismatch
        self.loop_limit = loop_limit
        self.output = output
        self.skip = None if skip is None else frozenset(name.upper() for name in skip)
        self._label_index = _Once(_labels)
        self._refused_specification = _Once(_refused_specification)
        self._stretches = _Once(stretches_of)
        self._warned: set[tuple[str, str, int, str]] = set()
        self._handlers: dict[type, Callable[[Any, _Frame], None]] = {
            ir.Assign: self._assign,
            ir.Call: self._call,
            ir.IfBlock: self._if_block,
            ir.DoLoop: self._do_loop,
            ir.DoWhile: self._do_while,
            ir.While: self._while,
            ir.Repeat: self._repeat,
            ir.SelectCase: self._select,
            ir.GoTo: self._goto,
            ir.Continue: lambda _stmt, _frame: None,
            ir.Return: self._return,
            ir.Stop: self._stop,
            ir.Declaration: self._declare,
            ir.Parameter: self._parameter,
            ir.Genmor: self._genmor,
            ir.Io: self._io,
            ir.Refused: self._refused,
        }

    # -- running -------------------------------------------------------------

    def run(self, block: ir.Block) -> None:
        """Run ``block`` once, from a fresh set of local variables.

        A construct this package does not run is reported to the diagnostics
        as unsupported, once per statement, and that statement is skipped; a
        refused specification (``COMMON``, ``DATA``...) skips the whole block.
        A strict collector, or a ``skip`` that does not name it, makes either
        raise :class:`~.errors.OpsUnsupportedError` instead.  Errors in the
        block itself (an undefined variable, an unknown node...) raise.
        """
        self._run_frame(block, _Frame(block))

    def call_user(
        self,
        body: ir.Block,
        bindings: dict[str, Ref | FArray],
        result: Variable | None = None,
    ) -> Value | None:
        """Run a routine of the model's ``$SUBROUTINES`` block.

        ``bindings`` maps each dummy argument to the place passed for it;
        ``result`` is a FUNCTION's result variable, whose value is returned.
        """
        frame = _Frame(body)
        frame.names.update(_first_elements(body, bindings))
        frame.bound.update(bindings)
        if result is not None:
            frame.names[result.name] = result
            frame.bound.add(result.name)
            frame.result = result.name
        self._run_frame(body, frame)
        if result is None:
            return None
        found = frame.names[result.name]
        if not isinstance(found, Ref):  # pragma: no cover - the result is a variable
            raise OpsRuntimeError(f"{result.name} has no value")
        return found.get()

    def bind_argument(self, place: Ref, ftype: FType, where: str, line: int) -> Ref:
        """``place`` passed for a parameter of type ``ftype``, as Fortran would.

        Another numeric type is refused by name, or converted with a warning
        when ``argument_mismatch`` is ``"convert"``.  A constant zero is taken
        as zero, with a note: ESATAN reads practically zero there too.
        """
        if place.ftype is ftype:
            return place
        if not (place.ftype.numeric and ftype.numeric):
            msg = f"{where} must be {ftype.value}, not {place.ftype.value}"
            raise OpsRuntimeError(msg, code="OPS_CALL")
        zero = isinstance(place, Constant) and place.value == 0
        if self.argument_mismatch == "refuse" and not zero:
            hint = (
                " (write a D exponent for a double-precision constant)"
                if place.ftype is FType.REAL and ftype is FType.DOUBLE
                else ""
            )
            raise OpsUnsupportedError(
                f"{place.ftype.value} argument for a {ftype.value} parameter",
                f"{where} is {place.ftype.value} where the routine takes {ftype.value}; "
                f"the compiled program would read it as another type{hint}",
                code="OPS_UNSUPPORTED_ARGUMENT",
            )
        token = _conversion(line, where)
        if token not in self._warned:
            self._warned.add(token)
            msg = f"{where}: {place.ftype.value} value converted to {ftype.value}"
            report = self.diagnostics.info if zero else self.diagnostics.warning
            report("OPS_ARGUMENT_CONVERTED", msg, line=line)
        return _Converted(place, ftype)

    def _run_frame(self, block: ir.Block, frame: _Frame) -> None:
        refused = self._refused_specification(block)
        if refused is not None:
            error = OpsUnsupportedError(
                refused.construct,
                f"{refused.construct}: the block {block.name} is not run",
                line=refused.line,
                source=block.source,
            )
            self._refuse(error, frame)
            return
        try:
            self._body(block.body, frame)
        except _Return:
            return
        except _Jump as jump:
            msg = f"GOTO {jump.label}: no statement with that label it can reach"
            raise OpsSyntaxError(
                msg, code="OPS_GOTO", line=jump.line, source=block.source
            ) from None

    def _body(self, body: tuple[ir.Stmt, ...], frame: _Frame) -> None:
        stretches = self._stretches(body)
        batches: dict[int, Batch] = {}
        i = 0
        while i < len(body):
            if i in stretches:
                batches = stretches[i].batches(
                    self.model, self.library, lambda literals: self._eval(literals, frame, 0)
                )
            if i in batches and self._at_once(batches[i], frame):
                i = batches[i].stop
                continue
            stmt = body[i]
            try:
                self._handlers[type(stmt)](stmt, frame)
            except _Jump as jump:
                target = self._label_index(body).get(jump.label)
                if target is None:
                    raise
                i = target
                continue
            except OpsUnsupportedError as error:
                self._refuse(error.at(stmt.line, frame.source), frame)
            except OpsError as error:
                if error.line:
                    raise
                raise error.at(stmt.line, frame.source) from None
            i += 1

    def _at_once(self, batch: Batch, frame: _Frame) -> bool:
        """Run the statements of ``batch`` together; ``False``, and nothing done, if they cannot."""

        def argument(calls: Calls, i: int) -> Ref | FArray | CName:
            routine, arg, line = calls.routine, calls.args[i], calls.lines[0]
            param = routine.params[i]
            if isinstance(param, FType):
                place = self._argument_place(arg, frame, line)
                where = _argument_name(routine, i)
                # Each statement refuses to convert its argument, or says once that it does.
                if place.ftype is not param and not all(
                    _conversion(line, where) in self._warned for line in calls.lines
                ):
                    raise OpsRuntimeError(f"{where} is not a {param.value}")
            return self._argument(routine, i, arg, param, frame, line)

        return batch.run(self.model, self.library, chain(frame.names, frame.parameters), argument)

    def _refuse(self, error: OpsUnsupportedError, frame: _Frame) -> None:
        """Report a refused construct once, or raise it: see ``skip`` in the class."""
        if self.skip is None:
            refused = getattr(self.diagnostics, "strict", False)
        else:
            refused = self.skip.isdisjoint((error.construct.upper(), error.code))
        if refused or error.partial:
            raise error
        token = (error.code, frame.source, error.line, error.construct)
        if token not in self._warned:
            self._warned.add(token)
            message = error.message
            if error.construct not in message:
                message = f"{error.construct}: {message}"
            self.diagnostics.unsupported(
                error.code,
                f"{message}; the statement is skipped",
                line=error.line,
                source=frame.source,
            )

    def _warn(
        self,
        code: str,
        message: str,
        frame: _Frame,
        line: int,
        key: str = "",
        *,
        info: bool = False,
    ) -> None:
        token = (code, frame.source, line, key)
        if token not in self._warned:
            self._warned.add(token)
            record = self.diagnostics.info if info else self.diagnostics.warning
            record(code, message, line=line, source=frame.source)

    # -- statements ----------------------------------------------------------

    def _assign(self, stmt: ir.Assign, frame: _Frame) -> None:
        value = self._eval(stmt.value, frame, stmt.line)
        self._target(stmt.target, frame, stmt.line).set(value)

    def _call(self, stmt: ir.Call, frame: _Frame) -> None:
        routine = self.library.get(stmt.name)
        if routine is None:
            refuse_known_name(stmt.name)
            msg = f"CALL {stmt.name}: no such routine in the library or the model"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_ROUTINE")
        self._invoke(routine, stmt.args, frame, stmt.line, as_function=False)

    def _if_block(self, stmt: ir.IfBlock, frame: _Frame) -> None:
        for branch in stmt.branches:
            if self._condition(branch.condition, frame, stmt.line):
                self._body(branch.body, frame)
                return
        self._body(stmt.orelse, frame)

    def _do_loop(self, stmt: ir.DoLoop, frame: _Frame) -> None:
        variable = self._place(stmt.variable, frame, stmt.line)
        if not isinstance(variable, Variable) or variable.ftype is not FType.INTEGER:
            raise OpsUnsupportedError(
                "DO variable that is not a local INTEGER",
                f"the DO variable {stmt.variable} must be a local INTEGER variable",
            )
        start = self._do_bound(stmt.start, frame, stmt.line)
        stop = self._do_bound(stmt.stop, frame, stmt.line)
        step = 1 if stmt.step is None else self._do_bound(stmt.step, frame, stmt.line)
        if step == 0:
            raise OpsRuntimeError("DO loop with a zero step", code="OPS_DO_STEP")
        # The iteration count is fixed on entry: MAX((stop - start + step) / step, 0).
        count = max(int(arithmetic("/", integer(stop - start + step), step)), 0)
        variable.set(start)
        for _ in range(count):
            self._body(stmt.body, frame)
            variable.set(integer(int(variable.get()) + step))

    def _do_bound(self, expr: ir.Expr, frame: _Frame, line: int) -> int:
        value = self._eval(expr, frame, line)
        if type_of(value) is not FType.INTEGER:
            raise OpsUnsupportedError("DO loop with non-INTEGER bounds")
        return int(value)

    def _do_while(self, stmt: ir.DoWhile, frame: _Frame) -> None:
        while self._condition(stmt.condition, frame, stmt.line):
            self._body(stmt.body, frame)

    def _while(self, stmt: ir.While, frame: _Frame) -> None:
        passes = 0
        while self._condition(stmt.condition, frame, stmt.line):
            passes = self._count_pass(passes, "WHILE")
            self._body(stmt.body, frame)

    def _repeat(self, stmt: ir.Repeat, frame: _Frame) -> None:
        passes = 0
        while True:
            passes = self._count_pass(passes, "REPEAT")
            self._body(stmt.body, frame)
            if self._condition(stmt.condition, frame, stmt.line):
                return

    def _count_pass(self, passes: int, kind: str) -> int:
        if passes >= self.loop_limit:
            msg = f"{kind} loop went past {self.loop_limit} passes, ESATAN's limit"
            raise OpsRuntimeError(msg, code="OPS_LOOP_LIMIT")
        return passes + 1

    def _select(self, stmt: ir.SelectCase, frame: _Frame) -> None:
        selector = self._eval(stmt.selector, frame, stmt.line)
        for case in stmt.cases:
            if any(self._matches(selector, r, frame, stmt.line) for r in case.ranges):
                self._body(case.body, frame)
                return
        self._body(stmt.default, frame)

    def _matches(self, value: Value, case: ir.CaseRange, frame: _Frame, line: int) -> bool:
        if case.lower is case.upper and case.lower is not None:
            return compare(".EQ.", value, self._eval(case.lower, frame, line))
        if case.lower is not None and not compare(
            ".GE.", value, self._eval(case.lower, frame, line)
        ):
            return False
        return case.upper is None or compare(".LE.", value, self._eval(case.upper, frame, line))

    def _goto(self, stmt: ir.GoTo, _frame: _Frame) -> None:
        raise _Jump(stmt.target, stmt.line)

    def _return(self, _stmt: ir.Return, _frame: _Frame) -> None:
        raise _Return

    def _stop(self, stmt: ir.Stop, _frame: _Frame) -> None:
        raise OpsStop(stmt.code, line=stmt.line)

    def _declare(self, stmt: ir.Declaration, frame: _Frame) -> None:
        if id(stmt) in frame.declared:
            return
        frame.declared.add(id(stmt))
        for item in stmt.items:
            key = item.name.upper()
            if key in frame.bound:
                self._declare_bound(item, stmt, frame)
                continue
            earlier = frame.names.get(key)
            if stmt.type is None and isinstance(earlier, Variable) and key in frame.typed:
                bounds = [self._bound(dim, frame, stmt.line) for dim in item.dims]
                frame.names[key] = FArray(key, earlier.ftype, bounds, length=earlier.length)
                frame.typed.remove(key)
                continue
            if stmt.type is not None and isinstance(earlier, FArray) and key in frame.dimensioned:
                length = item.length or stmt.length
                frame.names[key] = FArray(key, _TYPES[stmt.type], earlier.bounds, length=length)
                frame.dimensioned.remove(key)
                continue
            if earlier is not None or key in frame.parameters:
                msg = f"{item.name} is declared twice"
                raise OpsUnsupportedError("a name declared twice", msg)
            if self._is_model_name(item.name):
                msg = f"{item.name} is a model name; declaring it as a local is refused"
                raise OpsUnsupportedError("local declaration of a model name", msg)
            ftype = _TYPES[stmt.type] if stmt.type is not None else implicit_type(key)
            length = (item.length or stmt.length) if ftype is FType.CHARACTER else None
            if item.dims:
                bounds = [self._bound(dim, frame, stmt.line) for dim in item.dims]
                frame.names[key] = FArray(key, ftype, bounds, length=length)
                if stmt.type is None:
                    frame.dimensioned.add(key)
            else:
                frame.names[key] = Variable(key, ftype, length)
                frame.typed.add(key)

    def _declare_bound(self, item: ir.Declarator, stmt: ir.Declaration, frame: _Frame) -> None:
        """The declaration of a dummy argument, or of a function's result.

        A dummy's type was matched when the routine was called; a function's
        result takes its declared type.
        """
        key = item.name.upper()
        length = item.length or stmt.length
        if item.dims:
            self._dummy_array(item, frame, stmt.line)
        elif key == frame.result and stmt.type:
            frame.names[key] = Variable(key, _TYPES[stmt.type], length)
        elif stmt.type == "CHARACTER":
            self._dummy_text(key, length, frame)

    @staticmethod
    def _dummy_text(key: str, length: int | None, frame: _Frame) -> None:
        """A scalar dummy argument of a declared CHARACTER length: the start of its text.

        An array argument keeps the length of the elements it is passed.
        """
        passed = frame.names[key]
        if length is None or not isinstance(passed, Ref) or passed.ftype is not FType.CHARACTER:
            return
        held = passed.length
        if held is None:
            held = len(str(passed.held() or ""))
        if held > length:
            frame.names[key] = Substring(passed, 1, length)

    def _dummy_array(self, item: ir.Declarator, frame: _Frame, line: int) -> None:
        """A dummy argument declared an array: what it is passed, with the bounds given here."""
        key = item.name.upper()
        passed = frame.names[key]
        if isinstance(passed, FArray) and passed.linear:
            return  # Of the model, which a routine may only pass on.
        bounds = [self._bound(dim, frame, line) for dim in item.dims]
        if isinstance(passed, ArraySection):
            frame.names[key] = ArraySection(key, passed.base, passed.start, bounds)
        elif isinstance(passed, FArray):
            frame.names[key] = ArraySection(key, passed, 0, bounds)
        elif isinstance(passed, ArrayElement):
            frame.names[key] = ArraySection(key, passed.array, passed.offset, bounds)
        else:
            frame.names[key] = ArraySection(key, SingleValue(passed), 0, bounds)

    def _is_model_name(self, name: str) -> bool:
        """True when the model holds ``name``; a form it refuses (``T99`` with no
        node 99) does not count, so a block may declare such a local."""
        if self.model is None:
            return False
        try:
            return self.model.lookup(name) is not None
        except OpsError:
            return False

    def _bound(self, dim: ir.Bound, frame: _Frame, line: int) -> tuple[int, int]:
        lower = 1 if dim.lower is None else self._eval(dim.lower, frame, line)
        upper = self._eval(dim.upper, frame, line)
        if not (type_of(lower) is FType.INTEGER and type_of(upper) is FType.INTEGER):
            raise OpsRuntimeError("array bounds must be INTEGER", code="OPS_TYPE")
        return int(lower), int(upper)

    def _parameter(self, stmt: ir.Parameter, frame: _Frame) -> None:
        for name, expr in stmt.items:
            key = name.upper()
            declared = frame.names.pop(key, None)
            if isinstance(declared, FArray):
                raise OpsRuntimeError(f"PARAMETER {name} is an array", code="OPS_TYPE")
            ftype = declared.ftype if declared is not None else implicit_type(key)
            length = declared.length if declared is not None else None
            value = self._eval(expr, frame, stmt.line)
            frame.parameters[key] = convert(value, ftype, length)

    def _genmor(self, _stmt: ir.Genmor, _frame: _Frame) -> None:
        if self.genmor is None:
            raise OpsUnsupportedError(
                "GENMOR", "GENMOR runs the data-block code, and none is attached"
            )
        self.genmor()

    def _io(self, stmt: ir.Io, frame: _Frame) -> None:
        msg = f"{stmt.verb} statement not run: listing output is not produced yet"
        self._warn("OPS_OUTPUT_SKIPPED", msg, frame, stmt.line)

    def _refused(self, stmt: ir.Refused, _frame: _Frame) -> None:
        raise OpsUnsupportedError(stmt.construct)

    # -- places --------------------------------------------------------------

    def _usable(self, used: ir.Name | ir.Apply | Routine, frame: _Frame) -> None:
        """Refuse what a submodel's block cannot use (:func:`refused_in_submodel`)."""
        refused = refused_in_submodel(used, frame.submodel)
        if refused is not None:
            raise refused

    def _place(self, name: str, frame: _Frame, line: int) -> Ref | FArray:
        """The variable, model entity or array ``name``; a new local if unknown."""
        key = name.upper()
        local = frame.names.get(key)
        if local is not None:
            return local
        if self.model is not None:
            if frame.submodel:
                self._usable(ir.Name(name), frame)
            found = self.model.lookup(name)
            if found is not None:
                return found
        ftype = implicit_type(key)
        variable = Variable(key, ftype)
        frame.names[key] = variable
        msg = f"{name} is not declared: a local {ftype.value} variable by the implicit rule"
        self._warn("OPS_IMPLICIT_TYPE", msg, frame, line, key)
        return variable

    def _target(self, target: ir.Name | ir.Apply, frame: _Frame, line: int) -> Ref:
        if isinstance(target, ir.Name):
            if target.name.upper() in frame.parameters:
                msg = f"{target.name} is a PARAMETER and cannot be assigned"
                raise OpsRuntimeError(msg, code="OPS_READ_ONLY")
            place = self._place(target.name, frame, line)
            if isinstance(place, FArray):
                msg = f"array {target.name} needs subscripts here"
                raise OpsRuntimeError(msg, code="OPS_TYPE")
            return place
        found = self._element(target, frame, line)
        if found is None and self.model is not None:
            self._usable(target, frame)
            found = self.model.lookup_applied(target.name, self._values(target, frame, line))
        if found is None:
            msg = (
                f"{target.name}(...) is not an array, a substring or a model reference "
                "(statement functions are not supported)"
            )
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NAME")
        return found

    def _element(self, expr: ir.Apply, frame: _Frame, line: int) -> Ref | None:
        """An array element or a substring, or ``None`` if ``expr`` is neither."""
        key = expr.name.upper()
        base: Ref | FArray | None = frame.names.get(key)
        if base is None and key in frame.parameters:
            value = frame.parameters[key]
            base = Constant(value, type_of(value))
        if base is None and self.model is not None:
            base = self.model.lookup(expr.name)
        if isinstance(base, FArray):
            if key in frame.bound and base.linear:
                raise whole_model_array(expr.name, base)
            return base.element(self._indices(expr, frame, line))
        if base is None or base.ftype is not FType.CHARACTER:
            return None
        if len(expr.args) != 1 or not isinstance(expr.args[0], ir.Slice):
            msg = f"{expr.name} is CHARACTER: only a substring (i:j) may follow it"
            raise OpsRuntimeError(msg, code="OPS_TYPE")
        piece = expr.args[0]
        lower = None if piece.lower is None else self._int(piece.lower, frame, line)
        upper = None if piece.upper is None else self._int(piece.upper, frame, line)
        return Substring(base, lower, upper)

    def _indices(self, expr: ir.Apply, frame: _Frame, line: int) -> list[int]:
        return [self._int(arg, frame, line) for arg in self._plain_args(expr)]

    def _int(self, expr: ir.Expr, frame: _Frame, line: int) -> int:
        value = self._eval(expr, frame, line)
        if type_of(value) is not FType.INTEGER:
            msg = f"a subscript must be INTEGER, not {type_of(value).value}"
            raise OpsRuntimeError(msg, code="OPS_TYPE")
        return int(value)

    def _plain_args(self, expr: ir.Apply) -> list[ir.Expr]:
        out: list[ir.Expr] = []
        for arg in expr.args:
            if isinstance(arg, ir.Slice):
                msg = f"a range (i:j) is not an argument of {expr.name}"
                raise OpsRuntimeError(msg, code="OPS_TYPE")
            out.append(arg)
        return out

    def _values(self, expr: ir.Apply, frame: _Frame, line: int) -> list[Value]:
        return [self._eval(arg, frame, line) for arg in self._plain_args(expr)]

    # -- expressions ---------------------------------------------------------

    def _condition(self, expr: ir.Expr, frame: _Frame, line: int) -> bool:
        value = self._eval(expr, frame, line)
        if not isinstance(value, bool):
            msg = f"a condition must be LOGICAL, not {type_of(value).value}"
            raise OpsRuntimeError(msg, code="OPS_TYPE")
        return value

    def _eval(self, expr: ir.Expr, frame: _Frame, line: int) -> Value:  # noqa: PLR0911
        if isinstance(expr, ir.Binary):
            return self._binary(expr, frame, line)
        if isinstance(expr, ir.Name):
            key = expr.name.upper()
            if key in frame.parameters:
                return frame.parameters[key]
            place = self._place(expr.name, frame, line)
            if isinstance(place, FArray):
                msg = f"array {expr.name} needs subscripts here"
                raise OpsRuntimeError(msg, code="OPS_TYPE")
            return place.get()
        if isinstance(expr, ir.Apply):
            return self._apply(expr, frame, line)
        if isinstance(expr, ir.IntConst):
            return integer(expr.value)
        if isinstance(expr, ir.RealConst):
            return _literal(expr.text, expr.double)
        if isinstance(expr, ir.Unary):
            return self._unary(expr, frame, line)
        return expr.value

    def _unary(self, expr: ir.Unary, frame: _Frame, line: int) -> Value:
        value = self._eval(expr.operand, frame, line)
        if expr.op == "-":
            return negate(value)
        if expr.op == "+":
            if not type_of(value).numeric:
                raise OpsRuntimeError("unary + needs a number", code="OPS_TYPE")
            return value
        if not isinstance(value, bool):
            raise OpsRuntimeError(".NOT. needs a LOGICAL operand", code="OPS_TYPE")
        return not value

    def _binary(self, expr: ir.Binary, frame: _Frame, line: int) -> Value:
        # Operations of one level lean to the left: a sum is as deep as it is long.
        operations = [expr]
        first = expr.left
        while isinstance(first, ir.Binary):
            operations.append(first)
            first = first.left
        value = self._eval(first, frame, line)
        for operation in reversed(operations):
            value = self._operation(operation, value, frame, line)
        return value

    def _operation(self, expr: ir.Binary, left: Value, frame: _Frame, line: int) -> Value:
        op = expr.op
        if op in (".AND.", ".OR.") and isinstance(left, bool) and left is (op == ".OR."):
            return left
        right = self._eval(expr.right, frame, line)
        if op in ("+", "-", "*", "/", "**"):
            return arithmetic(op, left, right)
        if op == "//":
            return concatenate(left, right)
        if op in (".AND.", ".OR.", ".EQV.", ".NEQV."):
            return logical(op, left, right)
        return compare(op, left, right)

    def _apply(self, expr: ir.Apply, frame: _Frame, line: int) -> Value:
        element = self._element(expr, frame, line)
        if element is not None:
            return element.get()
        key = expr.name.upper()
        intrinsic = INTRINSICS.get(key)
        if intrinsic is not None:
            return intrinsic(self._values(expr, frame, line))
        routine = self.library.get(key)
        if routine is not None:
            result = self._invoke(routine, expr.args, frame, line, as_function=True)
            if result is None:  # pragma: no cover - _invoke returns a function's value
                raise OpsRuntimeError(f"{expr.name} returned no value")
            return result
        if self.model is not None:
            self._usable(expr, frame)
            found = self.model.lookup_applied(expr.name, self._values(expr, frame, line))
            if found is not None:
                return found.get()
        refuse_known_name(expr.name)
        msg = f"{expr.name}(...) is not an array, a function or a model reference"
        raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NAME")

    # -- library calls -------------------------------------------------------

    def _invoke(
        self,
        routine: Routine,
        args: Sequence[ir.Expr | ir.Slice],
        frame: _Frame,
        line: int,
        *,
        as_function: bool,
    ) -> Value | None:
        self._usable(routine, frame)
        routine.check_call(len(args), as_function=as_function)
        actuals = [
            self._argument(routine, i, arg, param, frame, line)
            for i, (arg, param) in enumerate(zip(args, routine.params, strict=False))
        ]

        def warn(code: str, message: str) -> None:
            self._warn(code, f"{routine.name}: {message}", frame, line, message)

        def note(code: str, message: str) -> None:
            self._warn(code, f"{routine.name}: {message}", frame, line, message, info=True)

        context = CallContext(routine.name, line, frame.source, self.model, warn, note, self.output)
        result = routine.run(context, actuals)
        if routine.result is None:
            return None
        if result is None:
            raise OpsRuntimeError(f"{routine.name} returned no value", code="OPS_CALL")
        return convert(result, routine.result)

    def _argument(
        self,
        routine: Routine,
        index: int,
        arg: ir.Expr | ir.Slice,
        param: FType | Param,
        frame: _Frame,
        line: int,
    ) -> Ref | FArray | CName:
        where = _argument_name(routine, index)
        if param is Param.CNAME:
            return submodel_designator(arg, where, self.model)
        if isinstance(arg, ir.Slice):
            raise OpsRuntimeError(f"{where} cannot be a range", code="OPS_CALL")
        place = self._argument_place(arg, frame, line)
        if isinstance(place, Table) and param is not Param.TABLE:
            raise OpsUnsupportedError(
                "a $TABLE passed to a routine that does not interpolate in it",
                f"{where} is the $TABLE {place.name}",
            )
        if isinstance(param, Param):
            if param is not Param.ANY and not isinstance(place, FArray):
                raise OpsRuntimeError(f"{where} must be an array", code="OPS_CALL")
            if param is not Param.ANY and isinstance(place, ArraySection):
                raise OpsUnsupportedError(
                    "a routine's own array passed to a library routine",
                    f"{where} is {place.name}, the elements of {place.base.name} from one on; "
                    "ESATAN's library takes an array of the model, named without subscripts",
                )
            return place
        if isinstance(place, FArray):
            raise OpsRuntimeError(f"{where} must not be a whole array", code="OPS_CALL")
        return self.bind_argument(place, param, where, line)

    def _argument_place(self, arg: ir.Expr, frame: _Frame, line: int) -> Ref | FArray:
        if isinstance(arg, ir.Name):
            key = arg.name.upper()
            if key in frame.parameters:
                value = frame.parameters[key]
                return Constant(value, type_of(value))
            return self._place(arg.name, frame, line)
        if isinstance(arg, ir.Apply):
            element = self._element(arg, frame, line)
            if element is not None:
                return element
            if self.model is not None and not (
                arg.name.upper() in INTRINSICS or arg.name in self.library
            ):
                self._usable(arg, frame)
                found = self.model.lookup_applied(arg.name, self._values(arg, frame, line))
                if found is not None:
                    return found
        value = self._eval(arg, frame, line)
        return Constant(value, type_of(value))
