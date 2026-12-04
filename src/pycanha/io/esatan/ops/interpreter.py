"""Run an operations block, statement by statement, against a model.

Names resolve in this order: a ``PARAMETER`` or a variable of the block; a
name of the model (:class:`~.model.ModelView`: node and conductor entities,
constants, arrays); a Fortran intrinsic.  A name found nowhere is a new local variable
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

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from ..lang.diagnostics import DiagnosticCollector as EsatanCollector
from . import ir
from .errors import OpsError, OpsRuntimeError, OpsSyntaxError, OpsUnsupportedError
from .fortran_intrinsics import INTRINSICS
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
from .storage import Constant, FArray, Ref, Substring, Variable

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...diagnostics import DiagnosticCollector
    from .model import ModelView

__all__ = ["Interpreter", "OpsStop"]

#: Most passes of a WHILE or REPEAT loop ESATAN allows.
LOOP_LIMIT = 99_000

_TYPES = {
    "INTEGER": FType.INTEGER,
    "REAL": FType.REAL,
    "DOUBLE PRECISION": FType.DOUBLE,
    "LOGICAL": FType.LOGICAL,
    "CHARACTER": FType.CHARACTER,
}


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


class _Frame:
    """The local state of one run of one block."""

    def __init__(self, block: ir.Block) -> None:
        self.source = block.source
        self.names: dict[str, Variable | FArray] = {}
        self.parameters: dict[str, Value] = {}
        self.declared: set[int] = set()


class Interpreter:
    """Runs operations blocks.

    ``model`` gives the model's names (``None``: a block of local variables
    only).  ``genmor`` runs the data-block code where a block says
    ``GENMOR``; without it, reaching ``GENMOR`` is refused.  Warnings go to
    ``diagnostics``.
    """

    def __init__(
        self,
        model: ModelView | None = None,
        *,
        diagnostics: DiagnosticCollector | None = None,
        genmor: Callable[[], None] | None = None,
        loop_limit: int = LOOP_LIMIT,
    ) -> None:
        if diagnostics is None:
            diagnostics = EsatanCollector(operation="Run ESATAN operations blocks")
        self.model = model
        self.diagnostics = diagnostics
        self.genmor = genmor
        self.loop_limit = loop_limit
        self._labels: dict[int, tuple[tuple[ir.Stmt, ...], dict[int, int]]] = {}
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
        A strict collector makes either raise :class:`~.errors.OpsUnsupportedError`
        instead.  Errors in the block itself (an undefined variable, an unknown
        node...) raise.
        """
        frame = _Frame(block)
        for refused in block.refused():
            if not refused.executable:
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
        i = 0
        while i < len(body):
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

    def _label_index(self, body: tuple[ir.Stmt, ...]) -> dict[int, int]:
        cached = self._labels.get(id(body))
        if cached is not None and cached[0] is body:
            return cached[1]
        index = {stmt.label: i for i, stmt in enumerate(body) if stmt.label is not None}
        self._labels[id(body)] = (body, index)
        return index

    def _refuse(self, error: OpsUnsupportedError, frame: _Frame) -> None:
        """Report a refused construct once, or raise it under a strict collector."""
        if getattr(self.diagnostics, "strict", False):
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

    def _warn(self, code: str, message: str, frame: _Frame, line: int, key: str = "") -> None:
        token = (code, frame.source, line, key)
        if token not in self._warned:
            self._warned.add(token)
            self.diagnostics.warning(code, message, line=line, source=frame.source)

    # -- statements ----------------------------------------------------------

    def _assign(self, stmt: ir.Assign, frame: _Frame) -> None:
        value = self._eval(stmt.value, frame, stmt.line)
        self._target(stmt.target, frame, stmt.line).set(value)

    def _call(self, stmt: ir.Call, _frame: _Frame) -> None:
        msg = f"CALL {stmt.name}: no library routines are attached yet"
        raise OpsRuntimeError(msg, code="OPS_UNKNOWN_ROUTINE")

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
            if key in frame.names or key in frame.parameters:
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
            else:
                frame.names[key] = Variable(key, ftype, length)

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

    def _place(self, name: str, frame: _Frame, line: int) -> Ref | FArray:
        """The variable, model entity or array ``name``; a new local if unknown."""
        key = name.upper()
        local = frame.names.get(key)
        if local is not None:
            return local
        if self.model is not None:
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
        op = expr.op
        left = self._eval(expr.left, frame, line)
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
        if self.model is not None:
            found = self.model.lookup_applied(expr.name, self._values(expr, frame, line))
            if found is not None:
                return found.get()
        msg = f"{expr.name}(...) is not an array, a function or a model reference"
        raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NAME")
