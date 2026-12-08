"""Run a case file's statements on a session: the part ``.erk`` and ``.ere`` share.

The interpreter (:mod:`..lang.interpreter`) runs the control flow; this
executor gives every other statement its meaning on a
:class:`~.session.WorkbenchSession`:

* declarations of values go to the session's value store; declarations of
  objects (a radiative case, a cavity, a property) reserve the name, and the
  reader of the file creates the object;
* assignments to values, to their elements and -- through the reader -- to
  an object's attributes;
* procedure calls, each bound against its :class:`~..lang.signatures.Signature`
  and handed to the reader's handler; an out-parameter such as ``error_code``
  is given 0, the value the source tool writes for a call it accepted (a call
  this reader refuses is reported, not fed back into the file's flow);
* ``DELETE``, and an expression's attributes and named-argument functions,
  answered by the reader.

Every construct met is counted on a :class:`~pycanha.io.coverage.CoverageTally`
under the name its row has in the reader's coverage table.  Diagnostic codes
take the reader's prefix (``ERK`` or ``ERE``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from ..lang import ast
from ..lang.evaluate import EvaluationError, evaluate
from ..lang.signatures import bind, mixed_arithmetic
from .session import VALUE_KINDS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from pycanha.io.coverage import CoverageTally

    from ..lang.diagnostics import DiagnosticCollector
    from ..lang.evaluate import Value
    from ..lang.signatures import Binding, Matrix, Signature
    from .session import WorkbenchSession

__all__ = ["GEOMETRY_KINDS", "CaseExecutor", "Procedure", "ReportedError", "names_read"]

#: Declaration kinds of geometry, which belongs in the geometry file.
GEOMETRY_KINDS = frozenset({"GEOMETRY", "SHELL", "ASSEMBLY", "BULK", "OPTICAL", "GROUP"})


class ReportedError(EvaluationError):
    """An expression could not be evaluated, and a diagnostic already says why."""


class Procedure(NamedTuple):
    """A procedure a reader runs: its signature and what it does once bound.

    The handler receives the executor, the binding, the call and, for a
    procedure assigned to a name (``p = DEFINE_PROPERTY(...)``), that name.
    """

    signature: Signature
    handler: Callable[[CaseExecutor, Binding, ast.Call, str | None], None]
    assigned: bool = False
    """Called as the value of an assignment rather than as a statement."""


class CaseExecutor:
    """The meaning of a case file's statements; a reader subclasses it.

    The subclass supplies :attr:`procedures` and overrides the object hooks
    (:meth:`declare_object`, :meth:`write_attribute`, :meth:`read_attribute`,
    :meth:`call_function`, :meth:`delete_object`).
    """

    #: Object kinds this file may declare; a reader extends it.
    object_kinds: frozenset[str] = frozenset({"PROPERTY"})

    def __init__(
        self,
        session: WorkbenchSession,
        diagnostics: DiagnosticCollector,
        tally: CoverageTally,
        *,
        prefix: str,
        procedures: Mapping[str, Procedure],
    ) -> None:
        self.session = session
        self.diagnostics = diagnostics
        self.tally = tally
        self.prefix = prefix
        self.procedures = procedures
        self.declared_here: set[str] = set()
        """The names this file declared (not those of the files read before it)."""

    # -- the interpreter's protocol -----------------------------------------

    def execute(self, statement: ast.Statement) -> None:
        """Apply one statement that is not control flow."""
        if isinstance(statement, ast.Declaration):
            self._declaration(statement)
        elif isinstance(statement, ast.Assignment):
            self._assignment(statement)
        elif isinstance(statement, ast.CallStmt):
            call = ast.Call(
                statement.name,
                statement.args,
                statement.positional,
                line=statement.line,
                end_line=statement.end_line,
                source=statement.source,
            )
            self.call(call, None)
        elif isinstance(statement, ast.Delete):
            self._delete(statement)
        elif isinstance(statement, ast.Include):
            self.met("INCLUDE", statement.line)
        elif isinstance(statement, ast.ProcedureDef):
            self.met("user-defined procedure", statement.line)
            self.unsupported(
                "USER_PROCEDURE",
                f"'{statement.name}' is a user-defined procedure; it is not run, so calls to it "
                "are not applied",
                statement.line,
            )
        elif isinstance(statement, ast.Define):
            self.met("DEFINE (substitution)", statement.line)
            self.unsupported(
                "DEFINE",
                f"DEFINE {statement.symbol} is a textual substitution, which is not performed; "
                "the symbol is not replaced",
                statement.line,
            )

    def value(self, expr: ast.Expr, line: int) -> Value | None:
        """Evaluate *expr* on the session; None, reported, when it cannot be."""
        unset = sorted(
            name for name in _plain_names(expr) if self.session.values.is_unassigned(name)
        )
        if unset:
            self.error(
                "UNASSIGNED_VALUE",
                f"{', '.join(unset)} declared but never given a value; the source tool refuses "
                "what reads it, and it is not read here",
                line,
            )
            return None
        try:
            return evaluate(
                expr,
                self.session.values.variables,
                attributes=lambda ref: self.read_attribute(ref, line),
                functions=lambda call: self.call_function(call, line),
            )
        except ReportedError:
            return None
        except EvaluationError as exc:
            self.warning("UNRESOLVED_VALUE", str(exc), line)
            return None

    # -- the binding scope ---------------------------------------------------

    def kind_of(self, name: str) -> str | None:
        """The kind *name* was declared as, in any file of the session."""
        return self.session.kind_of(name)

    def matrix(self, name: str) -> Matrix | None:
        """The REAL matrix *name* holds."""
        return self.session.values.matrix(name)

    # -- procedures ------------------------------------------------------------

    def call(self, call: ast.Call, target: str | None) -> None:
        """Bind a procedure call and run its handler; report one this reader does not run."""
        name = call.name.upper()
        procedure = self.procedures.get(name)
        if procedure is None:
            self.unknown_procedure(call)
            return
        self.met(name, call.line)
        binding = bind(procedure.signature, call, self, self.diagnostics, prefix=self.prefix)
        for argument in binding.arguments.values():
            self.met(f"{name}({argument.param.name})", call.line)
            if argument.param.choices and isinstance(argument.value, str):
                for option in argument.value.split(", "):
                    self.met(f'{name}({argument.param.name}="{option}")', call.line)
        if not binding.complete:
            return
        procedure.handler(self, binding, call, target)
        for variable in binding.outputs.values():
            self.session.values.assign(variable, 0)

    def unknown_procedure(self, call: ast.Call) -> None:
        """A procedure this reader has no entry for."""
        self.met("unknown procedure", call.line)
        self.unsupported(
            "UNKNOWN_PROCEDURE",
            f"{call.name} is not read; whatever it sets is missing from the case",
            call.line,
        )

    # -- object hooks, for the reader ---------------------------------------

    def declare_object(self, statement: ast.Declaration) -> None:
        """Create the object a declaration of an object kind names."""

    def delete_object(self, name: str) -> None:
        """Drop the object *name*."""

    def before_assign(self, name: str, line: int) -> bool:
        """Whether the value *name* may be assigned now; a reader refuses it here."""
        del name, line
        return True

    def after_assign(self, name: str, line: int) -> None:
        """*name* has a new value (or a new element): what follows it is updated here."""

    def write_attribute(self, statement: ast.Assignment) -> None:
        """``obj.ATTRIBUTE = value``: refused unless the reader knows the object."""
        target = statement.target
        self.met("attribute assignment", statement.line)
        self.unsupported(
            "ATTRIBUTE_NOT_READ",
            f"{'.'.join(target.path)} is not set: this attribute is not read",
            statement.line,
        )

    def read_attribute(self, ref: ast.Ref, line: int) -> Value:
        """``obj.ATTRIBUTE`` in an expression: refused unless the reader knows it."""
        self.met("attribute read", line)
        self.unsupported(
            "ATTRIBUTE_NOT_READ",
            f"{'.'.join(ref.path)} has no value here: this attribute is not read",
            line,
        )
        raise ReportedError(".".join(ref.path))

    def call_function(self, call: ast.Call, line: int) -> Value:
        """A function with named arguments: refused unless the reader knows it."""
        self.met("unknown function", line)
        self.unsupported(
            "UNKNOWN_FUNCTION", f"{call.name} is not evaluated; what uses it is not read", line
        )
        raise ReportedError(call.name)

    # -- reporting --------------------------------------------------------------

    def met(self, construct: str, line: int) -> None:
        """Count *construct* in the tally, at the statement being read."""
        self.tally.met(construct, source=self.diagnostics.current_source or "", line=line)

    def info(self, code: str, message: str, line: int) -> None:
        """An INFO with the reader's prefix."""
        self.diagnostics.info(f"{self.prefix}_{code}", message, line=line)

    def warning(self, code: str, message: str, line: int) -> None:
        """A WARNING with the reader's prefix."""
        self.diagnostics.warning(f"{self.prefix}_{code}", message, line=line)

    def unsupported(self, code: str, message: str, line: int) -> None:
        """An UNSUPPORTED with the reader's prefix."""
        self.diagnostics.unsupported(f"{self.prefix}_{code}", message, line=line)

    def error(self, code: str, message: str, line: int) -> None:
        """An ERROR with the reader's prefix."""
        self.diagnostics.error(f"{self.prefix}_{code}", message, line=line)

    # -- statements ----------------------------------------------------------------

    def _declaration(self, statement: ast.Declaration) -> None:
        kind = statement.kind.upper()
        name = statement.name
        line = statement.line
        if kind in GEOMETRY_KINDS:
            self.met("geometry statement", line)
            self.unsupported(
                "GEOMETRY_STATEMENT",
                f"{kind} {name} declares geometry, which a case file does not; it is not read",
                line,
            )
            return
        if kind not in VALUE_KINDS and kind not in self.object_kinds:
            self.met("declaration of another kind", line)
            self.unsupported(
                "DECLARATION_KIND",
                f"{kind} {name} is a kind of symbol this reader does not hold; what uses it is "
                "not read",
                line,
            )
            return
        if name in self.session.symbols:
            # A name is declared once: the source tool refuses the second
            # declaration and keeps the first (DELETE frees the name).
            self.met("declaration of a declared name", line)
            self.error(
                "REDECLARED",
                f"{kind} {name}: '{name}' is already declared as a {self.session.symbols[name]}; "
                "the declaration is refused and the first one is kept",
                line,
            )
            return
        self.met(f"{kind} declaration", line)
        self.session.symbols[name] = kind
        self.declared_here.add(name)
        if kind in self.object_kinds:
            self.declare_object(statement)
            return
        self._declare_value(statement, kind)

    def _declare_value(self, statement: ast.Declaration, kind: str) -> None:
        line = statement.line
        shape: list[int] = []
        for size in statement.dims:
            evaluated = self.value(size, line)
            if isinstance(evaluated, bool) or not isinstance(evaluated, int) or evaluated < 1:
                self.error(
                    "VALUE_TYPE",
                    f"'{statement.name}' has a dimension that is not a positive INTEGER; it is "
                    "declared without a value",
                    line,
                )
                self.session.values.declare(kind, statement.name)
                return
            shape.append(evaluated)
        if statement.init is not None and not self._typed(
            kind, statement.name, statement.init, line
        ):
            self.session.values.declare(kind, statement.name, shape, const=statement.is_const)
            return
        initial = None if statement.init is None else self.value(statement.init, line)
        why = self.session.values.declare(
            kind, statement.name, shape, initial, const=statement.is_const
        )
        if why:
            self.error("VALUE_TYPE", f"{why}; it is left without a value", line)

    def _assignment(self, statement: ast.Assignment) -> None:
        target = statement.target
        line = statement.line
        if target.element_path:
            self.met("attribute of an array element", line)
            self.unsupported(
                "ELEMENT_ATTRIBUTE",
                f"{target.name}[...].{'.'.join(target.element_path)} is not set: an attribute of "
                "one element is not read",
                line,
            )
            return
        if len(target.path) > 1:
            self.write_attribute(statement)
            return
        name = target.name
        kind = self.session.kind_of(name)
        if kind is None or kind not in VALUE_KINDS:
            self._assign_object(statement, kind)
            return
        if target.subscript:
            self._assign_element(statement)
        else:
            self._assign_value(statement, kind)

    def _assign_value(self, statement: ast.Assignment, kind: str) -> None:
        """``name = value`` for a value: typed, then the reader's hooks around the store."""
        name = statement.target.name
        line = statement.line
        self.met("assignment", line)
        if not self._typed(kind, name, statement.value, line):
            return
        value = self.value(statement.value, line)
        if value is None or not self.before_assign(name, line):
            return
        why = self.session.values.assign(name, value)
        if why:
            self.error("VALUE_TYPE", f"{why}; the assignment is not read", line)
            return
        self.after_assign(name, line)

    def _typed(self, kind: str, name: str, expr: ast.Expr, line: int) -> bool:
        """Whether *expr* may be given to a value of *kind*; a REAL takes no INTEGER part."""
        if kind != "REAL":
            return True
        whole = isinstance(expr, ast.Vector | ast.Array) and any(
            isinstance(item, ast.Num) and isinstance(item.value, int) for item in expr.items
        )
        if not (whole or mixed_arithmetic(expr, self.session.kind_of)):
            return True
        self.error(
            "VALUE_TYPE",
            f"'{name}' is a REAL and is given INTEGER arithmetic or INTEGER literals, which the "
            "language does not mix; it is left as it was",
            line,
        )
        return False

    def _assign_object(self, statement: ast.Assignment, kind: str | None) -> None:
        """``name = value`` where name is no value: a procedure's result, or refused."""
        name = statement.target.name
        line = statement.line
        call = statement.value
        procedure = self.procedures.get(call.name.upper()) if isinstance(call, ast.Call) else None
        if kind is None:
            self.met("assignment to an undeclared name", line)
            self.error(
                "UNDECLARED",
                f"'{name}' is assigned without being declared; the assignment is not read",
                line,
            )
        elif procedure is not None and procedure.assigned and isinstance(call, ast.Call):
            self.met("assignment", line)
            self.call(call, name)
        else:
            self.met("assignment to an object", line)
            self.unsupported(
                "ASSIGNMENT_TARGET",
                f"'{name}' is a {kind}; giving it this value is not read",
                line,
            )

    def _assign_element(self, statement: ast.Assignment) -> None:
        target = statement.target
        line = statement.line
        self.met("element assignment", line)
        indices = [self.value(index, line) for index in target.subscript]
        value = self.value(statement.value, line)
        if value is None or any(index is None for index in indices):
            return
        whole = [
            index for index in indices if isinstance(index, int) and not isinstance(index, bool)
        ]
        if len(whole) != len(indices):
            self.error("VALUE_TYPE", f"'{target.name}' is indexed with a non-INTEGER", line)
            return
        if not self.before_assign(target.name, line):
            return
        why = self.session.values.assign_element(target.name, whole, value)
        if why:
            self.error("ELEMENT_ASSIGNMENT", f"{why}; the assignment is not read", line)
            return
        self.after_assign(target.name, line)

    def _delete(self, statement: ast.Delete) -> None:
        line = statement.line
        for name in statement.names:
            self.met("DELETE", line)
            if name not in self.session.symbols:
                self.info(
                    "DELETE_UNKNOWN",
                    f"DELETE {name}: there is no such symbol; nothing is deleted (the source tool "
                    "only warns)",
                    line,
                )
                continue
            self._forget(name)
        for name, _subscript in statement.elements:
            self.met("DELETE of an element", line)
            self.unsupported(
                "DELETE_ELEMENT",
                f"DELETE of '{name}[...]' is not applied: one element is not deleted on its own",
                line,
            )

    def _forget(self, name: str) -> None:
        kind = self.session.symbols.pop(name, None)
        if kind in VALUE_KINDS:
            self.session.values.delete(name)
        else:
            self.delete_object(name)


def tally_structure(statements: Sequence[ast.Statement], executor: CaseExecutor) -> None:
    """Count the control constructs of a file, which the interpreter runs itself."""
    for statement in _walk(statements):
        if isinstance(statement, ast.IfBlock | ast.SwitchBlock):
            executor.met("IF / SWITCH", statement.line)
        elif isinstance(statement, ast.ForBlock | ast.WhileBlock | ast.RepeatBlock):
            executor.met("FOR / WHILE / REPEAT", statement.line)


def _walk(statements: Sequence[ast.Statement]) -> Iterator[ast.Statement]:
    for statement in statements:
        yield statement
        if isinstance(statement, ast.IfBlock):
            yield from _walk(statement.body)
            yield from _walk(statement.orelse)
        elif isinstance(statement, ast.ForBlock | ast.WhileBlock | ast.RepeatBlock):
            yield from _walk(statement.body)
        elif isinstance(statement, ast.SwitchBlock):
            for case in statement.cases:
                yield from _walk(case.body)


def names_read(expr: ast.Expr) -> set[str]:
    """The bare names *expr* reads."""
    return set(_plain_names(expr))


def _plain_names(expr: ast.Expr) -> Iterator[str]:
    """Every bare name *expr* reads (not an attribute, not an argument name)."""
    pending: list[ast.Expr] = [expr]
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Ref):
            if len(current.path) == 1:
                yield current.name
        elif isinstance(current, ast.Index):
            pending.extend((current.target, *current.indices))
        elif isinstance(current, ast.Vector | ast.Array):
            pending.extend(current.items)
        elif isinstance(current, ast.BinOp):
            pending.extend((current.left, current.right))
        elif isinstance(current, ast.UnaryOp):
            pending.append(current.operand)
        elif isinstance(current, ast.Call) and not current.args:
            pending.extend(current.positional)
