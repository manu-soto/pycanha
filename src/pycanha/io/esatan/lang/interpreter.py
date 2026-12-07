"""Run a Workbench statement stream in order, its control flow included.

The language is sequential, and ``IF``, ``SWITCH``, ``FOR``, ``WHILE`` and
``REPEAT`` decide which statements run and how many times.  This module owns
that part and nothing else.  What a declaration, an assignment or a call means
belongs to the reader running the statements -- geometry today, a radiative or
an analysis case later -- which supplies it as an :class:`Executor`: the
interpreter hands it every statement that is not control flow, and asks it for
the value of every test, so that the reader's own symbols, attributes and
diagnostics apply.

The semantics kept here are the ones every reader shares:

* **One scope.**  The language does not allow a declaration inside a control
  construct, so there are no block scopes: a loop counter is an ordinary
  variable of the model and keeps its last value after the loop.  A
  declaration met inside a construct is refused, as the language refuses it.
* **Tests are logical.**  The language is strongly typed, so a test that is not
  TRUE or FALSE -- or that cannot be evaluated -- is refused: an ``IF`` runs
  neither branch and a loop stops, with an error either way.
* **SWITCH** takes an integer and runs the first ``CASE`` equal to it, else the
  ``DEFAULT``.  The language requires at least one ``CASE``, a ``DEFAULT`` and
  a statement in every arm; a ``SWITCH`` without them is refused whole.
* **A loop runs until its test says otherwise**, up to ``max_iterations``
  passes; a loop still running then is stopped with an error.
* **An INCLUDE belongs to its branch**: the parser splices an included file in
  place, inside a construct too, so only the branch taken reads it.

Diagnostic codes carry the reader's prefix (``ERG`` for geometry), so a
reader's diagnostics stay one family.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from . import ast
from .evaluate import EvaluationError, as_int

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .diagnostics import DiagnosticCollector
    from .evaluate import Value

__all__ = ["DEFAULT_MAX_ITERATIONS", "Executor", "Interpreter"]

#: Passes one loop may run before it is stopped.
DEFAULT_MAX_ITERATIONS = 100_000

#: The constructs the interpreter runs itself.
_CONTROL = (ast.IfBlock, ast.ForBlock, ast.WhileBlock, ast.RepeatBlock, ast.SwitchBlock)


class Executor(Protocol):
    """What a reader supplies: the meaning of every statement that is not control flow.

    A reader whose objects carry attributes, or that answers functions with
    named arguments (a radiative case's ``NUM_ORBIT_POSITIONS``,
    ``IN_ECLIPSE``), gives them to :func:`~.evaluate.evaluate` as its
    ``attributes`` and ``functions`` hooks inside :meth:`value`; the
    interpreter needs nothing more, since every test goes through it.
    """

    def execute(self, statement: ast.Statement) -> None:
        """Apply one statement: a declaration, an assignment, a call, a deletion."""

    def value(self, expr: ast.Expr, line: int) -> Value | None:
        """Evaluate *expr* against the reader's symbols; None, reported, when it cannot be."""


class Interpreter:
    """Runs statements through an :class:`Executor`, executing their control flow.

    One instance runs one statement stream: it counts the constructs around the
    statement it runs, to refuse a declaration inside one, so a body that is a
    scope of its own (a user procedure, later) gets an instance of its own.
    """

    def __init__(
        self,
        executor: Executor,
        diagnostics: DiagnosticCollector,
        *,
        prefix: str,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
    ) -> None:
        self.executor = executor
        self.diagnostics = diagnostics
        self.prefix = prefix
        self.max_iterations = max_iterations
        self._depth = 0
        """How many constructs enclose the statement being run."""

    def run(self, statements: Iterable[ast.Statement]) -> None:
        """Run *statements* in order; diagnostics name the file each comes from."""
        before = self.diagnostics.current_source
        try:
            for statement in statements:
                self._statement(statement)
        finally:
            self.diagnostics.current_source = before

    # -- dispatch ----------------------------------------------------------

    def _statement(self, statement: ast.Statement) -> None:
        self.diagnostics.current_source = statement.source or None
        if isinstance(statement, _CONTROL):
            self._depth += 1
            try:
                self._control(statement)
            finally:
                self._depth -= 1
        elif self._depth and isinstance(statement, ast.Declaration):
            self._error(
                "DECLARATION_IN_BLOCK",
                f"'{statement.name}' is declared inside a control construct, which the "
                "language does not allow; the declaration was skipped",
                statement.line,
            )
        else:
            self.executor.execute(statement)

    def _control(
        self,
        statement: ast.IfBlock | ast.ForBlock | ast.WhileBlock | ast.RepeatBlock | ast.SwitchBlock,
    ) -> None:
        if isinstance(statement, ast.IfBlock):
            self._if(statement)
        elif isinstance(statement, ast.SwitchBlock):
            self._switch(statement)
        elif isinstance(statement, ast.ForBlock):
            self._for(statement)
        elif isinstance(statement, ast.WhileBlock):
            self._loop(statement, statement.test, statement.body, test_first=True)
        else:
            self._loop(statement, statement.test, statement.body, test_first=False)

    def _block(self, statements: Sequence[ast.Statement]) -> None:
        for statement in statements:
            self._statement(statement)

    # -- selection ---------------------------------------------------------

    def _if(self, block: ast.IfBlock) -> None:
        test = self._test(block.test, "IF", block.line)
        if test is not None:
            self._block(block.body if test else block.orelse)

    def _switch(self, block: ast.SwitchBlock) -> None:
        defaults = [case for case in block.cases if case.value is None]
        if len(defaults) != 1 or len(block.cases) < 2 or any(not case.body for case in block.cases):
            self._error(
                "SWITCH_FORM",
                "a SWITCH needs at least one CASE, one DEFAULT and a statement in every arm; "
                "it was skipped",
                block.line,
            )
            return
        subject = self._integer(block.subject, "SWITCH", block.line)
        if subject is None:
            return
        for case in block.cases:
            if case.value is None:
                continue
            value = self._integer(case.value, "CASE", case.line)
            if value is None:
                return
            if value == subject:
                self._block(case.body)
                return
        self._block(defaults[0].body)

    # -- iteration ---------------------------------------------------------

    def _for(self, block: ast.ForBlock) -> None:
        if block.test is None:
            self._error(
                "LOOP_TEST", "a FOR loop without a test cannot end; it was skipped", block.line
            )
            return
        if block.init is not None:
            self.executor.execute(block.init)
        self._loop(block, block.test, block.body, test_first=True, step=block.step)

    def _loop(
        self,
        block: ast.ForBlock | ast.WhileBlock | ast.RepeatBlock,
        test: ast.Expr,
        body: Sequence[ast.Statement],
        *,
        test_first: bool,
        step: ast.Assignment | None = None,
    ) -> None:
        """Run a loop: WHILE and FOR go on while the test holds, REPEAT until it does."""
        keyword = type(block).__name__.removesuffix("Block").upper()
        passes = 0
        while True:
            if test_first or passes:
                result = self._test(test, keyword, block.line)
                if result is None or result != test_first:
                    return
            if passes == self.max_iterations:
                self._error(
                    "LOOP_LIMIT",
                    f"the {keyword} loop ran {passes} times without ending (max_iterations); "
                    "it was stopped",
                    block.line,
                )
                return
            passes += 1
            self._block(body)
            if step is not None:
                self.executor.execute(step)

    # -- tests -------------------------------------------------------------

    def _test(self, expr: ast.Expr, keyword: str, line: int) -> bool | None:
        """A test's value, or None -- reported -- when it is not TRUE or FALSE."""
        value = self.executor.value(expr, line)
        if isinstance(value, bool):
            return value
        reason = "could not be evaluated" if value is None else f"is {value!r}, not TRUE or FALSE"
        self._error("TEST_VALUE", f"the {keyword} test {reason}; the construct was skipped", line)
        return None

    def _integer(self, expr: ast.Expr, keyword: str, line: int) -> int | None:
        """A SWITCH subject or CASE value as an integer, or None -- reported."""
        value = self.executor.value(expr, line)
        if value is not None and not isinstance(value, bool):
            try:
                return as_int(value)
            except EvaluationError:
                pass
        reason = "could not be evaluated" if value is None else f"is {value!r}, not an integer"
        self._error("TEST_VALUE", f"the {keyword} value {reason}; the SWITCH was skipped", line)
        return None

    def _error(self, code: str, message: str, line: int) -> None:
        self.diagnostics.error(f"{self.prefix}_{code}", message, line=line)
