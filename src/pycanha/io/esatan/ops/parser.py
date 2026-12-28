"""Read an operations block into the statement tree of :mod:`.ir`.

Two steps.  Each logical statement is first read on its own into either a
simple statement or one of the delimiters of a structured statement (``IF
(...) THEN``, ``ELSE``, ``END IF``, ``DO``, ``END DO``, ``WHILE``,
``ENDWHILE``, ``REPEAT``, ``UNTIL``, ``SELECT CASE``, ``CASE``, ``END
SELECT``); the delimiters are then nested into blocks.

A ``DO`` with a label ends at the statement carrying that label, which belongs
to the loop.  A label on an ``END IF``, ``END DO``, ``ENDWHILE``, ``UNTIL`` or
``END SELECT`` becomes a labelled :class:`~.ir.Continue` where the jump lands,
so ``GOTO`` only ever looks for statements.

Constructs that are valid but not run by this package -- input / output,
``COMMON``, ``DATA``, computed ``GOTO``... -- become :class:`~.ir.Refused`
statements named after the construct; constructs that are not valid are
syntax errors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import ir
from .errors import OpsSyntaxError, OpsUnsupportedError
from .expressions import ExpressionParser
from .lexer import Token, TokenKind, tokenize
from .source import LogicalLine, logical_lines

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...diagnostics import DiagnosticCollector

__all__ = ["parse_block", "parse_lines"]

#: Specification statements this package does not take: they change the
#: meaning of the whole block, so a block holding one cannot run.
_REFUSED_SPECIFICATIONS = frozenset(
    {
        "BLOCK",
        "COMMON",
        "COMPLEX",
        "DATA",
        "ENTRY",
        "EQUIVALENCE",
        "EXTERNAL",
        "FUNCTION",
        "IMPLICIT",
        "INTRINSIC",
        "NAMELIST",
        "PROGRAM",
        "SAVE",
        "SUBROUTINE",
    }
)
#: Executable statements this package does not run yet; they fail when reached.
_REFUSED_EXECUTABLES = frozenset(
    {
        "ASSIGN",
        "BACKSPACE",
        "ENDFILE",
        "INQUIRE",
        "PAUSE",
        "READ",
        "REWIND",
    }
)
#: Listing output: reports only, kept as :class:`~.ir.Io`.
_OUTPUT_STATEMENTS = frozenset({"CLOSE", "OPEN", "PRINT", "WRITE"})
#: ``INTEGER*4`` and friends that mean a type this package has.
_SIZED_TYPES = {
    ("INTEGER", 4): "INTEGER",
    ("REAL", 4): "REAL",
    ("REAL", 8): "DOUBLE PRECISION",
    ("LOGICAL", 4): "LOGICAL",
}
_FORMAT_RE = re.compile(r"FORMAT\s*\(", re.IGNORECASE)
_WORD_RE = re.compile(r"\s*[A-Za-z]+")
#: Words that open or split a structured statement (IF only with THEN).
_OPENERS = frozenset(
    {"IF", "ELSEIF", "ELSE", "END", "DO", "DOWHILE", "WHILE", "UNTIL", "REPEAT", "SELECT"}
    | {"SELECTCASE", "CASE", "ENDIF", "ENDDO", "ENDWHILE", "ENDSELECT"}
)
#: Words of the specification statements: a refused one stops the whole block.
_SPECIFICATION_WORDS = frozenset(
    {"INTEGER", "REAL", "DOUBLE", "DOUBLEPRECISION", "LOGICAL", "CHARACTER", "DIMENSION"}
    | {"PARAMETER"}
    | _REFUSED_SPECIFICATIONS
)
#: The words that close or split a structured statement.
_DELIMITERS = frozenset(
    {"ELSEIF", "ELSE", "ENDIF", "ENDDO", "ENDWHILE", "UNTIL", "CASE", "CASEDEFAULT", "ENDSELECT"}
)


def parse_block(
    text: str,
    *,
    name: str = "",
    first_line: int = 1,
    source: str = "",
    submodel: str = "",
    diagnostics: DiagnosticCollector | None = None,
) -> ir.Block:
    """Read the text of one operations block.

    ``name`` is the block keyword (``"$VARIABLES1"``), ``first_line`` the
    file line of the text's first line and ``source`` the file, both for
    messages; ``submodel`` is the submodel that holds the block.  Syntax
    errors raise :class:`~.errors.OpsSyntaxError`.  A construct this package
    does not run is kept as a refused statement and
    reported to ``diagnostics`` as ``OPS_UNSUPPORTED`` (a strict collector
    raises).  Refusals that leave the block's structure unknown -- a refused
    ``IF ... THEN`` or ``DO`` head, DO loops sharing a terminal statement --
    raise :class:`~.errors.OpsUnsupportedError`.
    """
    lines = logical_lines(text, first_line=first_line, source=source)
    return parse_lines(lines, name=name, source=source, submodel=submodel, diagnostics=diagnostics)


def parse_lines(
    lines: list[LogicalLine],
    *,
    name: str = "",
    source: str = "",
    submodel: str = "",
    diagnostics: DiagnosticCollector | None = None,
) -> ir.Block:
    """Read logical statements already split by :func:`~.source.logical_lines`."""
    block = ir.Block(name, _Nester(lines, source).parse(), source, submodel)
    if diagnostics is not None:
        for refused in block.refused():
            message = f"{refused.construct}: {refused.text!r} is not run"
            diagnostics.unsupported("OPS_UNSUPPORTED", message, line=refused.line, source=source)
    return block


@dataclass(frozen=True, slots=True)
class _Head:
    """One logical statement read on its own."""

    kind: str  # "STMT", an opener ("IF", "DO"...) or a delimiter
    where: LogicalLine
    stmt: ir.Stmt | None = None
    expr: ir.Expr | None = None
    loop: tuple[str, ir.Expr, ir.Expr, ir.Expr | None] | None = None
    end_label: int | None = None
    ranges: tuple[ir.CaseRange, ...] = ()


# -- nesting -------------------------------------------------------------------


class _Nester:
    """Nests the statements of a block into its structured statements."""

    def __init__(self, lines: list[LogicalLine], source: str) -> None:
        self.lines = lines
        self.pos = 0
        self.source = source
        self.do_labels: list[int] = []

    def parse(self) -> tuple[ir.Stmt, ...]:
        body, _ = self._body((), None)
        return body

    def _body(
        self, stops: tuple[str, ...], do_label: int | None
    ) -> tuple[tuple[ir.Stmt, ...], _Head | None]:
        """Statements up to one of ``stops`` (returned) or to label ``do_label``.

        The last of ``stops`` is the statement that closes the construct,
        named when the block ends before it.
        """
        out: list[ir.Stmt] = []
        while self.pos < len(self.lines):
            where = self.lines[self.pos]
            self.pos += 1
            if where.label is not None and _FORMAT_RE.match(where.text):
                # A FORMAT statement always has a label; its edit descriptors
                # are not tokens of the language.
                stmt = ir.Io("FORMAT", where.text, line=where.line, label=where.label)
                head = _Head("STMT", where, stmt=stmt)
            else:
                head = self._read(where)
            if head.kind in stops:
                return tuple(out), head
            if head.kind in _DELIMITERS:
                raise self._error(where, f"{_spelling(head.kind)} without its opening statement")
            if where.label in self.do_labels and where.label != do_label:
                msg = f"the DO loop ending at label {where.label} ends inside a nested block"
                raise self._error(where, msg)
            out.extend(self._statement(head))
            if do_label is not None and where.label == do_label:
                return tuple(out), None
        if stops or do_label is not None:
            wanted = f"label {do_label}" if do_label is not None else _spelling(stops[-1])
            last = self.lines[-1] if self.lines else LogicalLine("", 0)
            raise self._error(last, f"the block ends before {wanted}")
        return tuple(out), None

    def _read(self, where: LogicalLine) -> _Head:
        """One statement; a construct refused inside it refuses the statement."""
        construct = where.refused
        if not construct:
            try:
                return _StatementReader(where, self.source).read()
            except OpsUnsupportedError as error:
                if _opens_block(where.text):
                    raise
                construct = error.construct
        stmt = ir.Refused(
            construct,
            where.text,
            executable=_first_word(where.text) not in _SPECIFICATION_WORDS,
            line=where.line,
            label=where.label,
        )
        return _Head("STMT", where, stmt=stmt)

    def _until(self, *stops: str) -> tuple[tuple[ir.Stmt, ...], _Head]:
        body, head = self._body(stops, None)
        if head is None:  # pragma: no cover - _body raises when the stops are missing
            raise OpsSyntaxError("unterminated block", source=self.source)
        return body, head

    def _statement(self, head: _Head) -> list[ir.Stmt]:
        builders: dict[str, Callable[[_Head], list[ir.Stmt]]] = {
            "IF": self._if_block,
            "DO": self._do_loop,
            "DOWHILE": self._do_while,
            "WHILE": self._while,
            "REPEAT": self._repeat,
            "SELECT": self._select,
        }
        builder = builders.get(head.kind)
        if builder is not None:
            return builder(head)
        if head.stmt is None:  # pragma: no cover - every other kind is a statement
            raise self._error(head.where, f"cannot place {head.kind}")
        return [head.stmt]

    def _if_block(self, head: _Head) -> list[ir.Stmt]:
        branches: list[ir.Branch] = []
        condition = _expr(head)
        orelse: tuple[ir.Stmt, ...] = ()
        while True:
            body, closer = self._until("ELSEIF", "ELSE", "ENDIF")
            branches.append(ir.Branch(condition, body))
            if closer.kind == "ELSEIF":
                condition = _expr(closer)
                continue
            if closer.kind == "ELSE":
                orelse, closer = self._until("ENDIF")
            break
        stmt = ir.IfBlock(tuple(branches), orelse, line=head.where.line, label=head.where.label)
        return [stmt, *_landing(closer)]

    def _loop_body(self, head: _Head) -> tuple[ir.Stmt, ...]:
        label = head.end_label
        if label is None:
            body, end_do = self._until("ENDDO")
            return body + tuple(_landing(end_do))
        self.do_labels.append(label)
        body, closer = self._body(("ENDDO",), label)
        self.do_labels.pop()
        if closer is not None:
            if closer.where.label != label:
                raise self._error(closer.where, f"END DO of the loop ending at label {label}")
            body += tuple(_landing(closer))
        if label in self.do_labels:
            raise OpsUnsupportedError(
                "DO loops sharing a terminal statement",
                line=head.where.line,
                source=self.source,
            )
        return body

    def _do_loop(self, head: _Head) -> list[ir.Stmt]:
        if head.loop is None:  # pragma: no cover - a DO head always has its control
            raise self._error(head.where, "DO without its control")
        variable, start, stop, step = head.loop
        body = self._loop_body(head)
        where = head.where
        return [ir.DoLoop(variable, start, stop, step, body, line=where.line, label=where.label)]

    def _do_while(self, head: _Head) -> list[ir.Stmt]:
        body = self._loop_body(head)
        return [ir.DoWhile(_expr(head), body, line=head.where.line, label=head.where.label)]

    def _while(self, head: _Head) -> list[ir.Stmt]:
        body, closer = self._until("ENDWHILE")
        body += tuple(_landing(closer))
        return [ir.While(_expr(head), body, line=head.where.line, label=head.where.label)]

    def _repeat(self, head: _Head) -> list[ir.Stmt]:
        body, closer = self._until("UNTIL")
        body += tuple(_landing(closer))
        return [ir.Repeat(body, _expr(closer), line=head.where.line, label=head.where.label)]

    def _select(self, head: _Head) -> list[ir.Stmt]:
        body, closer = self._until("CASE", "CASEDEFAULT", "ENDSELECT")
        if body:
            raise self._error(head.where, "statements between SELECT CASE and its first CASE")
        cases: list[ir.Case] = []
        default: tuple[ir.Stmt, ...] | None = None
        while closer.kind != "ENDSELECT":
            opened = closer
            body, closer = self._until("CASE", "CASEDEFAULT", "ENDSELECT")
            if opened.kind == "CASE":
                cases.append(ir.Case(opened.ranges, body))
            elif default is None:
                default = body
            else:
                raise self._error(opened.where, "a second CASE ELSE")
        stmt = ir.SelectCase(
            _expr(head),
            tuple(cases),
            default or (),
            line=head.where.line,
            label=head.where.label,
        )
        return [stmt, *_landing(closer)]

    def _error(self, where: LogicalLine, message: str) -> OpsSyntaxError:
        return OpsSyntaxError(message, line=where.line, source=self.source)


def _first_word(text: str) -> str:
    match = _WORD_RE.match(text)
    return match.group().upper() if match else ""


def _opens_block(text: str) -> bool:
    """True for a statement that opens or splits a structured statement."""
    word = _first_word(text)
    if word == "IF":
        return text.upper().replace(" ", "").endswith("THEN")
    return word in _OPENERS


def _expr(head: _Head) -> ir.Expr:
    if head.expr is None:  # pragma: no cover - the heads read here all carry one
        raise OpsSyntaxError(f"{head.kind} without its expression", line=head.where.line)
    return head.expr


def _landing(closer: _Head) -> list[ir.Stmt]:
    """A labelled CONTINUE standing for a labelled closing statement."""
    if closer.where.label is None:
        return []
    return [ir.Continue(line=closer.where.line, label=closer.where.label)]


def _spelling(kind: str) -> str:
    return {
        "ELSEIF": "ELSE IF",
        "ENDIF": "END IF",
        "ENDDO": "END DO",
        "CASEDEFAULT": "CASE ELSE",
        "ENDSELECT": "END SELECT",
    }.get(kind, kind)


# -- one statement -------------------------------------------------------------


class _StatementReader(ExpressionParser):
    """Reads one logical statement into a :class:`_Head`."""

    def __init__(self, where: LogicalLine, source: str) -> None:
        tokens = tokenize(where.text, line=where.line, source=source)
        super().__init__(tokens, line=where.line, source=source)
        self.where = where

    def read(self) -> _Head:
        first = self.peek()
        if first is None or first.kind is not TokenKind.NAME:
            raise self.error(f"cannot read {self.where.text!r}")
        if self._is_assignment(first):
            return self._simple(self._assignment())
        return self._keyword(first.text.upper())

    # -- helpers -----------------------------------------------------------

    def _simple(self, stmt: ir.Stmt) -> _Head:
        return _Head("STMT", self.where, stmt=stmt)

    def _head(
        self,
        kind: str,
        *,
        expr: ir.Expr | None = None,
        loop: tuple[str, ir.Expr, ir.Expr, ir.Expr | None] | None = None,
        end_label: int | None = None,
        ranges: tuple[ir.CaseRange, ...] = (),
    ) -> _Head:
        return _Head(kind, self.where, expr=expr, loop=loop, end_label=end_label, ranges=ranges)

    def _refused(self, construct: str, *, executable: bool) -> _Head:
        stmt = ir.Refused(
            construct,
            self.where.text,
            executable,
            line=self.where.line,
            label=self.where.label,
        )
        return self._simple(stmt)

    def _closing(self, j: int) -> int:
        """Index of the parenthesis closing the one at token ``j``."""
        depth = 0
        for k in range(j, len(self.tokens)):
            if self.tokens[k].is_op("("):
                depth += 1
            elif self.tokens[k].is_op(")"):
                depth -= 1
                if depth == 0:
                    return k
        raise self.error("unbalanced parentheses")

    def _top_level_equals(self) -> int | None:
        depth = 0
        for k, token in enumerate(self.tokens):
            if token.is_op("("):
                depth += 1
            elif token.is_op(")"):
                depth -= 1
            elif token.is_op("=") and depth == 0:
                return k
        return None

    def _is_assignment(self, first: Token) -> bool:
        equals = self._top_level_equals()
        if equals is None:
            return False
        second = self.peek(1)
        if first.is_name("IF", "DO") and second is not None and second.is_op("("):
            # ``IF (...) X = 1`` is a logical IF; ``IF(2) = 1`` an assignment.
            return self._closing(1) + 1 == equals
        if first.is_name("DO"):
            return equals == 1
        return True

    def _condition(self) -> ir.Expr:
        self.expect_op("(")
        condition = self.expression()
        self.expect_op(")")
        return condition

    def _expect_name(self, *words: str) -> None:
        token = self.peek()
        if token is None or not token.is_name(*words):
            raise self.error(f"expected {' or '.join(words)}")
        self.take()

    def _label_operand(self) -> int:
        token = self.take()
        if token.kind is not TokenKind.INTEGER:
            raise self.error(f"expected a statement label, found {token.text!r}")
        return int(token.text)

    # -- statements --------------------------------------------------------

    def _assignment(self) -> ir.Assign:
        first = self.take()
        target = self._named(first)
        if not isinstance(target, ir.Name | ir.Apply):  # pragma: no cover - _named returns these
            raise self.error("cannot assign to this")
        self.expect_op("=")
        value = self.expression()
        self.expect_end()
        return ir.Assign(target, value, line=self.where.line, label=self.where.label)

    def _keyword(self, word: str) -> _Head:
        if word in _REFUSED_SPECIFICATIONS:
            return self._refused(word, executable=False)
        if word in _REFUSED_EXECUTABLES:
            return self._refused(word, executable=True)
        if word in _OUTPUT_STATEMENTS:
            return self._output(word)
        readers: dict[str, Callable[[], _Head]] = {
            "IF": self._if,
            "ELSEIF": self._else_if,
            "ELSE": self._else,
            "END": self._end,
            "ENDIF": lambda: self._bare("ENDIF"),
            "ENDDO": lambda: self._bare("ENDDO"),
            "ENDWHILE": lambda: self._bare("ENDWHILE"),
            "ENDSELECT": lambda: self._bare("ENDSELECT"),
            "DO": self._do,
            "DOWHILE": self._do,
            "WHILE": lambda: self._opener_with_condition("WHILE"),
            "UNTIL": lambda: self._opener_with_condition("UNTIL"),
            "REPEAT": lambda: self._bare("REPEAT"),
            "SELECT": self._select,
            "SELECTCASE": self._select,
            "CASE": self._case,
            "CALL": self._call,
            "GOTO": self._goto,
            "GO": self._goto,
            "CONTINUE": lambda: self._simple_word(ir.Continue),
            "RETURN": lambda: self._simple_word(ir.Return),
            "GENMOR": lambda: self._simple_word(ir.Genmor),
            "STOP": self._stop,
            "PARAMETER": self._parameter,
            "DIMENSION": self._dimension,
        }
        reader = readers.get(word)
        if reader is not None:
            return reader()
        if word in {"INTEGER", "REAL", "DOUBLE", "DOUBLEPRECISION", "LOGICAL", "CHARACTER"}:
            return self._declaration()
        raise self.error(f"cannot read {self.where.text!r}")

    def _output(self, word: str) -> _Head:
        if word == "WRITE":
            # WRITE(6, ...) and WRITE(*, ...) go to the listing; a unit given
            # by a name may be a CHARACTER variable, an internal file whose
            # value the statement changes.
            unit = self.peek(2)
            following = self.peek(3)
            if not (
                self.peek(1) is not None
                and self.tokens[1].is_op("(")
                and unit is not None
                and (unit.kind is TokenKind.INTEGER or unit.is_op("*"))
                and following is not None
                and following.is_op(",", ")")
            ):
                return self._refused("WRITE to a unit given by name", executable=True)
        stmt = ir.Io(word, self.where.text, line=self.where.line, label=self.where.label)
        return self._simple(stmt)

    def _bare(self, kind: str) -> _Head:
        self.take()
        self.expect_end()
        return self._head(kind)

    def _simple_word(self, form: type[ir.Continue | ir.Return | ir.Genmor]) -> _Head:
        self.take()
        self.expect_end()
        return self._simple(form(line=self.where.line, label=self.where.label))

    def _opener_with_condition(self, kind: str) -> _Head:
        self.take()
        condition = self._condition()
        self.expect_end()
        return self._head(kind, expr=condition)

    def _if(self) -> _Head:
        self.take()
        condition = self._condition()
        following = self.peek()
        if following is None:
            raise self.error("IF without a statement")
        if following.is_name("THEN"):
            self.take()
            self.expect_end()
            return self._head("IF", expr=condition)
        if following.kind is TokenKind.INTEGER:
            return self._refused("arithmetic IF", executable=True)
        inner_where = LogicalLine(self.where.text[following.column :], self.where.line)
        inner = _StatementReader(inner_where, self.source).read().stmt
        if (
            inner is None
            or isinstance(inner, ir.Declaration | ir.Parameter | ir.IfBlock)
            or (isinstance(inner, ir.Refused) and not inner.executable)
        ):
            raise self.error("a logical IF holds one simple executable statement")
        branch = ir.Branch(condition, (inner,))
        stmt = ir.IfBlock((branch,), line=self.where.line, label=self.where.label)
        return self._simple(stmt)

    def _else_if(self) -> _Head:
        self.take()
        condition = self._condition()
        self._expect_name("THEN")
        self.expect_end()
        return self._head("ELSEIF", expr=condition)

    def _else(self) -> _Head:
        self.take()
        if self.peek() is None:
            return self._head("ELSE")
        self._expect_name("IF")
        condition = self._condition()
        self._expect_name("THEN")
        self.expect_end()
        return self._head("ELSEIF", expr=condition)

    def _end(self) -> _Head:
        self.take()
        token = self.peek()
        if token is None:
            return self._refused("END", executable=False)
        closers = {"IF": "ENDIF", "DO": "ENDDO", "WHILE": "ENDWHILE", "SELECT": "ENDSELECT"}
        kind = closers.get(token.text.upper()) if token.kind is TokenKind.NAME else None
        if kind is None:
            raise self.error(f"cannot read {self.where.text!r}")
        self.take()
        self.expect_end()
        return self._head(kind)

    def _do(self) -> _Head:
        word = self.take().text.upper()
        label: int | None = None
        if word == "DO":
            token = self.peek()
            if token is not None and token.kind is TokenKind.INTEGER:
                label = self._label_operand()
                if self.at_op(","):
                    self.take()
            if self.peek() is None:
                return self._refused("DO without loop control", executable=True)
            token = self.peek()
            if token is not None and token.is_name("WHILE"):
                self.take()
                word = "DOWHILE"
        if word == "DOWHILE":
            condition = self._condition()
            self.expect_end()
            return self._head("DOWHILE", expr=condition, end_label=label)
        variable = self.take()
        if variable.kind is not TokenKind.NAME:
            raise self.error("a DO loop needs a variable")
        self.expect_op("=")
        start = self.expression()
        self.expect_op(",")
        stop = self.expression()
        step = None
        if self.at_op(","):
            self.take()
            step = self.expression()
        self.expect_end()
        return self._head("DO", loop=(variable.text, start, stop, step), end_label=label)

    def _select(self) -> _Head:
        if self.take().is_name("SELECT"):
            self._expect_name("CASE")
        # The manual writes the selector in parentheses, and also bare.
        selector = self.expression()
        self.expect_end()
        return self._head("SELECT", expr=selector)

    def _case(self) -> _Head:
        self.take()
        token = self.peek()
        if token is not None and token.is_name("ELSE", "DEFAULT"):
            self.take()
            self.expect_end()
            return self._head("CASEDEFAULT")
        if self.at_op("(") and self._closing(self.pos) == len(self.tokens) - 1:
            self.take()
            args = self.arguments()
        else:
            # The Mortran form without parentheses: CASE 1, 3:5
            self.tokens = [*self.tokens, Token(TokenKind.OP, ")", len(self.where.text))]
            args = self.arguments()
        self.expect_end()
        ranges = tuple(
            ir.CaseRange(arg.lower, arg.upper)
            if isinstance(arg, ir.Slice)
            else ir.CaseRange(arg, arg)
            for arg in args
        )
        if not ranges:
            raise self.error("CASE without a value")
        return self._head("CASE", ranges=ranges)

    def _call(self) -> _Head:
        self.take()
        name = self.take()
        if name.kind is not TokenKind.NAME:
            raise self.error("CALL needs a subroutine name")
        if self.at_op(":"):
            return self._refused("submodel reference", executable=True)
        args: tuple[ir.Expr, ...] = ()
        if self.at_op("("):
            self.take()
            raw = self.arguments()
            if any(isinstance(arg, ir.Slice) and isinstance(arg.lower, ir.Name) for arg in raw):
                return self._refused("submodel reference", executable=True)  # SUB:ONLY
            if any(isinstance(arg, ir.Slice) for arg in raw):
                raise self.error("a CALL argument cannot be a range")
            args = tuple(arg for arg in raw if not isinstance(arg, ir.Slice))
        self.expect_end()
        stmt = ir.Call(name.text, args, line=self.where.line, label=self.where.label)
        return self._simple(stmt)

    def _goto(self) -> _Head:
        if self.take().is_name("GO"):
            self._expect_name("TO")
        token = self.peek()
        if token is None:
            raise self.error("GOTO needs a label")
        if token.is_op("("):
            return self._refused("computed GOTO", executable=True)
        if token.kind is TokenKind.NAME:
            return self._refused("assigned GOTO", executable=True)
        target = self._label_operand()
        self.expect_end()
        return self._simple(ir.GoTo(target, line=self.where.line, label=self.where.label))

    def _stop(self) -> _Head:
        self.take()
        token = self.peek()
        code = ""
        if token is not None:
            if token.kind not in (TokenKind.INTEGER, TokenKind.STRING):
                raise self.error("STOP takes a number or a character constant")
            code = self.take().text
        self.expect_end()
        return self._simple(ir.Stop(code, line=self.where.line, label=self.where.label))

    def _parameter(self) -> _Head:
        self.take()
        self.expect_op("(")
        items: list[tuple[str, ir.Expr]] = []
        while True:
            name = self.take()
            if name.kind is not TokenKind.NAME:
                raise self.error("PARAMETER needs a name")
            self.expect_op("=")
            items.append((name.text, self.expression()))
            if not self.at_op(","):
                break
            self.take()
        self.expect_op(")")
        self.expect_end()
        stmt = ir.Parameter(tuple(items), line=self.where.line, label=self.where.label)
        return self._simple(stmt)

    def _dimension(self) -> _Head:
        self.take()
        items = self._declarators(None)
        stmt = ir.Declaration(None, items, line=self.where.line, label=self.where.label)
        return self._simple(stmt)

    def _declaration(self) -> _Head:
        word = self.take().text.upper()
        if word == "DOUBLE":
            self._expect_name("PRECISION")
            word = "DOUBLEPRECISION"
        type_name = "DOUBLE PRECISION" if word == "DOUBLEPRECISION" else word
        length: int | None = None
        if self.at_op("*"):
            self.take()
            if type_name == "CHARACTER":
                length = self._char_length()
            else:
                size = self._label_operand()
                sized = _SIZED_TYPES.get((type_name, size))
                if sized is None:
                    return self._refused(f"{type_name}*{size}", executable=False)
                type_name = sized
        elif type_name == "CHARACTER":
            length = 1
        following = self.peek()
        if following is not None and following.is_name("FUNCTION"):
            return self._refused("FUNCTION", executable=False)
        items = self._declarators(type_name)
        stmt = ir.Declaration(
            type_name, items, length, line=self.where.line, label=self.where.label
        )
        return self._simple(stmt)

    def _char_length(self) -> int:
        if self.at_op("("):
            self.take()
            if self.at_op("*"):
                raise OpsUnsupportedError("CHARACTER*(*)", line=self.where.line, source=self.source)
            length = self._label_operand()
            self.expect_op(")")
            return length
        return self._label_operand()

    def _declarators(self, type_name: str | None) -> tuple[ir.Declarator, ...]:
        items: list[ir.Declarator] = []
        while True:
            name = self.take()
            if name.kind is not TokenKind.NAME:
                raise self.error(f"expected a name to declare, found {name.text!r}")
            dims: tuple[ir.Bound, ...] = ()
            if self.at_op("("):
                self.take()
                dims = self._dims()
            length = None
            if self.at_op("*"):
                if type_name != "CHARACTER":
                    raise self.error("only CHARACTER names take a length")
                self.take()
                length = self._char_length()
            items.append(ir.Declarator(name.text, dims, length))
            if self.peek() is None:
                return tuple(items)
            self.expect_op(",")

    def _dims(self) -> tuple[ir.Bound, ...]:
        dims: list[ir.Bound] = []
        while True:
            if self.at_op("*"):
                raise OpsUnsupportedError(
                    "assumed-size array", line=self.where.line, source=self.source
                )
            first = self.expression()
            if self.at_op(":"):
                self.take()
                if self.at_op("*"):
                    raise OpsUnsupportedError(
                        "assumed-size array", line=self.where.line, source=self.source
                    )
                dims.append(ir.Bound(first, self.expression()))
            else:
                dims.append(ir.Bound(None, first))
            if self.at_op(","):
                self.take()
                continue
            self.expect_op(")")
            return tuple(dims)
