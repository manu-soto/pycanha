"""Read an operations block into the statement tree of :mod:`.ir`.

Each logical statement is read on its own into a :class:`_Head`: a simple
statement, or (later) one of the delimiters of a structured statement.

Constructs that are valid but not run by this package -- input, ``COMMON``,
``DATA``, computed ``GOTO``... -- become :class:`~.ir.Refused` statements
named after the construct, reported to the diagnostics given; constructs that
are not valid are syntax errors.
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

__all__ = ["parse_block"]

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
#: Statements read by the next change of this package.
_NOT_READ_YET = frozenset(
    {
        *("IF", "ELSEIF", "ELSE", "END", "ENDIF", "ENDDO", "ENDWHILE", "ENDSELECT"),
        *("DO", "DOWHILE", "WHILE", "UNTIL", "REPEAT", "SELECT", "SELECTCASE", "CASE"),
    }
)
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


def parse_block(
    text: str,
    *,
    name: str = "",
    first_line: int = 1,
    source: str = "",
    diagnostics: DiagnosticCollector | None = None,
) -> ir.Block:
    """Read the text of one operations block.

    ``name`` is the block keyword (``"$VARIABLES1"``), ``first_line`` the
    file line of the text's first line and ``source`` the file, both for
    messages.  Syntax errors raise :class:`~.errors.OpsSyntaxError`.  A
    construct this package does not run is kept as a refused statement and
    reported to ``diagnostics`` as ``OPS_UNSUPPORTED`` (a strict collector
    raises).  A refusal that leaves the block's structure unknown -- a
    refused ``IF ... THEN`` or ``DO`` head -- raises
    :class:`~.errors.OpsUnsupportedError`.
    """
    lines = logical_lines(text, first_line=first_line, source=source)
    block = ir.Block(name, _Nester(lines, source).parse(), source)
    if diagnostics is not None:
        for refused in block.refused():
            message = f"{refused.construct}: {refused.text!r} is not run"
            diagnostics.unsupported("OPS_UNSUPPORTED", message, line=refused.line, source=source)
    return block


@dataclass(frozen=True, slots=True)
class _Head:
    """One logical statement read on its own."""

    kind: str  # "STMT"
    where: LogicalLine
    stmt: ir.Stmt | None = None


class _Nester:
    """Collects the statements of a block."""

    def __init__(self, lines: list[LogicalLine], source: str) -> None:
        self.lines = lines
        self.source = source

    def parse(self) -> tuple[ir.Stmt, ...]:
        out: list[ir.Stmt] = []
        for where in self.lines:
            if where.label is not None and _FORMAT_RE.match(where.text):
                # A FORMAT statement always has a label; its edit descriptors
                # are not tokens of the language.
                out.append(ir.Io("FORMAT", where.text, line=where.line, label=where.label))
                continue
            head = self._read(where)
            if head.stmt is None:  # pragma: no cover - every head is a statement here
                raise OpsSyntaxError(f"cannot place {head.kind}", line=where.line)
            out.append(head.stmt)
        return tuple(out)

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


def _first_word(text: str) -> str:
    match = _WORD_RE.match(text)
    return match.group().upper() if match else ""


def _opens_block(text: str) -> bool:
    """True for a statement that opens or splits a structured statement."""
    word = _first_word(text)
    if word == "IF":
        return text.upper().replace(" ", "").endswith("THEN")
    return word in _OPENERS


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
        if word in _NOT_READ_YET:
            raise OpsUnsupportedError(f"{word} statement", line=self.where.line, source=self.source)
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

    def _simple_word(self, form: type[ir.Continue | ir.Return | ir.Genmor]) -> _Head:
        self.take()
        self.expect_end()
        return self._simple(form(line=self.where.line, label=self.where.label))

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
