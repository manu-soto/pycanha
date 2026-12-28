"""The statement tree an operations block is read into.

Frozen dataclasses, one per expression form and per statement form.  Names are
kept as written: whether ``T12`` is a node temperature, a user constant or a
local variable, and whether ``F(2)`` is an array element or a function, is
decided when the block runs against a model, not here.

Every statement carries the file ``line`` it starts on and its Fortran
``label``; both are keyword-only so the forms keep natural positional fields.
A construct the parser recognises but this package does not run is kept as a
:class:`Refused` statement, so one read can report every such construct of a
block; running the block raises when it reaches one.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "Apply",
    "Assign",
    "Binary",
    "Block",
    "Bound",
    "Branch",
    "Call",
    "Case",
    "CaseRange",
    "CharConst",
    "Continue",
    "Declaration",
    "Declarator",
    "DoLoop",
    "DoWhile",
    "Expr",
    "Genmor",
    "GoTo",
    "IfBlock",
    "IntConst",
    "Io",
    "LogicalConst",
    "Name",
    "Parameter",
    "RealConst",
    "Refused",
    "Repeat",
    "Return",
    "SelectCase",
    "Slice",
    "Stmt",
    "Stop",
    "Unary",
    "While",
]

# -- expressions ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IntConst:
    """An INTEGER literal."""

    value: int


@dataclass(frozen=True, slots=True)
class RealConst:
    """A REAL literal (``double`` false) or a DOUBLE PRECISION one (``D`` exponent).

    ``text`` is kept because a REAL literal is rounded to single precision
    from its decimal text, not from the double nearest to it.
    """

    text: str
    double: bool


@dataclass(frozen=True, slots=True)
class LogicalConst:
    """``.TRUE.`` or ``.FALSE.``."""

    value: bool


@dataclass(frozen=True, slots=True)
class CharConst:
    """A character literal, without its quotes."""

    value: str


@dataclass(frozen=True, slots=True)
class Name:
    """A bare name: a variable, an entity (``T12``), a constant or a whole array."""

    name: str


@dataclass(frozen=True, slots=True)
class Slice:
    """``lower:upper`` inside parentheses -- a substring range or a case range."""

    lower: Expr | None
    upper: Expr | None


@dataclass(frozen=True, slots=True)
class Apply:
    """``name(args)``: array element, function reference, substring or entity.

    ``GL(1, 2)`` and ``T10(5)`` are both an :class:`Apply`.
    """

    name: str
    args: tuple[Expr | Slice, ...]


@dataclass(frozen=True, slots=True)
class Unary:
    """``-x``, ``+x`` or ``.NOT. x``."""

    op: str
    operand: Expr


@dataclass(frozen=True, slots=True)
class Binary:
    """An arithmetic, character, relational or logical operation (dotted spelling)."""

    op: str
    left: Expr
    right: Expr


Expr = IntConst | RealConst | LogicalConst | CharConst | Name | Apply | Unary | Binary

# -- statements ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Stmt:
    line: int = field(default=0, kw_only=True)
    label: int | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class Assign(_Stmt):
    """``target = value``; the target is a :class:`Name` or an :class:`Apply`."""

    target: Name | Apply
    value: Expr


@dataclass(frozen=True, slots=True)
class Call(_Stmt):
    """``CALL name(args)``."""

    name: str
    args: tuple[Expr, ...] = ()


@dataclass(frozen=True, slots=True)
class Branch:
    """One ``IF`` / ``ELSE IF`` condition and the statements it guards."""

    condition: Expr
    body: tuple[Stmt, ...]


@dataclass(frozen=True, slots=True)
class IfBlock(_Stmt):
    """A block IF, or a logical IF (one branch holding one statement)."""

    branches: tuple[Branch, ...]
    orelse: tuple[Stmt, ...] = ()


@dataclass(frozen=True, slots=True)
class DoLoop(_Stmt):
    """``DO [label] var = start, stop [, step]``."""

    variable: str
    start: Expr
    stop: Expr
    step: Expr | None
    body: tuple[Stmt, ...]


@dataclass(frozen=True, slots=True)
class DoWhile(_Stmt):
    """``DO WHILE (condition)`` ... ``END DO``."""

    condition: Expr
    body: tuple[Stmt, ...]


@dataclass(frozen=True, slots=True)
class While(_Stmt):
    """Mortran ``WHILE (condition)`` ... ``ENDWHILE``: tested before each pass."""

    condition: Expr
    body: tuple[Stmt, ...]


@dataclass(frozen=True, slots=True)
class Repeat(_Stmt):
    """Mortran ``REPEAT`` ... ``UNTIL (condition)``: tested after each pass."""

    body: tuple[Stmt, ...]
    condition: Expr


@dataclass(frozen=True, slots=True)
class CaseRange:
    """A case value (``upper`` is ``lower``) or a range ``lower:upper``, ends optional."""

    lower: Expr | None
    upper: Expr | None


@dataclass(frozen=True, slots=True)
class Case:
    """One ``CASE`` and its statements."""

    ranges: tuple[CaseRange, ...]
    body: tuple[Stmt, ...]


@dataclass(frozen=True, slots=True)
class SelectCase(_Stmt):
    """Mortran ``SELECT CASE (selector)``; the first matching case runs."""

    selector: Expr
    cases: tuple[Case, ...]
    default: tuple[Stmt, ...] = ()


@dataclass(frozen=True, slots=True)
class GoTo(_Stmt):
    """``GOTO label``."""

    target: int


@dataclass(frozen=True, slots=True)
class Continue(_Stmt):
    """``CONTINUE``; also stands for a labelled ``END IF`` / ``END DO``."""


@dataclass(frozen=True, slots=True)
class Return(_Stmt):
    """``RETURN``: leave the block."""


@dataclass(frozen=True, slots=True)
class Stop(_Stmt):
    """``STOP [code]``: end the run."""

    code: str = ""


@dataclass(frozen=True, slots=True)
class Bound:
    """One dimension of a declared array, ``lower:upper`` (lower 1 when omitted)."""

    lower: Expr | None
    upper: Expr


@dataclass(frozen=True, slots=True)
class Declarator:
    """One declared name: its dimensions and, for CHARACTER, its own length."""

    name: str
    dims: tuple[Bound, ...] = ()
    length: int | None = None


@dataclass(frozen=True, slots=True)
class Declaration(_Stmt):
    """A type statement or ``DIMENSION`` (``type`` ``None``: the implicit type).

    ``type`` is ``INTEGER``, ``REAL``, ``DOUBLE PRECISION``, ``LOGICAL`` or
    ``CHARACTER``; ``length`` is the CHARACTER length of the statement.
    """

    type: str | None
    items: tuple[Declarator, ...]
    length: int | None = None


@dataclass(frozen=True, slots=True)
class Parameter(_Stmt):
    """``PARAMETER (name = value, ...)``."""

    items: tuple[tuple[str, Expr], ...]


@dataclass(frozen=True, slots=True)
class Genmor(_Stmt):
    """``GENMOR``: where ESATAN runs the code it generates from the data blocks."""


@dataclass(frozen=True, slots=True)
class Io(_Stmt):
    """A listing-output statement: ``PRINT``, ``WRITE`` to a numbered unit,
    ``FORMAT``, ``OPEN``, ``CLOSE``.

    They produce reports, not model values; ``verb`` names the statement.
    Input, and output to an internal file, are :class:`Refused` instead.
    """

    verb: str
    text: str


@dataclass(frozen=True, slots=True)
class Refused(_Stmt):
    """A construct recognised but not run; ``construct`` names it.

    ``executable`` is false for a specification (``COMMON``, ``DATA``...),
    which changes the meaning of the whole block, so the block cannot run at
    all; an executable one only fails if it is reached.
    """

    construct: str
    text: str
    executable: bool = True


Stmt = (
    Assign
    | Call
    | IfBlock
    | DoLoop
    | DoWhile
    | While
    | Repeat
    | SelectCase
    | GoTo
    | Continue
    | Return
    | Stop
    | Declaration
    | Parameter
    | Genmor
    | Io
    | Refused
)


@dataclass(frozen=True, slots=True)
class Block:
    """One operations block: its keyword, its statements and where it came from.

    ``submodel`` is the concatenated name of the submodel that holds it
    (``"MID:LEAF"``), empty for the main model.
    """

    name: str
    body: tuple[Stmt, ...]
    source: str = ""
    submodel: str = ""

    def statements(self) -> Iterator[Stmt]:
        """Every statement, nested ones included, in source order."""
        yield from walk(self.body)

    def refused(self) -> list[Refused]:
        """Every :class:`Refused` statement, nested ones included, in order."""
        return [stmt for stmt in self.statements() if isinstance(stmt, Refused)]

    def census(self) -> Counter[str]:
        """How many statements of each form the block holds.

        Keys are the statement class names, ``"Refused <construct>"`` for a
        refused construct and ``"CALL <name>"`` for each called routine, so a
        caller can sum what a set of models needs.
        """
        counts: Counter[str] = Counter()
        for stmt in self.statements():
            if isinstance(stmt, Refused):
                counts[f"Refused {stmt.construct}"] += 1
            else:
                counts[type(stmt).__name__] += 1
            if isinstance(stmt, Call):
                counts[f"CALL {stmt.name.upper()}"] += 1
        return counts


def walk(body: tuple[Stmt, ...]) -> Iterator[Stmt]:
    """Every statement of ``body``, nested ones included, in source order."""
    for stmt in body:
        yield stmt
        for inner in _bodies(stmt):
            yield from walk(inner)


def _bodies(stmt: Stmt) -> list[tuple[Stmt, ...]]:
    if isinstance(stmt, IfBlock):
        return [branch.body for branch in stmt.branches] + [stmt.orelse]
    if isinstance(stmt, DoLoop | DoWhile | While | Repeat):
        return [stmt.body]
    if isinstance(stmt, SelectCase):
        return [case.body for case in stmt.cases] + [stmt.default]
    return []
