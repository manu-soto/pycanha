"""The tree an operations block is read into.

Frozen dataclasses, one per expression form.  Names are kept as written:
whether ``T12`` is a node temperature, a user constant or a local variable,
and whether ``F(2)`` is an array element or a function, is decided when the
block runs against a model, not here.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "Apply",
    "Binary",
    "CharConst",
    "Expr",
    "IntConst",
    "LogicalConst",
    "Name",
    "RealConst",
    "Slice",
    "Unary",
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
