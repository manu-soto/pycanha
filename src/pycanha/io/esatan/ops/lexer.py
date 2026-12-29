"""Tokens of one operations-block statement.

The statement text comes from :func:`~.source.logical_lines`.  Blanks separate
tokens and are otherwise ignored outside strings; keywords are ordinary names
(the parser tells them apart by position, as Fortran has no reserved words).

Numbers keep the Fortran 77 distinction the type rules depend on: an integer
(``5``), a REAL literal (``5.0``, ``.5``, ``5E0``) and a DOUBLE PRECISION
literal (``5D0``).  ``1.EQ.2`` is the integer ``1`` followed by ``.EQ.``.  The
relational spellings ``==``, ``/=``, ``<``, ``<=``, ``>``, ``>=`` become their
dotted forms, so the parser sees one spelling of each operator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from .errors import OpsSyntaxError, OpsUnsupportedError

__all__ = ["Token", "TokenKind", "tokenize"]


class TokenKind(Enum):
    """What a token is."""

    INTEGER = "integer"
    REAL = "real"
    DOUBLE = "double"
    STRING = "string"
    LOGICAL = "logical"
    NAME = "name"
    OP = "op"


@dataclass(frozen=True, slots=True)
class Token:
    """One token: its kind, its text and where it starts in the statement.

    ``text`` is the operator in its dotted upper-case form for ``OP``, the
    unquoted value for ``STRING``, ``.TRUE.`` / ``.FALSE.`` for ``LOGICAL``
    and the source spelling otherwise (names keep their case; whether case
    matters is decided where the name is looked up).
    """

    kind: TokenKind
    text: str
    column: int

    def is_op(self, *ops: str) -> bool:
        """True when this token is one of the operators ``ops``."""
        return self.kind is TokenKind.OP and self.text in ops

    def is_name(self, *names: str) -> bool:
        """True when this token is a name equal, ignoring case, to one of ``names``."""
        return self.kind is TokenKind.NAME and self.text.upper() in names


#: Operators written between dots.
DOT_OPERATORS = frozenset(
    {".EQ.", ".NE.", ".LT.", ".LE.", ".GT.", ".GE.", ".AND.", ".OR.", ".NOT.", ".EQV.", ".NEQV."}
)
_LOGICAL_CONSTANTS = frozenset({".TRUE.", ".FALSE."})
_SYMBOL_ALIASES = {"==": ".EQ.", "/=": ".NE.", "<": ".LT.", "<=": ".LE.", ">": ".GT.", ">=": ".GE."}
_TWO_CHAR = frozenset({"**", "//", "==", "/=", "<=", ">="})
_ONE_CHAR = frozenset("+-*/(),:=<>")

_DIGITS = frozenset("0123456789")
_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_DOT_WORD_RE = re.compile(r"\.([A-Za-z]+)\.")
_NUMBER_RE = re.compile(r"([0-9]+\.?[0-9]*|\.[0-9]+)([EeDd][+-]?[0-9]+)?")
_SPLIT_RE = re.compile(
    r"([0-9]+(?: +[0-9]+)* *\.(?: *[0-9]+)*|\.(?: *[0-9]+)+)( *[EeDd] *[+-]? *[0-9]+)?"
)
_DIGITS_RE = re.compile(r"[0-9]+")


def tokenize(text: str, *, line: int = 0, source: str = "") -> list[Token]:
    """The tokens of one statement."""
    tokens: list[Token] = []
    i = 0
    end = len(text)
    while i < end:
        char = text[i]
        if char == " ":
            i += 1
        elif char in "'\"":
            i = _string(text, i, tokens, line, source)
        elif char in _DIGITS or (char == "." and i + 1 < end and text[i + 1] in _DIGITS):
            i = _number(text, i, tokens)
        elif char.isascii() and char.isalpha():
            name = _NAME_RE.match(text, i)
            if name is None:  # pragma: no cover - an ASCII letter always starts a name
                raise OpsSyntaxError(f"cannot read a name in {text!r}", line=line, source=source)
            tokens.append(Token(TokenKind.NAME, name.group(), i))
            i = name.end()
        elif char == ".":
            i = _dot_word(text, i, tokens, line, source)
        elif text[i : i + 2] in _TWO_CHAR:
            op = text[i : i + 2]
            tokens.append(Token(TokenKind.OP, _SYMBOL_ALIASES.get(op, op), i))
            i += 2
        elif char in _ONE_CHAR:
            tokens.append(Token(TokenKind.OP, _SYMBOL_ALIASES.get(char, char), i))
            i += 1
        elif char in ";&":
            raise OpsUnsupportedError(
                f"{char!r} in a statement",
                f"{char!r} is not a statement separator or a continuation mark in operations "
                "blocks (continuation lines are marked in column 6)",
                line=line,
                source=source,
            )
        else:
            msg = f"unexpected character {char!r} in {text!r}"
            raise OpsSyntaxError(msg, line=line, source=source)
    return tokens


def _string(text: str, i: int, tokens: list[Token], line: int, source: str) -> int:
    quote = text[i]
    j = i + 1
    chars: list[str] = []
    while True:
        k = text.find(quote, j)
        if k == -1:
            msg = f"unterminated character string in {text!r}"
            raise OpsSyntaxError(msg, line=line, source=source)
        chars.append(text[j:k])
        if text[k + 1 : k + 2] == quote:
            chars.append(quote)
            j = k + 2
            continue
        tokens.append(Token(TokenKind.STRING, "".join(chars), i))
        return k + 1


def _number(text: str, i: int, tokens: list[Token]) -> int:
    # An integer directly followed by a dotted operator (``1.EQ.2``) ends
    # before the dot.
    digits = _DIGITS_RE.match(text, i)
    if digits is not None:
        after = len(text) - len(text[digits.end() :].lstrip(" "))
        word = _DOT_WORD_RE.match(text, after)
        if word is not None and f".{word.group(1).upper()}." in DOT_OPERATORS | _LOGICAL_CONSTANTS:
            tokens.append(Token(TokenKind.INTEGER, digits.group(), i))
            return digits.end()
    # Fortran's blanks count for nothing, those inside a number neither.
    match = _SPLIT_RE.match(text, i) or _NUMBER_RE.match(text, i)
    if match is None:  # pragma: no cover - a digit or ".digit" always starts a number
        raise OpsSyntaxError(f"cannot read a number in {text!r}")
    mantissa, exponent = match.group(1), (match.group(2) or "").strip()
    if exponent and exponent[0] in "Dd":
        kind = TokenKind.DOUBLE
    elif exponent or "." in mantissa:
        kind = TokenKind.REAL
    else:
        kind = TokenKind.INTEGER
    tokens.append(Token(kind, match.group().replace(" ", ""), i))
    return match.end()


def _dot_word(text: str, i: int, tokens: list[Token], line: int, source: str) -> int:
    match = _DOT_WORD_RE.match(text, i)
    word = f".{match.group(1).upper()}." if match is not None else "."
    if match is None or word not in DOT_OPERATORS | _LOGICAL_CONSTANTS:
        msg = f"unknown operator {word!r} in {text!r}"
        raise OpsSyntaxError(msg, line=line, source=source)
    kind = TokenKind.LOGICAL if word in _LOGICAL_CONSTANTS else TokenKind.OP
    tokens.append(Token(kind, word, i))
    return match.end()
