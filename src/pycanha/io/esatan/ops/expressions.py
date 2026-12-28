"""Expressions of the operations-block language, from tokens to :mod:`.ir`.

Fortran 77 precedence, lowest first: ``.EQV.`` / ``.NEQV.``, ``.OR.``,
``.AND.``, ``.NOT.``, the relational operators (which do not chain), ``//``,
binary ``+`` / ``-`` (a leading sign applies to the first term), ``*`` / ``/``,
and ``**``, which groups from the right.  A sign directly after another
operator (``A * -B``, ``X ** -1``) is read as gfortran reads it, applying to
the operand that follows, because ESATAN compiles the blocks with gfortran.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import ir
from .errors import OpsSyntaxError, OpsUnsupportedError
from .lexer import Token, TokenKind

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["ExpressionParser", "parse_expression"]

_RELATIONAL = frozenset({".EQ.", ".NE.", ".LT.", ".LE.", ".GT.", ".GE."})


def parse_expression(tokens: Sequence[Token], *, line: int = 0, source: str = "") -> ir.Expr:
    """The expression made of all of ``tokens``."""
    parser = ExpressionParser(tokens, line=line, source=source)
    expr = parser.expression()
    parser.expect_end()
    return expr


# The node entities a node of a submodel can be named with (T:panel:3), and the
# conductors whose nodes can be (GL(panel:1, 5)), as pycanha-core writes them.
_SUBMODEL_ENTITIES = frozenset(
    {"T", "C", "QA", "QE", "QI", "QS", "QR", "A", "ALP", "EPS", "FX", "FY", "FZ", "L"}
    | {"QAI", "QEI", "QSI"}
)
_SUBMODEL_CONDUCTORS = frozenset({"GL", "GR", "GF", "GV", "GP", "M"})


def _submodel_node(arg: ir.Expr | ir.Slice) -> ir.Expr | ir.Slice:
    """``panel:1`` among a conductor's nodes (parsed as a range) as the text ``"panel:1"``."""
    if (
        isinstance(arg, ir.Slice)
        and isinstance(arg.lower, ir.Name)
        and isinstance(arg.upper, ir.IntConst)
    ):
        return ir.CharConst(f"{arg.lower.name}:{arg.upper.value}")
    return arg


def _literal(token: Token) -> ir.Expr | None:
    """The constant a token stands for, or ``None`` if it is not a literal."""
    kind = token.kind
    if kind is TokenKind.INTEGER:
        return ir.IntConst(int(token.text))
    if kind in (TokenKind.REAL, TokenKind.DOUBLE):
        return ir.RealConst(token.text, double=kind is TokenKind.DOUBLE)
    if kind is TokenKind.STRING:
        return ir.CharConst(token.text)
    if kind is TokenKind.LOGICAL:
        return ir.LogicalConst(token.text == ".TRUE.")
    return None


class ExpressionParser:
    """Recursive descent over the tokens of one statement."""

    def __init__(self, tokens: Sequence[Token], *, line: int = 0, source: str = "") -> None:
        self.tokens = tokens
        self.pos = 0
        self.line = line
        self.source = source
        # Depth of argument lists: ``name:n`` there is a range, or a node of a submodel.
        self._argument_depth = 0

    # -- token access ------------------------------------------------------

    def peek(self, ahead: int = 0) -> Token | None:
        """The token ``ahead`` places on, or ``None`` past the end."""
        i = self.pos + ahead
        return self.tokens[i] if i < len(self.tokens) else None

    def at_op(self, *ops: str) -> bool:
        """True when the next token is one of the operators ``ops``."""
        token = self.peek()
        return token is not None and token.is_op(*ops)

    def take(self) -> Token:
        """Consume and return the next token."""
        token = self.peek()
        if token is None:
            raise self.error("the statement ends too early")
        self.pos += 1
        return token

    def expect_op(self, op: str) -> None:
        """Consume the operator ``op`` or fail."""
        token = self.peek()
        if token is None or not token.is_op(op):
            found = "the end" if token is None else repr(token.text)
            raise self.error(f"expected {op!r}, found {found}")
        self.pos += 1

    def expect_end(self) -> None:
        """Fail unless every token was consumed."""
        token = self.peek()
        if token is not None:
            raise self.error(f"unexpected {token.text!r}")

    def error(self, message: str) -> OpsSyntaxError:
        """A syntax error at this statement."""
        return OpsSyntaxError(message, line=self.line, source=self.source)

    # -- grammar -----------------------------------------------------------

    def expression(self) -> ir.Expr:
        """A full expression (the lowest-precedence level)."""
        left = self._disjunction()
        while self.at_op(".EQV.", ".NEQV."):
            op = self.take().text
            left = ir.Binary(op, left, self._disjunction())
        return left

    def _disjunction(self) -> ir.Expr:
        left = self._conjunction()
        while self.at_op(".OR."):
            self.take()
            left = ir.Binary(".OR.", left, self._conjunction())
        return left

    def _conjunction(self) -> ir.Expr:
        left = self._negation()
        while self.at_op(".AND."):
            self.take()
            left = ir.Binary(".AND.", left, self._negation())
        return left

    def _negation(self) -> ir.Expr:
        if self.at_op(".NOT."):
            self.take()
            return ir.Unary(".NOT.", self._negation())
        return self._relation()

    def _relation(self) -> ir.Expr:
        left = self._concatenation()
        if self.at_op(*_RELATIONAL):
            op = self.take().text
            left = ir.Binary(op, left, self._concatenation())
            if self.at_op(*_RELATIONAL):
                raise self.error("relational operators do not chain; use .AND.")
        return left

    def _concatenation(self) -> ir.Expr:
        left = self._sum()
        while self.at_op("//"):
            self.take()
            left = ir.Binary("//", left, self._sum())
        return left

    def _sum(self) -> ir.Expr:
        if self.at_op("+", "-"):
            op = self.take().text
            left: ir.Expr = ir.Unary(op, self._product())
        else:
            left = self._product()
        while self.at_op("+", "-"):
            op = self.take().text
            left = ir.Binary(op, left, self._product())
        return left

    def _product(self) -> ir.Expr:
        left = self._signed_power()
        while self.at_op("*", "/"):
            op = self.take().text
            left = ir.Binary(op, left, self._signed_power())
        return left

    def _signed_power(self) -> ir.Expr:
        # Only reached at the start of a factor: a sign here follows another
        # operator, the gfortran extension.
        if self.at_op("+", "-"):
            op = self.take().text
            return ir.Unary(op, self._signed_power())
        return self._power()

    def _power(self) -> ir.Expr:
        base = self._primary()
        if self.at_op("**"):
            self.take()
            return ir.Binary("**", base, self._signed_power())
        return base

    def _primary(self) -> ir.Expr:
        token = self.take()
        literal = _literal(token)
        if literal is not None:
            return literal
        if token.kind is TokenKind.NAME:
            return self._named(token)
        if token.is_op("("):
            inner = self.expression()
            if self.at_op(","):
                raise OpsUnsupportedError("COMPLEX", line=self.line, source=self.source)
            self.expect_op(")")
            return inner
        raise self.error(f"unexpected {token.text!r}")

    def _named(self, token: Token) -> ir.Expr:
        if self.at_op(":"):
            if self._argument_depth and token.text.upper() not in _SUBMODEL_ENTITIES:
                # A(I:J), or GL(panel:1, 5): the argument becomes a range.
                return ir.Name(token.text)
            return self._submodel_entity(token)
        if not self.at_op("("):
            return ir.Name(token.text)
        self.take()
        args = self.arguments()
        if self.at_op("("):
            raise OpsUnsupportedError(
                "substring of an array element", line=self.line, source=self.source
            )
        if token.text.upper() in _SUBMODEL_CONDUCTORS:
            # GL(panel:1, 5): a node of a submodel goes to the model view as its text.
            args = tuple(_submodel_node(arg) for arg in args)
        return ir.Apply(token.text, args)

    def _submodel_entity(self, token: Token) -> ir.Expr:
        """``T:panel:3``: an entity of node 3 of submodel ``panel``, as pycanha-core writes it."""
        if token.text.upper() not in _SUBMODEL_ENTITIES:
            raise OpsUnsupportedError(
                "submodel reference",
                f"{token.text}:... names something of a submodel other than a node entity",
                line=self.line,
                source=self.source,
            )
        self.expect_op(":")
        submodel = self.take()
        if submodel.kind is not TokenKind.NAME:
            raise self.error(f"{token.text}: needs a submodel name")
        self.expect_op(":")
        number = _literal(self.take())
        if not isinstance(number, ir.IntConst):
            raise self.error(f"{token.text}:{submodel.text}: needs a node number")
        if self.at_op("("):
            raise OpsUnsupportedError(
                "node offset in a submodel",
                f"{token.text}{number.value}(...) counts the nodes of submodel {submodel.text}",
                line=self.line,
                source=self.source,
            )
        return ir.Name(f"{token.text.upper()}:{submodel.text}:{number.value}")

    def arguments(self) -> tuple[ir.Expr | ir.Slice, ...]:
        """The arguments after an opening parenthesis, through the closing one."""
        args: list[ir.Expr | ir.Slice] = []
        if self.at_op(")"):
            self.take()
            return ()
        self._argument_depth += 1
        try:
            while True:
                args.append(self._argument())
                if self.at_op(","):
                    self.take()
                    continue
                self.expect_op(")")
                return tuple(args)
        finally:
            self._argument_depth -= 1

    def _argument(self) -> ir.Expr | ir.Slice:
        lower = None if self.at_op(":") else self.expression()
        if lower is not None and not self.at_op(":"):
            return lower
        self.expect_op(":")
        upper = None if self.at_op(",", ")") else self.expression()
        return ir.Slice(lower, upper)
