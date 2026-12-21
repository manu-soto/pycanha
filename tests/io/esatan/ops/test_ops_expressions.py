"""Expressions of the operations-block language."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.ops import (
    OpsSyntaxError,
    OpsUnsupportedError,
    ir,
    parse_expression,
    tokenize,
)


def _expr(text: str) -> ir.Expr:
    return parse_expression(tokenize(text))


def test_literals_keep_their_fortran_kind() -> None:
    assert _expr("3") == ir.IntConst(3)
    assert _expr("2.5") == ir.RealConst("2.5", double=False)
    assert _expr("2.5D0") == ir.RealConst("2.5D0", double=True)
    assert _expr("'Hot'") == ir.CharConst("Hot")
    assert _expr(".false.") == ir.LogicalConst(value=False)


def test_arithmetic_precedence() -> None:
    a, b, c = ir.Name("A"), ir.Name("B"), ir.Name("C")
    assert _expr("A + B * C") == ir.Binary("+", a, ir.Binary("*", b, c))
    assert _expr("A - B - C") == ir.Binary("-", ir.Binary("-", a, b), c)
    assert _expr("(A - B) * C") == ir.Binary("*", ir.Binary("-", a, b), c)
    # ** groups from the right; a leading sign applies to the power.
    assert _expr("A ** B ** C") == ir.Binary("**", a, ir.Binary("**", b, c))
    assert _expr("-A ** 2") == ir.Unary("-", ir.Binary("**", a, ir.IntConst(2)))


def test_a_sign_after_an_operator_takes_the_next_operand() -> None:
    a, b = ir.Name("A"), ir.Name("B")
    assert _expr("A * -B") == ir.Binary("*", a, ir.Unary("-", b))
    assert _expr("A ** -1.0") == ir.Binary("**", a, ir.Unary("-", ir.RealConst("1.0", False)))


def test_logical_and_relational_precedence() -> None:
    expr = _expr(".NOT. A .LT. 1 .AND. B .OR. C")
    assert expr == ir.Binary(
        ".OR.",
        ir.Binary(
            ".AND.",
            ir.Unary(".NOT.", ir.Binary(".LT.", ir.Name("A"), ir.IntConst(1))),
            ir.Name("B"),
        ),
        ir.Name("C"),
    )
    assert _expr("S // 'X' .EQ. 'AX'") == ir.Binary(
        ".EQ.", ir.Binary("//", ir.Name("S"), ir.CharConst("X")), ir.CharConst("AX")
    )


def test_references_and_substrings() -> None:
    assert _expr("GL(1, 2)") == ir.Apply("GL", (ir.IntConst(1), ir.IntConst(2)))
    assert _expr("T10(I)") == ir.Apply("T10", (ir.Name("I"),))
    assert _expr("MODE(:2)") == ir.Apply("MODE", (ir.Slice(None, ir.IntConst(2)),))
    assert _expr("MODE(3:)") == ir.Apply("MODE", (ir.Slice(ir.IntConst(3), None),))
    assert _expr("F()") == ir.Apply("F", ())
    assert _expr("MODE(I:J)") == ir.Apply("MODE", (ir.Slice(ir.Name("I"), ir.Name("J")),))


def test_nodes_of_submodels() -> None:
    assert _expr("GL(panel:1, box:2)") == ir.Apply(
        "GL", (ir.CharConst("panel:1"), ir.CharConst("box:2"))
    )
    assert _expr("GR(3, panel:1)") == ir.Apply("GR", (ir.IntConst(3), ir.CharConst("panel:1")))
    assert _expr("T:panel:3") == ir.Name("T:panel:3")
    assert _expr("MAX(QI:box:1, 2.0)") == ir.Apply(
        "MAX", (ir.Name("QI:box:1"), ir.RealConst("2.0", double=False))
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("A .LT. B .LT. C", "chain"),
        ("(1", "expected"),
        ("1 +", "too early"),
        ("1 2", "unexpected"),
    ],
)
def test_syntax_errors(text: str, message: str) -> None:
    with pytest.raises(OpsSyntaxError, match=message):
        _expr(text)


@pytest.mark.parametrize(
    ("text", "construct"),
    [
        ("PANEL:QP", "submodel reference"),
        ("(1.0, 2.0)", "COMPLEX"),
        ("NAMES(2)(1:3)", "substring of an array element"),
    ],
)
def test_refused_forms(text: str, construct: str) -> None:
    with pytest.raises(OpsUnsupportedError) as caught:
        _expr(text)
    assert caught.value.construct == construct
