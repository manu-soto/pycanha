"""Reading the declarations of operations blocks."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.ops import OpsSyntaxError, ir

from .blocks import parse


def test_type_statements() -> None:
    integers, doubles, chars, sized = parse(
        "INTEGER I, NV(3)",
        "DOUBLE PRECISION X(0:4, 2)",
        "CHARACTER*8 MODE, NOTE*20",
        "REAL*8 Y",
    )
    assert integers == ir.Declaration(
        "INTEGER",
        (ir.Declarator("I"), ir.Declarator("NV", (ir.Bound(None, ir.IntConst(3)),))),
        line=1,
    )
    assert isinstance(doubles, ir.Declaration)
    assert doubles.type == "DOUBLE PRECISION"
    assert doubles.items[0].dims == (
        ir.Bound(ir.IntConst(0), ir.IntConst(4)),
        ir.Bound(None, ir.IntConst(2)),
    )
    assert chars == ir.Declaration(
        "CHARACTER",
        (ir.Declarator("MODE"), ir.Declarator("NOTE", length=20)),
        8,
        line=3,
    )
    assert isinstance(sized, ir.Declaration)
    assert sized.type == "DOUBLE PRECISION"


def test_character_lengths() -> None:
    stmts = parse("CHARACTER S", "CHARACTER*(12) T", "CHARACTER * 4 U")
    declarations = [stmt for stmt in stmts if isinstance(stmt, ir.Declaration)]
    assert [(d.length, d.items[0].name) for d in declarations] == [(1, "S"), (12, "T"), (4, "U")]


def test_parameter_and_dimension() -> None:
    param, dim = parse("PARAMETER (N = 3, H = 0.5D0)", "DIMENSION V(N)")
    assert param == ir.Parameter(
        (("N", ir.IntConst(3)), ("H", ir.RealConst("0.5D0", True))), line=1
    )
    assert dim == ir.Declaration(
        None, (ir.Declarator("V", (ir.Bound(None, ir.Name("N")),)),), line=2
    )


@pytest.mark.parametrize(
    ("statement", "construct"),
    [("INTEGER*2 K", "INTEGER*2"), ("REAL FUNCTION F(X)", "FUNCTION")],
)
def test_refused_declarations_are_kept_by_name(statement: str, construct: str) -> None:
    (stmt,) = parse(statement)
    assert isinstance(stmt, ir.Refused)
    assert (stmt.construct, stmt.executable) == (construct, False)


@pytest.mark.parametrize(
    ("statement", "construct"),
    [
        ("CHARACTER*(*) S", "CHARACTER*(*)"),
        ("DOUBLE PRECISION V(*)", "assumed-size array"),
        ("DOUBLE PRECISION V(0:*)", "assumed-size array"),
    ],
)
def test_forms_for_dummy_arguments_are_refused(statement: str, construct: str) -> None:
    # A specification the block cannot do without: kept as refused, not run.
    (stmt,) = parse(statement)
    assert isinstance(stmt, ir.Refused)
    assert (stmt.construct, stmt.executable) == (construct, False)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("INTEGER N*4", "only CHARACTER"),
        ("INTEGER 3", "name to declare"),
        ("DOUBLE X", "PRECISION"),
        ("PARAMETER (3 = 1)", "needs a name"),
        ("INTEGER A B", "expected ','"),
    ],
)
def test_declaration_errors(statement: str, message: str) -> None:
    with pytest.raises(OpsSyntaxError, match=message):
        parse(statement)
