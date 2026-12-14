"""Reading the structured statements of operations blocks."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.ops import OpsSyntaxError, OpsUnsupportedError, ir, parse_block

from .blocks import parse


def test_block_if_with_else_if_and_else() -> None:
    (stmt,) = parse(
        "IF (A .GT. 1) THEN",
        "X = 1",
        "ELSE IF (A .GT. 0) THEN",
        "ELSEIF (B) THEN",
        "X = 3",
        "ELSE",
        "X = 4",
        "END IF",
    )
    assert isinstance(stmt, ir.IfBlock)
    assert [len(branch.body) for branch in stmt.branches] == [1, 0, 1]
    assert len(stmt.orelse) == 1


def test_logical_if_is_a_one_branch_if() -> None:
    (stmt,) = parse("IF (A) X = 2")
    assert stmt == ir.IfBlock(
        (ir.Branch(ir.Name("A"), (ir.Assign(ir.Name("X"), ir.IntConst(2), line=1),)),),
        line=1,
    )


def test_an_arithmetic_if_is_refused_by_name() -> None:
    (stmt,) = parse("IF (X) 10, 20, 30")
    assert isinstance(stmt, ir.Refused)
    assert stmt.construct == "arithmetic IF"


def test_labelled_and_block_do_loops() -> None:
    labelled, block = parse(
        "DO 10, I = 1, N, 2",
        "X = X + I",
        "10|CONTINUE",
        "DO J = 3, 1, -1",
        "END DO",
    )
    assert isinstance(labelled, ir.DoLoop)
    assert labelled.variable == "I"
    assert labelled.step == ir.IntConst(2)
    assert labelled.body[-1] == ir.Continue(line=3, label=10)
    assert isinstance(block, ir.DoLoop)
    assert block.body == ()


def test_a_labelled_do_may_end_on_its_labelled_end_do() -> None:
    (loop,) = parse("DO 20 I = 1, 2", "X = 1", "20|END DO")
    assert isinstance(loop, ir.DoLoop)
    assert loop.body[-1] == ir.Continue(line=3, label=20)
    with pytest.raises(OpsSyntaxError, match="END DO of the loop"):
        parse("DO 20 I = 1, 2", "END DO")


def test_do_loops_sharing_a_terminal_statement_are_refused() -> None:
    with pytest.raises(OpsUnsupportedError) as caught:
        parse("DO 10 I = 1, 2", "DO 10 J = 1, 2", "10|CONTINUE")
    assert caught.value.construct == "DO loops sharing a terminal statement"


def test_mortran_loops_and_select_case() -> None:
    loop, repeat, select = parse(
        "WHILE (I .LT. 3)",
        "I = I + 1",
        "ENDWHILE",
        "REPEAT",
        "I = I - 1",
        "UNTIL (I .EQ. 0)",
        "SELECT CASE (K)",
        "CASE 1, 3:5",
        "X = 1",
        "CASE (:0)",
        "CASE ELSE",
        "X = 2",
        "END SELECT",
    )
    assert isinstance(loop, ir.While)
    assert isinstance(repeat, ir.Repeat)
    assert repeat.condition == ir.Binary(".EQ.", ir.Name("I"), ir.IntConst(0))
    assert isinstance(select, ir.SelectCase)
    assert select.cases[0].ranges == (
        ir.CaseRange(ir.IntConst(1), ir.IntConst(1)),
        ir.CaseRange(ir.IntConst(3), ir.IntConst(5)),
    )
    assert select.cases[1].ranges == (ir.CaseRange(None, ir.IntConst(0)),)
    assert len(select.default) == 1


def test_a_labelled_end_if_becomes_a_landing_continue() -> None:
    stmts = parse("IF (A) THEN", "GOTO 40", "40|END IF")
    assert stmts[1] == ir.Continue(line=3, label=40)


def test_nested_statements_are_listed_and_counted() -> None:
    block = parse_block(
        "      IF (A) THEN\n        READ(5, *) A\n        CALL SOLVFM\n      END IF\n"
        "      CALL solvfm\n"
    )
    assert [r.construct for r in block.refused()] == ["READ"]
    assert block.census() == {"IfBlock": 1, "Refused READ": 1, "Call": 2, "CALL SOLVFM": 2}


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (("IF (A) THEN", "X = 1"), "END IF"),
        (("ELSE",), "without its opening"),
        (("DO 10 I = 1, 2", "X = 1"), "label 10"),
        (("DO 10 I = 1, 2", "IF (A) THEN", "10|CONTINUE", "END IF"), "nested block"),
        (("REPEAT", "X = 1"), "UNTIL"),
        (("SELECT CASE (K)", "X = 1", "CASE 1", "END SELECT"), "first CASE"),
        (("SELECT CASE (K)", "CASE ELSE", "CASE DEFAULT", "END SELECT"), "second CASE ELSE"),
        (("IF (A) DO I = 1, 2",), "simple executable"),
        (("DO I = 1",), "expected ','"),
    ],
)
def test_structure_errors(lines: tuple[str, ...], message: str) -> None:
    with pytest.raises(OpsSyntaxError, match=message):
        parse(*lines)
