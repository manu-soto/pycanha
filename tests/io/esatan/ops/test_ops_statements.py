"""Reading the simple statements of operations blocks."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.ops import OpsSyntaxError, ir, parse_block

from .blocks import parse


def test_assignment_call_goto_and_stop() -> None:
    assign, call, goto, stop = parse(
        "QI12(2) = 1.0", "CALL SOLVIT", "GO TO 20", "STOP 'done'", "20|CONTINUE"
    )[:4]
    assert assign == ir.Assign(
        ir.Apply("QI12", (ir.IntConst(2),)), ir.RealConst("1.0", False), line=1
    )
    assert call == ir.Call("SOLVIT", (), line=2)
    assert goto == ir.GoTo(20, line=3)
    assert stop == ir.Stop("done", line=4)


def test_call_arguments() -> None:
    (call,) = parse("CALL DMPTMD(' ', 'NODES', CURRENT, ' ')")
    assert call == ir.Call(
        "DMPTMD",
        (ir.CharConst(" "), ir.CharConst("NODES"), ir.Name("CURRENT"), ir.CharConst(" ")),
        line=1,
    )


def test_statements_carry_their_labels_and_lines() -> None:
    first, second = parse("30|X = 1", "RETURN")
    assert (first.label, first.line) == (30, 1)
    assert second == ir.Return(line=2)


def test_a_variable_may_be_called_like_a_keyword() -> None:
    (stmt,) = parse("DO = 2")
    assert stmt == ir.Assign(ir.Name("DO"), ir.IntConst(2), line=1)


@pytest.mark.parametrize(
    ("statement", "construct", "executable"),
    [
        ("READ(5, *) X", "READ", True),
        ("WRITE(LINE, '(I3)') K", "WRITE to a unit given by name", True),
        ("COMMON /B/ X", "COMMON", False),
        ("DATA X /1.0/", "DATA", False),
        ("SAVE", "SAVE", False),
        ("GOTO (10, 20), I", "computed GOTO", True),
        ("GOTO NEXT", "assigned GOTO", True),
        ("CALL ENGINE:VARIABLES1", "submodel reference", True),
    ],
)
def test_refused_statements_are_kept_by_name(
    statement: str, construct: str, executable: bool
) -> None:
    (stmt,) = parse(statement)
    assert isinstance(stmt, ir.Refused)
    assert (stmt.construct, stmt.executable) == (construct, executable)


def test_listing_output_is_kept_as_io() -> None:
    stmts = parse(
        "WRITE(6, 100) X",
        "PRINT *, 'Orbit: ', N",
        "OPEN(UNIT=29, FILE='flows.txt')",
        "100|FORMAT(1X, 'X =', F10.3, $)",
    )
    assert [stmt.verb for stmt in stmts if isinstance(stmt, ir.Io)] == [
        "WRITE",
        "PRINT",
        "OPEN",
        "FORMAT",
    ]


def test_the_block_lists_its_refused_statements_and_its_census() -> None:
    block = parse_block("      READ(5, *) A\n      CALL SOLVFM\n      CALL solvfm\n")
    assert [r.construct for r in block.refused()] == ["READ"]
    assert block.census() == {"Refused READ": 1, "Call": 2, "CALL SOLVFM": 2}


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("CALL 12", "subroutine name"),
        ("CALL F(1:2)", "range"),
        ("GOTO", "label"),
        ("STOP X", "STOP takes"),
        ("RETURN 1", "unexpected"),
        ("'X' = 1", "cannot read"),
        ("FROB X", "cannot read"),
    ],
)
def test_statement_errors(statement: str, message: str) -> None:
    with pytest.raises(OpsSyntaxError, match=message):
        parse(statement)
