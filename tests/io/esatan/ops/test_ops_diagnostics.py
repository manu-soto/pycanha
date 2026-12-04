"""Refusals reported through the diagnostics collector, and strict mode."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import Interpreter, OpsUnsupportedError, ir, parse_block

from .blocks import Constants, fixed_form, parse


def _lenient(model: Constants, *lines: str) -> DiagnosticCollector:
    diagnostics = DiagnosticCollector()
    Interpreter(model, diagnostics=diagnostics).run(parse_block(fixed_form(*lines)))
    return diagnostics


def test_a_refused_statement_is_reported_once_and_skipped() -> None:
    m = Constants(X=0.0, Y=0.0)
    block = parse_block(fixed_form("READ(5, *) X", "Y = 2"))
    diagnostics = DiagnosticCollector()
    interpreter = Interpreter(m, diagnostics=diagnostics)
    interpreter.run(block)
    interpreter.run(block)
    assert m["Y"] == 2.0
    (refusal,) = diagnostics.items
    assert (refusal.code, refusal.line) == ("OPS_UNSUPPORTED", 1)
    assert "READ" in refusal.message


def test_a_refused_specification_skips_the_block() -> None:
    m = Constants(X=0.0)
    diagnostics = _lenient(m, "COMMON /B/ Z", "X = 3")
    assert m["X"] == 0.0
    assert diagnostics.codes() == {"OPS_UNSUPPORTED"}


def test_a_strict_collector_raises_when_run() -> None:
    with pytest.raises(OpsUnsupportedError):
        Interpreter(Constants(), diagnostics=DiagnosticCollector(strict=True)).run(
            parse_block(fixed_form("READ(5, *) X"))
        )


@pytest.mark.parametrize(
    ("statement", "code"),
    [
        ("CALL SOLVIT", "OPS_UNSUPPORTED_ROUTINE"),
        ("X = GETT(3)", "OPS_UNSUPPORTED_ROUTINE"),
        ("X = LEN_TRIM('A ')", "OPS_UNSUPPORTED_INTRINSIC"),
    ],
)
def test_known_names_not_implemented_are_refused_by_name(statement: str, code: str) -> None:
    diagnostics = _lenient(Constants(X=0.0), statement)
    assert diagnostics.codes() == {code}


def test_parse_reports_refused_statements() -> None:
    diagnostics = DiagnosticCollector()
    text = "      X = T:PANEL:10\n  Y = 1\n      Z = 1; W = 2\n"
    block = parse_block(text, diagnostics=diagnostics)
    assert [r.construct for r in block.refused()] == [
        "submodel reference",
        "statement before column 7",
        "';' in a statement",
    ]
    assert [d.line for d in diagnostics.items] == [1, 2, 3]


def test_a_strict_collector_raises_at_parse() -> None:
    with pytest.raises(EsatanParseError):
        parse_block(fixed_form("READ(5, *) X"), diagnostics=DiagnosticCollector(strict=True))


def test_a_refused_block_head_stops_the_read() -> None:
    with pytest.raises(OpsUnsupportedError):
        parse("IF (T:PANEL:10 .GT. 0) THEN", "X = 1", "END IF")


def test_select_case_without_parentheses() -> None:
    (stmt,) = parse("SELECT CASE I", "CASE 1", "X = 1", "END SELECT")
    assert isinstance(stmt, ir.SelectCase)
    assert stmt.selector == ir.Name("I")
