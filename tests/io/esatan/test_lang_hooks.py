"""Attributes and named-argument functions answered by the reader.

A case file reads attributes of the objects it defines (``rc.NUM_ORBIT_POSITIONS``)
and calls functions with named arguments (``IN_ECLIPSE(...)``).  The evaluator
asks the reader for both through two hooks; without them both stay refused, as
a geometry read wants.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.io.esatan.lang import ast, evaluate, parse, parse_file
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.lang.evaluate import EvaluationError, Value
from pycanha.io.esatan.lang.interpreter import Interpreter

if TYPE_CHECKING:
    from pathlib import Path


def expression(text: str) -> ast.Expr:
    (statement,) = parse(f"BEGIN_MODEL M\nx = {text};\nEND_MODEL\n").statements
    assert isinstance(statement, ast.Assignment)
    return statement.value


def attributes(ref: ast.Ref) -> Value:
    """Two attributes of one object ``c``; anything else is unknown."""
    known: dict[tuple[str, ...], Value] = {
        ("c", "COUNT"): 4,
        ("c", "ORBIT", "PERIOD"): 5400.0,
        ("c", "TABLE"): (1.5, 2.5, 3.5),
    }
    try:
        return known[ref.path]
    except KeyError:
        raise EvaluationError(f"no attribute {'.'.join(ref.path)}") from None


def functions(call: ast.Call) -> Value:
    """``SHADOW(index = i)``: TRUE for even positions; it evaluates its own argument."""
    if call.name.upper() != "SHADOW" or set(call.args) != {"index"}:
        raise EvaluationError(f"unknown function {call.name}")
    index = evaluate(call.args["index"], {"i": 3})
    assert isinstance(index, int)
    return index % 2 == 0


def test_a_dotted_read_is_refused_without_the_hook() -> None:
    with pytest.raises(EvaluationError, match="attribute access"):
        evaluate(expression("c.COUNT"))


def test_a_dotted_read_goes_to_the_hook_inside_arithmetic() -> None:
    assert evaluate(expression("c.COUNT * 2 + 1"), attributes=attributes) == 9
    assert evaluate(expression("c.ORBIT.PERIOD / 60.0"), attributes=attributes) == 90.0


def test_an_element_of_an_attribute_is_read_from_one() -> None:
    assert evaluate(expression("c.TABLE[2]"), attributes=attributes) == 2.5


def test_an_unknown_attribute_stays_an_evaluation_error() -> None:
    with pytest.raises(EvaluationError, match=r"no attribute c\.OTHER"):
        evaluate(expression("c.OTHER"), attributes=attributes)


def test_a_named_call_is_refused_without_the_hook() -> None:
    with pytest.raises(EvaluationError, match="unsupported function call: SHADOW"):
        evaluate(expression("SHADOW(index = 2)"))


def test_a_named_call_goes_to_the_hook() -> None:
    assert evaluate(expression("SHADOW(index = 2)"), functions=functions) is True
    assert evaluate(expression("SHADOW(index = i)"), functions=functions) is False


def test_the_predefined_functions_stay_with_the_evaluator() -> None:
    """A positional call of a predefined function never reaches the hook."""

    def refuse(call: ast.Call) -> Value:
        raise AssertionError(f"{call.name} should not reach the hook")

    assert evaluate(expression("SQRT(16.0) + ATAN2(1.0, 1.0)"), functions=refuse) == 49.0
    assert evaluate(expression("EVAL(2 + 3)"), functions=refuse) == 5


def test_a_hook_answers_a_loop_test_through_the_executor() -> None:
    """The interpreter asks the executor; the executor's evaluation uses its hooks."""

    class Executor:
        def __init__(self) -> None:
            self.variables: dict[str, Value] = {}
            self.passes = 0

        def execute(self, statement: ast.Statement) -> None:
            if isinstance(statement, ast.Declaration) and statement.init is not None:
                self.variables[statement.name] = self.evaluate(statement.init)
            elif isinstance(statement, ast.Assignment):
                self.variables[statement.target.name] = self.evaluate(statement.value)
            elif isinstance(statement, ast.CallStmt):
                self.passes += 1

        def evaluate(self, expr: ast.Expr) -> Value:
            return evaluate(expr, self.variables, attributes=attributes)

        def value(self, expr: ast.Expr, line: int) -> Value | None:
            try:
                return self.evaluate(expr)
            except EvaluationError:
                return None

    executor = Executor()
    diagnostics = DiagnosticCollector(on_diagnostic=lambda _: None)
    statements = parse(
        "BEGIN_MODEL M\nINTEGER i = 0;\n"
        "FOR (i = 1; i <= c.COUNT; i = i + 1) STEP(n = i); END_FOR\nEND_MODEL\n"
    ).statements
    Interpreter(executor, diagnostics, prefix="ERK").run(statements)
    assert executor.passes == 4
    assert not diagnostics.items


def test_a_parse_reports_with_the_prefix_it_is_given(tmp_path: Path) -> None:
    path = tmp_path / "case.erk"
    path.write_text("BEGIN_MODEL M\nINTEGER n = 1; */\nEND_MODEL\n", encoding="utf-8")
    collector = DiagnosticCollector(on_diagnostic=lambda _: None)
    parse_file(path, collector=collector, prefix="ERK")
    assert collector.codes() == {"ERK_STRAY_COMMENT_END"}


def test_a_parse_keeps_the_geometry_prefix_by_default(tmp_path: Path) -> None:
    path = tmp_path / "model.erg"
    path.write_text("BEGIN_MODEL M\nINTEGER n = 1; */\nEND_MODEL\n", encoding="utf-8")
    collector = DiagnosticCollector(on_diagnostic=lambda _: None)
    parse_file(path, collector=collector)
    assert collector.codes() == {"ERG_STRAY_COMMENT_END"}


def test_an_included_file_reports_with_the_same_prefix(tmp_path: Path) -> None:
    (tmp_path / "part.inc").write_text("INTEGER k = 2; */\n", encoding="utf-8")
    path = tmp_path / "case.erk"
    path.write_text(
        f'BEGIN_MODEL M\nINCLUDE "{(tmp_path / "part.inc").as_posix()}"\nEND_MODEL\n',
        encoding="utf-8",
    )
    collector = DiagnosticCollector(on_diagnostic=lambda _: None)
    parse_file(path, collector=collector, prefix="ERK")
    assert collector.codes() == {"ERK_STRAY_COMMENT_END"}
