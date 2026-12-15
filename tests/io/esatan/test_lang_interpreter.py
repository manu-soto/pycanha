"""Running the control flow of a Workbench statement stream.

The interpreter is tested here through a minimal executor that keeps plain
variables and records every call statement it is handed, so what is checked is
only the control flow: which statements run, how many times, and in what order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan.lang import ast
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.lang.evaluate import EvaluationError, Value, evaluate
from pycanha.io.esatan.lang.interpreter import Interpreter
from pycanha.io.esatan.lang.parser import parse, parse_file

if TYPE_CHECKING:
    from pathlib import Path


class Recorder:
    """An executor with plain variables that records each call as (name, args)."""

    def __init__(self) -> None:
        self.variables: dict[str, Value] = {}
        self.calls: list[tuple[str, dict[str, Value]]] = []
        self.declared: list[str] = []

    def execute(self, statement: ast.Statement) -> None:
        if isinstance(statement, ast.Declaration):
            self.declared.append(statement.name)
            if statement.init is not None:
                self.variables[statement.name] = evaluate(statement.init, self.variables)
        elif isinstance(statement, ast.Assignment):
            self.variables[statement.target.name] = evaluate(statement.value, self.variables)
        elif isinstance(statement, ast.CallStmt):
            args = {key: evaluate(expr, self.variables) for key, expr in statement.args.items()}
            self.calls.append((statement.name, args))

    def value(self, expr: ast.Expr, line: int) -> Value | None:
        try:
            return evaluate(expr, self.variables)
        except EvaluationError:
            return None


def run(
    body: str, *, max_iterations: int = 1000, prefix: str = "ERG"
) -> tuple[Recorder, DiagnosticCollector]:
    recorder = Recorder()
    diagnostics = DiagnosticCollector(on_diagnostic=lambda _: None)
    statements = parse(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n").statements
    Interpreter(recorder, diagnostics, prefix=prefix, max_iterations=max_iterations).run(statements)
    return recorder, diagnostics


def marks(recorder: Recorder) -> list[Value]:
    return [args["n"] for name, args in recorder.calls if name == "MARK"]


# -- selection -------------------------------------------------------------


def test_an_if_runs_the_branch_its_test_selects() -> None:
    recorder, diagnostics = run(
        "INTEGER k = 2;\n"
        "IF (k > 1) THEN MARK(n = 1); ELSE MARK(n = 2); END_IF\n"
        "IF (k > 5) THEN MARK(n = 3); ELSE MARK(n = 4); END_IF\n"
        "IF (FALSE) THEN MARK(n = 5); END_IF\n"
    )
    assert marks(recorder) == [1, 4]
    assert not diagnostics.items


def test_a_switch_runs_the_first_equal_case_or_else_the_default() -> None:
    recorder, diagnostics = run(
        "INTEGER k = 2;\n"
        "SWITCH (k) CASE 1: MARK(n = 1); CASE 2: MARK(n = 2); CASE 2: MARK(n = 22);\n"
        "  DEFAULT: MARK(n = 0); END_SWITCH\n"
        "SWITCH (k + 5) CASE 1: MARK(n = 1); DEFAULT: MARK(n = 0); END_SWITCH\n"
    )
    # k + 5 is computed as a real; an integral value still selects.
    assert marks(recorder) == [2, 0]
    assert not diagnostics.items


def test_a_switch_without_a_default_is_refused_whole() -> None:
    recorder, diagnostics = run("SWITCH (1) CASE 1: MARK(n = 1); END_SWITCH\n")
    assert marks(recorder) == []
    assert diagnostics.codes() == {"ERG_SWITCH_FORM"}


# -- iteration -------------------------------------------------------------


def test_a_for_loop_runs_its_body_and_leaves_the_counter_at_its_last_value() -> None:
    recorder, diagnostics = run(
        "INTEGER i;\nFOR (i = 1; i <= 3; i = EVAL(i + 1))\n  MARK(n = i);\nEND_FOR\n"
    )
    assert marks(recorder) == [1, 2, 3]
    assert recorder.variables["i"] == 4
    assert not diagnostics.items


def test_loops_nest() -> None:
    recorder, _ = run(
        "INTEGER i; INTEGER j;\n"
        "FOR (i = 1; i <= 2; i = EVAL(i + 1))\n"
        "  FOR (j = 1; j <= 3; j = EVAL(j + 1)) MARK(n = 10 * i + j); END_FOR\n"
        "END_FOR\n"
    )
    assert marks(recorder) == [11, 12, 13, 21, 22, 23]


def test_a_while_loop_tests_first_and_a_repeat_loop_last() -> None:
    recorder, _ = run(
        "INTEGER k = 5;\n"
        "WHILE (k < 5) MARK(n = 1); k = EVAL(k + 1); END_WHILE\n"
        "REPEAT MARK(n = 2); k = EVAL(k + 1); UNTIL (k >= 5) END_REPEAT\n"
        "k = 0;\n"
        "REPEAT MARK(n = 3); k = EVAL(k + 1); UNTIL (k >= 2) END_REPEAT\n"
    )
    # The WHILE body never runs; each REPEAT runs at least once.
    assert marks(recorder) == [2, 3, 3]


def test_a_loop_whose_test_changes_only_on_some_passes_runs_to_its_end() -> None:
    """The body may change what the test reads only now and then, or through a flag."""
    recorder, diagnostics = run(
        "INTEGER k = 0;\nINTEGER pass = 0;\n"
        "WHILE (k < 3) pass = EVAL(pass + 1); MARK(n = pass);\n"
        "  IF (pass == 2 || pass == 4 || pass == 6) THEN k = EVAL(k + 1); END_IF\n"
        "END_WHILE\n"
        "LOGICAL done = FALSE;\nINTEGER i = 0;\n"
        "WHILE (done == FALSE) i = EVAL(i + 1); IF (i == 3) THEN done = TRUE; END_IF END_WHILE\n"
        "MARK(n = i);\n"
    )
    assert marks(recorder) == [1, 2, 3, 4, 5, 6, 3]
    assert not diagnostics.items


def test_a_loop_that_runs_too_long_is_stopped_at_the_limit() -> None:
    recorder, diagnostics = run(
        "INTEGER k = 0;\nWHILE (k >= 0) MARK(n = k); k = EVAL(k + 1); END_WHILE\n",
        max_iterations=5,
    )
    assert marks(recorder) == [0, 1, 2, 3, 4]
    assert diagnostics.codes() == {"ERG_LOOP_LIMIT"}


def test_a_for_loop_without_a_test_is_refused() -> None:
    recorder, diagnostics = run("INTEGER i;\nFOR (i = 1; ; i = EVAL(i + 1)) MARK(n = i); END_FOR\n")
    assert marks(recorder) == []
    assert diagnostics.codes() == {"ERG_LOOP_TEST"}


# -- what is refused -------------------------------------------------------


@pytest.mark.parametrize("test", ["1", '"yes"', "undefined_name > 1"])
def test_a_test_that_is_not_logical_runs_neither_branch(test: str) -> None:
    recorder, diagnostics = run(f"IF ({test}) THEN MARK(n = 1); ELSE MARK(n = 2); END_IF\n")
    assert marks(recorder) == []
    assert diagnostics.codes() == {"ERG_TEST_VALUE"}


def test_a_declaration_inside_a_construct_is_refused() -> None:
    recorder, diagnostics = run("REAL a = 1.0;\nIF (TRUE) THEN REAL b = 2.0; MARK(n = 1); END_IF\n")
    assert recorder.declared == ["a"]
    assert marks(recorder) == [1]
    assert diagnostics.codes() == {"ERG_DECLARATION_IN_BLOCK"}


def test_an_include_inside_a_construct_is_read_with_its_branch(tmp_path: Path) -> None:
    """The included statements belong to the branch: only the branch taken runs them."""
    (tmp_path / "taken.gmm").write_text("MARK(n = 1);\n", encoding="utf-8")
    (tmp_path / "other.gmm").write_text("MARK(n = 2);\n", encoding="utf-8")
    model = tmp_path / "model.erg"
    model.write_text(
        'BEGIN_MODEL M\nIF (TRUE) THEN\nINCLUDE "taken.gmm"\nELSE\nINCLUDE "other.gmm"\n'
        "END_IF\nEND_MODEL\n",
        encoding="utf-8",
    )
    recorder = Recorder()
    diagnostics = DiagnosticCollector(on_diagnostic=lambda _: None)
    Interpreter(recorder, diagnostics, prefix="ERG").run(parse_file(model).statements)
    assert marks(recorder) == [1]
    assert not diagnostics.items


def test_the_codes_carry_the_readers_prefix() -> None:
    _, diagnostics = run("IF (1) THEN MARK(n = 1); END_IF\n", prefix="ERK")
    assert diagnostics.codes() == {"ERK_TEST_VALUE"}


def test_a_refusal_raises_under_strict() -> None:
    diagnostics = DiagnosticCollector(strict=True, on_diagnostic=lambda _: None)
    statements = parse("BEGIN_MODEL M\nIF (1) THEN END_IF\nEND_MODEL\n").statements
    with pytest.raises(EsatanParseError):
        Interpreter(Recorder(), diagnostics, prefix="ERG").run(statements)


def test_the_reported_file_is_restored_after_a_run() -> None:
    diagnostics = DiagnosticCollector(on_diagnostic=lambda _: None)
    diagnostics.current_source = "outer.erg"
    statements = parse("MARK(n = 1);\n", source_name="inner.gmm").statements
    Interpreter(Recorder(), diagnostics, prefix="ERG").run(statements)
    assert diagnostics.current_source == "outer.erg"
