"""Binding arguments that take a list of REALs, INTEGERs or LOGICALs of any length."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.lang import ast, evaluate, parse
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.lang.evaluate import EvaluationError, Value
from pycanha.io.esatan.lang.signatures import ArgType, Binding, Matrix, Param, Signature, bind

LISTS = Signature(
    "LISTS",
    (
        Param(name="limits", type=ArgType.REALS),
        Param(name="repeats", type=ArgType.INTEGER_LIST),
        Param(name="flags", type=ArgType.LOGICAL_LIST),
    ),
)


class Scope:
    def __init__(self) -> None:
        self.variables: dict[str, Value] = {"band": (0.3, 0.5, 0.7, 0.9)}

    def value(self, expr: ast.Expr, line: int) -> Value | None:
        try:
            return evaluate(expr, self.variables)
        except EvaluationError:
            return None

    def kind_of(self, name: str) -> str | None:
        return "REAL" if name in self.variables else None

    def matrix(self, name: str) -> Matrix | None:
        return None


def call(arguments: str) -> tuple[Binding, DiagnosticCollector]:
    (statement,) = parse(f"BEGIN_MODEL M\nLISTS({arguments});\nEND_MODEL\n").statements
    assert isinstance(statement, ast.CallStmt)
    diagnostics = DiagnosticCollector(on_diagnostic=lambda _: None)
    return bind(LISTS, statement, Scope(), diagnostics, prefix="ERE"), diagnostics


def test_lists_bind_whatever_their_length() -> None:
    binding, diagnostics = call("limits = band, repeats = {1, 3, 1, 2}, flags = {TRUE, FALSE}")
    assert not diagnostics.items
    assert binding.get("limits") == (0.3, 0.5, 0.7, 0.9)
    assert binding.get("repeats") == (1, 3, 1, 2)
    assert binding.get("flags") == (True, False)


def test_a_literal_real_list_and_a_single_item() -> None:
    binding, diagnostics = call("limits = {0.3, 0.5}, repeats = {4}, flags = {TRUE}")
    assert not diagnostics.items
    assert binding.get("limits") == (0.3, 0.5)
    assert binding.get("repeats") == (4,)
    assert binding.get("flags") == (True,)


@pytest.mark.parametrize(
    ("argument", "why"),
    [
        ("limits = {0.3, TRUE}", "is not a list of REALs"),
        ("repeats = {1, 2.5}", "is not a list of INTEGERs"),
        ("repeats = {TRUE}", "is not a list of INTEGERs"),
        ("flags = {1, 0}", "is not a list of TRUE / FALSE"),
    ],
)
def test_a_list_with_an_item_of_another_type_is_refused(argument: str, why: str) -> None:
    binding, diagnostics = call(argument)
    assert not binding.arguments
    (diagnostic,) = diagnostics.items
    assert diagnostic.code == "ERE_ARGUMENT_TYPE"
    assert why in diagnostic.message
