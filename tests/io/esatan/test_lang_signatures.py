"""Binding procedure arguments by type: values, names, matrices, outputs, aliases."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.lang import ast, evaluate, parse
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.lang.evaluate import EvaluationError, Value
from pycanha.io.esatan.lang.signatures import (
    CODES,
    ArgType,
    Binding,
    Matrix,
    Param,
    Reference,
    Signature,
    bind,
    matrix_from,
    shape_from_dims,
)

PROCEDURE = Signature(
    "SET_UP",
    (
        Param(name="target", type=ArgType.SYMBOL, required=True, kinds=("WIDGET",)),
        Param(name="title", type=ArgType.STRING),
        Param(
            name="mode",
            type=ArgType.STRING,
            choices=("FAST", "Whole Thing"),
            synonyms={"QUICK": "FAST"},
        ),
        Param(name="kinds", type=ArgType.STRING_LIST, choices=("A", "B", "C")),
        Param(name="height", type=ArgType.REAL, aliases=("hieght",)),
        Param(name="count", type=ArgType.INTEGER),
        Param(name="enabled", type=ArgType.LOGICAL),
        Param(name="axis", type=ArgType.VECTOR),
        Param(name="table", type=ArgType.MATRIX, columns=2),
        Param(name="angle", type=ArgType.REAL_OR_PROPERTY),
        Param(name="parts", type=ArgType.SYMBOL_LIST, kinds=("WIDGET",)),
        Param(name="refs", type=ArgType.NAMES),
        Param(name="status", type=ArgType.OUT_INTEGER),
        Param(name="legacy", type=ArgType.LOGICAL, deprecated=True),
    ),
)


class Scope:
    """Plain variables and declarations, as a reader would hold them."""

    def __init__(self) -> None:
        self.variables: dict[str, Value] = {"h": 2.5, "n": 3, "p": (0.0, 1.0, 0.0)}
        self.kinds = {
            "w1": "WIDGET",
            "w2": "WIDGET",
            "other": "GADGET",
            "h": "REAL",
            "n": "INTEGER",
            "p": "POINT",
            "tab": "REAL",
            "wide": "REAL",
            "phi": "PROPERTY",
        }
        self.matrices = {
            "tab": Matrix((2, 2), (0.0, 1.0, 10.0, 2.0)),
            "wide": Matrix((1, 3), (1.0, 2.0, 3.0)),
        }

    def value(self, expr: ast.Expr, line: int) -> Value | None:
        try:
            return evaluate(expr, self.variables)
        except EvaluationError:
            return None

    def kind_of(self, name: str) -> str | None:
        return self.kinds.get(name)

    def matrix(self, name: str) -> Matrix | None:
        return self.matrices.get(name)


def call(arguments: str) -> tuple[Binding, DiagnosticCollector]:
    (statement,) = parse(f"BEGIN_MODEL M\nSET_UP({arguments});\nEND_MODEL\n").statements
    assert isinstance(statement, ast.CallStmt)
    diagnostics = DiagnosticCollector(on_diagnostic=lambda _: None)
    return bind(PROCEDURE, statement, Scope(), diagnostics, prefix="ERK"), diagnostics


def test_each_type_binds_its_own_kind_of_value() -> None:
    binding, diagnostics = call(
        'target = w1, title = "a", mode = "fast", kinds = "A, c", height = h * 2.0, '
        "count = n + 1, enabled = FALSE, axis = p, table = tab, angle = 30.0, "
        'parts = {w1, w2}, refs = {"w1:face2", "w2"}, status = n'
    )
    assert not diagnostics.items
    assert binding.complete
    assert binding.get("target") == Reference("WIDGET", "w1")
    assert binding.get("title") == "a"
    assert binding.get("mode") == "FAST"
    assert binding.get("kinds") == "A, C"
    assert binding.get("height") == 5.0
    assert binding.get("count") == 4
    assert binding.get("enabled") is False
    assert binding.get("axis") == (0.0, 1.0, 0.0)
    assert binding.get("table") == Matrix((2, 2), (0.0, 1.0, 10.0, 2.0))
    assert binding.get("angle") == 30.0
    assert binding.get("parts") == (Reference("WIDGET", "w1"), Reference("WIDGET", "w2"))
    assert binding.get("refs") == ("w1:face2", "w2")
    assert binding.outputs == {"status": "n"}


def test_a_property_is_bound_by_name_where_a_real_may_be_one() -> None:
    binding, diagnostics = call("target = w1, angle = phi")
    assert binding.get("angle") == Reference("PROPERTY", "phi")
    assert not diagnostics.items


def test_an_integer_given_for_a_real_refuses_the_whole_call() -> None:
    """The language has no mixed arithmetic: the call is refused, not only the argument."""
    binding, diagnostics = call('target = w1, height = 2, title = "kept out"')
    assert "height" not in binding
    assert binding.rejected == ("height",)
    assert not binding.complete
    assert diagnostics.codes() == {"ERK_INTEGER_FOR_REAL"}


@pytest.mark.parametrize(
    ("argument", "why"),
    [
        ("count = 2.5", "is not an INTEGER"),
        ("enabled = 1", "is not TRUE or FALSE"),
        ("height = TRUE", "is not a REAL"),
        ("axis = [1.0, 2.0]", "is not three REALs"),
        ("table = wide", "has 3 columns, where 2 are needed"),
        ("table = h", "is not a REAL matrix"),
        ("status = h", "'h' is a REAL"),
        ("parts = {w1, other}", "'other' is a GADGET"),
        ("title = 3.0", "is not a STRING"),
        ("refs = {1.0}", "list references as strings"),
    ],
)
def test_a_mistyped_argument_refuses_the_whole_call(argument: str, why: str) -> None:
    binding, diagnostics = call(f'target = w1, title = "kept out", {argument}')
    name = argument.split(" =", maxsplit=1)[0]
    assert name not in binding
    (diagnostic,) = diagnostics.items
    assert diagnostic.code == "ERK_ARGUMENT_TYPE"
    assert why in diagnostic.message
    assert binding.rejected == (name,)
    assert not binding.complete


def test_an_option_outside_the_choices_drops_only_that_argument() -> None:
    binding, diagnostics = call('target = w1, mode = "SLOW", kinds = "A, D", height = 2.5')
    assert "mode" not in binding
    assert "kinds" not in binding
    assert binding.get("height") == 2.5
    assert binding.complete
    assert [d.code for d in diagnostics.items] == ["ERK_OPTION_VALUE", "ERK_OPTION_VALUE"]


def test_a_deprecated_spelling_is_read_under_its_name() -> None:
    binding, diagnostics = call('target = w1, hieght = 1.5, mode = "QUICK", legacy = TRUE')
    assert binding.get("height") == 1.5
    assert binding.get("mode") == "FAST"
    assert binding.get("legacy") is True
    assert [d.code for d in diagnostics.items] == [
        "ERK_DEPRECATED_ARGUMENT",
        "ERK_DEPRECATED_OPTION",
        "ERK_DEPRECATED_ARGUMENT",
    ]


def test_unknown_missing_and_repeated_arguments_are_named() -> None:
    binding, diagnostics = call("colour = 3, height = 1.0, hieght = 2.0")
    assert not binding.complete
    assert binding.missing == ("target",)
    assert binding.get("height") == 1.0
    assert diagnostics.codes() == {
        "ERK_UNKNOWN_ARGUMENT",
        "ERK_REPEATED_ARGUMENT",
        "ERK_MISSING_ARGUMENT",
    }


def test_a_symbol_that_is_not_declared_is_named() -> None:
    binding, diagnostics = call("target = nobody")
    assert diagnostics.codes() == {"ERK_UNKNOWN_SYMBOL"}
    assert not binding.complete
    assert binding.missing == ()


def test_unnamed_arguments_are_refused() -> None:
    _, diagnostics = call("target = w1, 3.0")
    assert diagnostics.codes() == {"ERK_POSITIONAL_ARGUMENT"}


def test_every_reported_code_is_listed() -> None:
    _, first = call("colour = 3, hieght = 2.0, height = 1.0, count = 2.5, 3.0")
    _, second = call('target = nobody, mode = "QUICK", kinds = "Z", height = 2, angle = gone')
    found = {code.removeprefix("ERK_") for code in first.codes() | second.codes()}
    assert found <= set(CODES)
    assert len(found) == len(CODES)


def declaration(text: str) -> ast.Declaration:
    (statement,) = parse(f"BEGIN_MODEL M\n{text}\nEND_MODEL\n").statements
    assert isinstance(statement, ast.Declaration)
    return statement


def test_a_declared_matrix_keeps_its_shape() -> None:
    statement = declaration("REAL m[3, 7];")
    shape = shape_from_dims(evaluate(size) for size in statement.dims)
    assert shape == (3, 7)
    assert Matrix.zeros((3, 7)).values == (0.0,) * 21


def test_a_matrix_fills_row_by_row_from_one() -> None:
    statement = declaration("REAL m[2, 3] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};")
    assert statement.init is not None
    matrix = matrix_from(evaluate(statement.init), (2, 3))
    assert matrix.rows() == ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
    assert matrix.values[matrix.position(2, 1)] == 4.0
    assert matrix.with_element(1, 3, 9.0).rows()[0] == (1.0, 2.0, 9.0)
    with pytest.raises(EvaluationError, match="outside a 2 x 3"):
        matrix.position(3, 1)


@pytest.mark.parametrize(
    ("value", "shape"),
    [((1.0, 2.0, 3.0), (2, 2)), ((1.0, "a", 3.0, 4.0), (2, 2)), (1.0, (1, 1))],
)
def test_a_matrix_refuses_values_that_do_not_fill_it(value: Value, shape: tuple[int, int]) -> None:
    with pytest.raises(EvaluationError, match="matrix cannot take"):
        matrix_from(value, shape)


@pytest.mark.parametrize("dims", [(0,), (2.0,), (True,)])
def test_a_dimension_is_a_positive_integer(dims: tuple[Value, ...]) -> None:
    with pytest.raises(EvaluationError, match="positive INTEGER"):
        shape_from_dims(dims)


@pytest.mark.parametrize(
    "argument",
    [
        "axis = [1, 0, 0]",
        "axis = [1.0, 0.0, n]",
        "height = 7 * 1.0e5",
        "height = h + n",
        "height = n / 2.0",
        "angle = -(2 * h)",
    ],
)
def test_an_integer_among_reals_refuses_the_whole_call(argument: str) -> None:
    binding, diagnostics = call(f"target = w1, {argument}")
    assert diagnostics.codes() == {"ERK_INTEGER_FOR_REAL"}
    assert not binding.complete


@pytest.mark.parametrize(
    "argument",
    ["height = 7.0 * 1.0e5", "height = h * h", "count = n * 2", "height = REAL(n) * 2.0"],
)
def test_arithmetic_of_one_type_is_read(argument: str) -> None:
    binding, diagnostics = call(f"target = w1, {argument}")
    assert not diagnostics.items
    assert binding.complete


def test_an_argument_that_cannot_be_evaluated_refuses_the_call() -> None:
    binding, diagnostics = call("target = w1, height = nowhere * 2.0")
    assert diagnostics.codes() == {"ERK_UNEVALUATED_ARGUMENT"}
    assert not binding.complete


def test_a_diagnostic_names_the_line_of_its_argument() -> None:
    (statement,) = parse(
        "BEGIN_MODEL M\nSET_UP(target = w1,\n    title = 3.0,\n    height = 2);\nEND_MODEL\n"
    ).statements
    assert isinstance(statement, ast.CallStmt)
    diagnostics = DiagnosticCollector(on_diagnostic=lambda _: None)
    bind(PROCEDURE, statement, Scope(), diagnostics, prefix="ERK")
    assert [(d.code, d.line) for d in diagnostics] == [
        ("ERK_ARGUMENT_TYPE", 3),
        ("ERK_INTEGER_FOR_REAL", 4),
    ]
