"""Arithmetic and functions of the Workbench language, as ESATAN-TMS evaluates them."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.lang import evaluate, parse
from pycanha.io.esatan.lang.ast import Assignment


def value_of(text: str) -> object:
    (statement,) = parse(f"BEGIN_MODEL M\nx = {text};\nEND_MODEL\n").statements
    assert isinstance(statement, Assignment)
    return evaluate(statement.value)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("7 / 2", 3),
        ("-7 / 2", -3),
        ("2 * 3 + 1", 7),
        ("2 ** 3", 8),
        ("7.0 / 2.0", 3.5),
        ("7 / 2.0", 3.5),
    ],
)
def test_integer_arithmetic_stays_integer(text: str, expected: float) -> None:
    result = value_of(text)
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ALOG10(2.0)", 100.0),
        ("LOG10(100.0)", 2.0),
        ("INT(-2.7)", -3),
        ("INT(2.7)", 2),
        ("ATAN2(1.0, -1.0)", 135.0),
        ("ATAN2(-1.0, -1.0)", -135.0),
    ],
)
def test_the_functions_follow_the_source_format(text: str, expected: float) -> None:
    """ALOG10 is the antilogarithm and INT rounds down; ATAN2 keeps the quadrant."""
    assert value_of(text) == pytest.approx(expected)
