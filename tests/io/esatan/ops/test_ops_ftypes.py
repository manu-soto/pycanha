"""Fortran 77 types and arithmetic of the operations blocks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pycanha.io.esatan.ops import OpsRuntimeError
from pycanha.io.esatan.ops.ftypes import (
    FType,
    arithmetic,
    compare,
    concatenate,
    convert,
    implicit_type,
    logical,
    negate,
    real_literal,
    type_of,
)

F32 = np.float32

# -- literals and types --------------------------------------------------------


def test_a_real_literal_is_single_precision() -> None:
    value = real_literal("0.1")
    assert type_of(value) is FType.REAL
    assert float(value) == 0.10000000149011612


def test_a_real_literal_is_rounded_from_its_decimal_value() -> None:
    # Just below the half-way point between 1 + 2**-23 and 1 + 2**-22: going
    # through the nearest double lands on the half-way point and rounds up.
    text = "1.0000001788139343261718749"
    assert float(np.float32(float(text))) == 1 + 2**-22
    assert float(real_literal(text)) == 1 + 2**-23


@pytest.mark.parametrize(
    ("name", "kind"),
    [("I", FType.INTEGER), ("nloop", FType.INTEGER), ("X", FType.DOUBLE), ("Hot", FType.DOUBLE)],
)
def test_implicit_types(name: str, kind: FType) -> None:
    assert implicit_type(name) is kind


def test_type_of_each_value_class() -> None:
    assert [type_of(v) for v in (True, 3, F32(1.0), 1.0, "A")] == [
        FType.LOGICAL,
        FType.INTEGER,
        FType.REAL,
        FType.DOUBLE,
        FType.CHARACTER,
    ]


# -- arithmetic ----------------------------------------------------------------


def test_integer_division_truncates_towards_zero() -> None:
    assert arithmetic("/", 7, 2) == 3
    assert arithmetic("/", -7, 2) == -3
    assert arithmetic("*", arithmetic("/", 1, 2), real_literal("10.0")) == 0.0


def test_the_result_takes_the_highest_operand_type() -> None:
    single = arithmetic("*", real_literal("0.32"), real_literal("1.1"))
    assert type_of(single) is FType.REAL
    assert float(single) == float(F32(float(F32(0.32)) * float(F32(1.1))))
    assert float(single) != 0.32 * 1.1
    double = arithmetic("+", real_literal("0.1"), 1.0)
    assert type_of(double) is FType.DOUBLE
    assert double == 1.0 + float(F32(0.1))
    assert type_of(arithmetic("+", 1, real_literal("2.0"))) is FType.REAL


def test_powers() -> None:
    assert arithmetic("**", 2, 10) == 1024
    assert arithmetic("**", 2, -1) == 0
    assert arithmetic("**", -1, -3) == -1
    assert type_of(arithmetic("**", real_literal("1.5"), 2)) is FType.REAL
    assert arithmetic("**", 2.0, -2) == 0.25
    assert type_of(arithmetic("**", 2, real_literal("0.5"))) is FType.REAL
    assert math.isnan(float(arithmetic("**", -8.0, 1.0 / 3.0)))


def test_floating_division_by_zero_gives_ieee_values() -> None:
    assert arithmetic("/", 1.0, 0.0) == math.inf
    assert arithmetic("/", -1.0, 0.0) == -math.inf
    assert math.isnan(float(arithmetic("/", 0.0, 0.0)))


@pytest.mark.parametrize(
    ("op", "left", "right", "code"),
    [
        ("/", 1, 0, "OPS_DIVIDE_BY_ZERO"),
        ("*", 2**30, 4, "OPS_INTEGER_OVERFLOW"),
        ("+", 1, "A", "OPS_TYPE"),
        ("+", True, 1, "OPS_TYPE"),
    ],
)
def test_arithmetic_errors(op: str, left: object, right: object, code: str) -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        arithmetic(op, left, right)  # type: ignore[arg-type]
    assert caught.value.code == code


def test_negation_keeps_the_type() -> None:
    assert type_of(negate(F32(2.0))) is FType.REAL
    assert negate(3) == -3


# -- assignment conversions ----------------------------------------------------


def test_assignment_conversions() -> None:
    assert convert(-2.7, FType.INTEGER) == -2
    assert convert(real_literal("0.1"), FType.DOUBLE) == 0.10000000149011612
    assert type_of(convert(0.1, FType.REAL)) is FType.REAL
    assert convert("Hot", FType.CHARACTER, 5) == "Hot  "
    assert convert("Nominal", FType.CHARACTER, 3) == "Nom"
    with pytest.raises(OpsRuntimeError):
        convert(1.0, FType.LOGICAL)
    with pytest.raises(OpsRuntimeError):
        convert("1", FType.DOUBLE)
    with pytest.raises(OpsRuntimeError):
        convert(math.inf, FType.INTEGER)


def test_comparisons_and_logical_operators() -> None:
    assert compare(".EQ.", "AB", "AB  ")
    assert compare(".LT.", "AB", "AC")
    assert compare(".EQ.", 1, 1.0)
    assert compare(".GT.", real_literal("0.1"), 0.1)
    assert logical(".NEQV.", True, False)
    assert concatenate("A", "B") == "AB"
    with pytest.raises(OpsRuntimeError):
        compare(".EQ.", True, True)
    with pytest.raises(OpsRuntimeError):
        logical(".AND.", 1, True)
