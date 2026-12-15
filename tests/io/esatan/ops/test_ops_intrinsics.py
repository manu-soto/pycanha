"""Fortran 77 intrinsic functions of the operations blocks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pycanha.io.esatan.ops import OpsRuntimeError
from pycanha.io.esatan.ops.fortran_intrinsics import (
    INTRINSICS,
    UNSUPPORTED_INTRINSICS,
    call_intrinsic,
)
from pycanha.io.esatan.ops.ftypes import FType, real_literal, type_of


def test_generic_intrinsics_keep_their_argument_type() -> None:
    root = call_intrinsic("SQRT", [real_literal("2.0")])
    assert type_of(root) is FType.REAL
    assert float(root) == float(np.float32(math.sqrt(2.0)))
    assert call_intrinsic("sqrt", [2.0]) == math.sqrt(2.0)
    assert call_intrinsic("MAX", [1, 7, 3]) == 7
    assert (
        type_of(call_intrinsic("AMAX1", [real_literal("1.5"), real_literal("2.5")])) is FType.REAL
    )
    assert call_intrinsic("ABS", [-3]) == 3
    assert call_intrinsic("MOD", [-7, 3]) == -1
    assert call_intrinsic("MOD", [7.5, 2.0]) == 1.5
    assert call_intrinsic("SIGN", [3, -1]) == -3
    assert call_intrinsic("DIM", [2.0, 5.0]) == 0.0
    assert call_intrinsic("ATAN2", [1.0, 1.0]) == math.atan2(1.0, 1.0)


def test_conversion_and_rounding_intrinsics() -> None:
    assert call_intrinsic("INT", [-2.7]) == -2
    assert call_intrinsic("NINT", [2.5]) == 3
    assert call_intrinsic("NINT", [-2.5]) == -3
    assert call_intrinsic("ANINT", [-2.5]) == -3.0
    assert call_intrinsic("AINT", [-2.7]) == -2.0
    assert call_intrinsic("DBLE", [real_literal("0.1")]) == 0.10000000149011612
    assert type_of(call_intrinsic("REAL", [3])) is FType.REAL
    assert call_intrinsic("DPROD", [real_literal("0.5"), real_literal("3.0")]) == 1.5


def test_character_intrinsics() -> None:
    assert call_intrinsic("INDEX", ["ABCD", "CD"]) == 3
    assert call_intrinsic("INDEX", ["ABCD", "X"]) == 0
    assert call_intrinsic("LEN", ["Cold "]) == 5
    assert call_intrinsic("ICHAR", ["A"]) == 65
    assert call_intrinsic("CHAR", [66]) == "B"
    assert call_intrinsic("LGE", ["AB", "AB  "])


def test_the_mixed_type_max_and_min_specifics() -> None:
    assert call_intrinsic("MAX1", [real_literal("2.5"), real_literal("1.5")]) == 2
    assert type_of(call_intrinsic("AMAX0", [1, 4])) is FType.REAL
    assert call_intrinsic("MIN1", [real_literal("2.5"), real_literal("-1.5")]) == -1
    assert float(call_intrinsic("AMIN0", [3, 4])) == 3.0


def test_intrinsics_not_evaluated_are_listed() -> None:
    assert {"LEN_TRIM", "TRIM", "CMPLX"} <= UNSUPPORTED_INTRINSICS
    assert not UNSUPPORTED_INTRINSICS & INTRINSICS.keys()


def test_domain_errors_give_ieee_values() -> None:
    assert math.isnan(float(call_intrinsic("SQRT", [-1.0])))
    assert call_intrinsic("LOG", [0.0]) == -math.inf


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("MAX", [1, 2.0]),
        ("DSQRT", [real_literal("2.0")]),
        ("SQRT", [4]),
        ("IABS", [1.0]),
        ("MOD", [1]),
        ("MOD", [1, 0]),
        ("NINT", [math.inf]),
        ("NOSUCH", [1]),
    ],
)
def test_intrinsic_argument_errors(name: str, args: list[object]) -> None:
    with pytest.raises(OpsRuntimeError):
        call_intrinsic(name, args)  # type: ignore[arg-type]
