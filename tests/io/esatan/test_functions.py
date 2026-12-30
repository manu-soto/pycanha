"""Fortran's functions written for the formulas of the core."""

from __future__ import annotations

from pycanha.io.esatan import fortran, functions


def test_the_text_for_the_core() -> None:
    assert functions.for_the_core("K * T1") == "K * T1"
    assert functions.for_the_core("SIN(6.28*TIMEM/P)") == "sin(6.28*time/P)"
    assert functions.for_the_core("ARR1(MAX(A, F(B, C)), 2)") == "ARR1(max(A, F(B, C)), 2)"
    assert functions.for_the_core("SQRT (K") == "SQRT (K"


def test_a_name_folded_is_told_from_a_function_called() -> None:
    values = {"MAX": 3, "N": 7}.get
    assert fortran.fold_integers("K * (MAX / 2)", values) == ("K * 1", {"MAX"})
    assert fortran.fold_integers("K * (MAX(N, 2) / 2)", values) == ("K * 3", {"N"})
