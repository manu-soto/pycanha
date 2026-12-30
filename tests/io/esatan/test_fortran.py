"""Fortran 77 arithmetic of ESATAN expressions."""

from __future__ import annotations

import numpy as np
import pytest

from pycanha.io.esatan import fortran
from pycanha.io.esatan.fortran import FortranError, Value

_NAMES = {"NI": Value("I", 5), "K": Value("R8", 3.0)}


def _names(name: str) -> Value:
    if name not in _NAMES:
        raise FortranError(name)
    return _NAMES[name]


class TestEvaluate:
    @pytest.mark.parametrize(
        ("expr", "value"),
        [
            ("7 / 2", Value("I", 3)),
            ("-7 / 2", Value("I", -3)),
            ("NI / 2 * 1.0", Value("R8", 2.0)),
            ("NI / 2.0", Value("R8", 2.5)),
            ("K / 2", Value("R8", 1.5)),
            ("2 ** 10", Value("I", 1024)),
            ("2 ** (-1)", Value("I", 0)),
            ("(-1) ** (-3)", Value("I", -1)),
            ("2.0 ** 3", Value("R8", 8.0)),
            ("1.0D0 + NI", Value("R8", 6.0)),
        ],
    )
    def test_fortran_typing(self, expr: str, value: Value) -> None:
        assert fortran.evaluate(expr, _names) == value

    def test_single_precision_literals(self) -> None:
        assert fortran.evaluate("0.1", single_precision=True) == Value("R4", float(np.float32(0.1)))
        assert fortran.evaluate("0.1D0", single_precision=True) == Value("R8", 0.1)
        # Single precision until a double operand.
        assert fortran.evaluate("0.1 * 3", single_precision=True).value == float(
            np.float32(0.1) * np.float32(3)
        )
        assert fortran.evaluate("0.1 * 3.0D0", single_precision=True).value == (
            float(np.float32(0.1)) * 3.0
        )

    def test_calls(self) -> None:
        def calls(name: str, args: tuple[Value, ...]) -> Value:
            assert name == "GL"
            return Value("R8", float(sum(a.value for a in args)))

        assert fortran.evaluate("GL(1, 2) * 2", calls=calls) == Value("R8", 6.0)

    @pytest.mark.parametrize(
        "expr", ["T1 .GT. 0.0", "'TEXT'", "UNKNOWN * 2", "1 / 0", "2 ** 40", "A ="]
    )
    def test_what_is_not_arithmetic_raises(self, expr: str) -> None:
        with pytest.raises(FortranError):
            fortran.evaluate(expr, _names)

    def test_has_names(self) -> None:
        assert not fortran.has_names("1.0D-3 * 2E5 + 7")
        assert fortran.has_names("2 * K")


class TestFoldIntegers:
    @staticmethod
    def _integer(name: str) -> int | None:
        return {"NI": 5}.get(name)

    @pytest.mark.parametrize(
        ("expr", "folded", "names"),
        [
            ("NI / 2 * 1.0", "2 * 1.0", {"NI"}),
            # Compiled: the division of literals beside a name truncates too.
            ("1 / 2 * K", "0 * K", set()),
            ("K + 1 / 2", "K + 0", set()),
            ("(1 + NI) / 4 * K", "1 * K", {"NI"}),
            ("K * NI", "K * 5", {"NI"}),
            ("K * 2.5", "K * 2.5", set()),
            ("K / 2", "K / 2", set()),
        ],
    )
    def test_integer_parts_are_folded(self, expr: str, folded: str, names: set[str]) -> None:
        assert fortran.fold_integers(expr, self._integer) == (folded, names)

    @pytest.mark.parametrize(
        ("expr", "truncates"),
        [("K + 1 / 2", True), ("K + 4 / 2", False), ("K / 2", False), ("1.0 / 2", False)],
    )
    def test_truncating_literal_division(self, expr: str, truncates: bool) -> None:
        assert fortran.truncating_literal_division(expr) is truncates

    def test_integer_array_elements(self) -> None:
        def element(name: str, indices: tuple[int, ...]) -> int | None:
            return 5 if name == "IARR" and indices == (3,) else None

        assert fortran.fold_integers("IARR(3) / 2 * 1.0", self._integer, element) == (
            "2 * 1.0",
            {"IARR"},
        )


@pytest.mark.parametrize("count", [150, 1000, 20000])
def test_a_long_sum_is_evaluated_and_folded(count: int) -> None:
    text = " + ".join(["K * 7 / 2"] * count)
    value = fortran.evaluate(text, lambda _name: fortran.Value("R8", 2.0))
    assert value == fortran.Value("R8", 7.0 * count)
    folded, names = fortran.fold_integers(f"{text} - N / 2", {"N": 7}.get)
    assert folded == f"{text} - 3"
    assert names == {"N"}
    assert fortran.truncating_literal_division(f"{text} + 7 / 2")
    assert not fortran.truncating_literal_division(f"{text} + 8 / 2")


@pytest.mark.parametrize("count", [150, 5000])
def test_a_long_sum_in_parentheses_is_folded(count: int) -> None:
    text = " - ".join(["K"] * count)
    folded, _ = fortran.fold_integers(f"2.0 * ({text} - 7 / N) - MAX({text}, -K)", {"N": 2}.get)
    assert folded == f"2.0 * ({text} - 3) - MAX({text}, -K)"
    value = fortran.evaluate(f"-({text})**2 / 4", lambda _name: fortran.Value("R8", 1.0))
    assert value == fortran.Value("R8", -((count - 2.0) ** 2) / 4.0)


@pytest.mark.parametrize("text", ["K + (", "K + )", "K, Y", "(K + Y))"])
def test_a_long_text_that_is_not_an_expression_is_refused(text: str) -> None:
    with pytest.raises(FortranError):
        fortran.evaluate(" + ".join(["K"] * 300) + f" + {text}", lambda _name: Value("R8", 1.0))


@pytest.mark.parametrize(
    ("factor", "expected"), [("*-K", 1.0), ("*-(K)", 1.0), ("*K**-2", 1.0), ("*K**(-N)", 1.0)]
)
def test_many_signs_in_one_term_are_read(factor: str, expected: float) -> None:
    text = "K" + factor * 300
    names = {"K": fortran.Value("R8", 1.0), "N": fortran.Value("I", 2)}
    assert fortran.evaluate(text, names.__getitem__) == fortran.Value("R8", expected)
    assert not fortran.truncating_literal_division(text)
    folded, _ = fortran.fold_integers(f"{text} + 7 / 2", {"N": 2}.get)
    assert folded.endswith(" + 3")


def test_a_term_of_too_many_factors_is_an_error() -> None:
    text = "K" + " * K" * 100000
    with pytest.raises(FortranError, match="factors"):
        fortran.evaluate(text, lambda _name: Value("R8", 1.0))
    assert fortran.fold_integers(text, {}.get) == (text, set())


def test_an_expression_over_several_lines_is_folded() -> None:
    assert fortran.fold_integers("K * 2.0\n   + 7 / 2", {}.get)[0] == "K * 2.0 + 3"


def test_a_negative_integer_keeps_its_sign_under_a_power() -> None:
    assert fortran.fold_integers("K * N**X", {"N": -3}.get) == ("K * (-3) ** X", {"N"})
