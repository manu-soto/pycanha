"""Fortran's functions and TIMEM in the expressions of an analysis file."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

_DECK = """$MODEL FUN
$NODES
D1 = 'a', T = {t}, C = 10.0, QI = {qi};
D2 = 'b', T = 30.0, C = 10.0;
B9 = 's', T = 0.0;
$CONDUCTORS
GL(1, 9) = {gl};
$CONSTANTS
$REAL
K = 4.0;
Y = 9.0;
{constant}
$INTEGER
N = 7;
$CONTROL
TIMEO = 5.0;
$ENDMODEL FUN
"""


def _read(
    tmp_path: Path, *, qi: str = "0.0", gl: str = "1.0", t: str = "20.0", constant: str = ""
) -> tuple[pc.tmm.ThermalMathematicalModel, DiagnosticCollector]:
    path = tmp_path / "functions.d"
    path.write_text(_DECK.format(qi=qi, gl=gl, t=t, constant=constant), encoding="utf-8")
    tm = pc.ThermalModel("functions")
    return tm.tmm, ESATANReader(tm).parse_analysis_file(path)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("SQRT(K)", 2.0),
        ("DSQRT(4.0D0)", 2.0),
        ("SQRT(T2)", math.sqrt(30.0)),
        ("EXP(-K)", math.exp(-4.0)),
        ("LOG(K)", math.log(4.0)),
        ("8.0 / LOG10(K * 25.0)", 4.0),
        ("SIN(K) + COS(K) * TANH(K)", math.sin(4.0) + math.cos(4.0) * math.tanh(4.0)),
        ("ATAN2(K, Y)", math.atan2(4.0, 9.0)),
        ("MAX(K, Y, 2.0) - MIN(K, Y)", 5.0),
        ("AMAX1(K, Y)", 9.0),
        ("ABS(-K)", 4.0),
        ("MAX(ABS(K - Y), SQRT(Y))", 5.0),
        ("MOD(Y * 1.5, K)", 1.5),
        ("MOD(-Y, K)", -1.0),
        ("DIM(K, Y) + DIM(Y, K)", 5.0),
        ("FLOAT(N) / 2", 3.5),
        ("N / FLOAT(2)", 3.5),
        # Integers stay integers.
        ("MOD(N, 4) * 1.0", 3.0),
        ("MAX(N, 2) / 2 * 1.0", 3.0),
    ],
)
def test_functions_of_a_node_expression(tmp_path: Path, expression: str, expected: float) -> None:
    tmm, diagnostics = _read(tmp_path, qi=expression)
    assert diagnostics.worst_severity() != Severity.ERROR
    assert tmm.nodes.get_qi(1) == pytest.approx(expected, rel=1e-7)


def test_functions_elsewhere_in_a_file(tmp_path: Path) -> None:
    tmm, diagnostics = _read(
        tmp_path, gl="MAX(Z, 0.5)", t="SQRT(Y) * INT(K * 1.7)", constant="Z = SQRT(Y) / 2.0;"
    )
    assert diagnostics.worst_severity() != Severity.ERROR
    assert tmm.conductive_couplings.get_coupling_value(1, 9) == pytest.approx(1.5)
    assert tmm.nodes.get_T(1) == pytest.approx(273.15 + 18.0)
    tmm.parameters.set_parameter("Z", 0.1)
    tmm.formulas.apply_formulas()
    assert tmm.conductive_couplings.get_coupling_value(1, 9) == pytest.approx(0.5)


def test_timem_is_the_models_time(tmp_path: Path) -> None:
    # 0.2 * t W on 10 J/K, held to nothing: T = 20 + 0.01 t^2, which the scheme gives exactly.
    path = tmp_path / "time.d"
    path.write_text(
        "$MODEL TIME\n$NODES\nD1 = 'a', T = 20.0, C = 10.0, QI = 0.2 * TIMEM;\n"
        "D2 = 'b', T = 20.0, C = 10.0;\n$CONDUCTORS\nGL(1, 2) = 0.0;\n$ENDMODEL TIME\n",
        encoding="utf-8",
    )
    tm = pc.ThermalModel("time")
    assert ESATANReader(tm).parse_analysis_file(path).worst_severity() != Severity.ERROR
    solver = pcc.solvers.transient.CrankNicolson(tm.tmm)
    solver.set_simulation_time(0.0, 100.0, 10.0, 100.0)
    solver.initialize()
    solver.solve()
    assert tm.tmm.nodes.get_T(1) == pytest.approx(293.15 + 100.0)
    assert tm.tmm.nodes.get_T(2) == pytest.approx(293.15)


@pytest.mark.parametrize(
    "expression",
    ["INT(K) * 1.0", "SIGN(K, Y)", "TIMEN * 2.0", "TIMEO * 2.0", "SQRT(K, Y)", "MAX(K)"],
)
def test_what_the_formulas_cannot_hold_is_an_error(tmp_path: Path, expression: str) -> None:
    _, diagnostics = _read(tmp_path, qi=expression)
    assert "DECK_FORMULA_NOT_BUILT" in diagnostics.codes()


def test_a_function_without_a_value_is_an_error(tmp_path: Path) -> None:
    _, diagnostics = _read(tmp_path, constant="Z = SQRT(K - Y);")
    assert "DECK_CONSTANT_NOT_READ" in diagnostics.codes()


def test_the_temperature_of_a_node_says_what_has_no_value(tmp_path: Path) -> None:
    _, diagnostics = _read(tmp_path, t="SQRT(K - Y)")
    (error,) = (item for item in diagnostics.items if item.severity == Severity.ERROR)
    assert "is not known" not in error.message


def test_a_function_and_its_arguments_on_two_lines(tmp_path: Path) -> None:
    tmm, diagnostics = _read(tmp_path, qi="2.0 * MAX\n (K, Y)")
    assert diagnostics.worst_severity() != Severity.ERROR
    assert tmm.nodes.get_qi(1) == pytest.approx(18.0)


@pytest.mark.parametrize(
    ("argument", "accepted"),
    [
        ("SQRT(400.0)", False),
        ("FLOAT(N)", False),
        ("REAL(T2)", False),
        ("MAX(N, 2)", False),
        ("SQRT(400.0D0)", True),
        ("DBLE(20.0)", True),
        ("SQRT(T2)", True),
        ("MAX(T2, 20.0)", True),
        ("ABS(-K)", True),
    ],
)
def test_the_type_a_function_passes_to_an_interpolation(
    tmp_path: Path, argument: str, *, accepted: bool
) -> None:
    table = "$ARRAYS\n$REAL\nTAB(2, 3) = 0.0, 1.0, 20.0, 2.0, 50.0, 3.0;\n$CONSTANTS\n$REAL\n"
    path = tmp_path / "passed.d"
    text = _DECK.format(qi=f"INTRP1({argument}, TAB, 1)", gl="1.0", t="20.0", constant="")
    path.write_text(text.replace("$CONSTANTS\n$REAL\n", table), encoding="utf-8")
    diagnostics = ESATANReader(pc.ThermalModel("passed")).parse_analysis_file(path)
    assert ("DECK_UNSUPPORTED_ARGUMENT" not in diagnostics.codes()) == accepted


def test_a_constant_or_an_array_called_as_a_function_is_an_error(tmp_path: Path) -> None:
    tmm, diagnostics = _read(tmp_path, constant="MAX = 3.0;\n$INTEGER\nDIM = 3;")
    assert "DECK_RESERVED_NAME" in diagnostics.codes()
    assert not tmm.parameters.contains("MAX")
    assert not tmm.parameters.contains("DIM")
    for block in ("$ARRAYS\n$REAL\nABS(3) = 1.0, 2.5, 3.0;", "$LOCALS\n$REAL\nMAX = 3.0;"):
        _, diagnostics = _read(tmp_path, constant=block)
        assert "DECK_RESERVED_NAME" in diagnostics.codes()
