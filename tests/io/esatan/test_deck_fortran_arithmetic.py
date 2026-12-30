"""Arithmetic of a ``.d`` file's data blocks: Fortran's typing where ESATAN-TMS uses it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector


def _read(tmp_path: Path, body: str) -> tuple[pc.ThermalModel, DiagnosticCollector]:
    deck = tmp_path / "arith.d"
    deck.write_text(f"$MODEL ARITH\n{body}$ENDMODEL ARITH\n", encoding="utf-8")
    tm = pc.ThermalModel("arith")
    return tm, ESATANReader(tm).parse_analysis_file(deck)


def test_constants_follow_fortran_typing(tmp_path: Path) -> None:
    tm, diagnostics = _read(
        tmp_path,
        "$CONSTANTS\n$INTEGER\nNI = 5;\nNJ = NI / 2;\n"
        "$REAL\nHALF = NI / 2;\nREAL_HALF = NI / 2.0;\nLITERALS = 7 / 2;\nK = 3.0;\n"
        "MIXED = K * NI / 2;\n",
    )
    params = tm.tmm.parameters
    assert params.get_parameter("NJ") == 2
    assert params.get_parameter("HALF") == pytest.approx(2.0)
    assert params.get_parameter("REAL_HALF") == pytest.approx(2.5)
    # Literals only: the preprocessor's real arithmetic.
    assert params.get_parameter("LITERALS") == pytest.approx(3.5)
    # Left to right: (K * NI) is real, so the division is too.
    assert params.get_parameter("MIXED") == pytest.approx(7.5)
    assert not diagnostics.codes()


def test_integer_constants_are_folded_into_node_and_conductor_expressions(
    tmp_path: Path,
) -> None:
    tm, diagnostics = _read(
        tmp_path,
        "$CONSTANTS\n$INTEGER\nNI = 5;\n$REAL\nK = 3.0;\n"
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = NI / 2 * 1.0;\n"
        "D2 = 'b', T = 20.0, C = 1.0, QI = K * (NI / 2);\n"
        "$CONDUCTORS\nGL(1, 2) = NI / 4 * 1.0;\nGR(1, 2) = K / 2;\n",
    )
    nodes = tm.tmm.nodes
    assert nodes.get_qi(1) == pytest.approx(2.0)
    # A formula of K, with the integer part folded: it follows K.
    assert nodes.get_qi(2) == pytest.approx(6.0)
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.0)
    # A REAL constant divides as a real.
    assert tm.tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(1.5)
    # The GR draws the note on pycanha's Stefan-Boltzmann constant.
    assert diagnostics.codes() == {"DECK_INTEGER_FOLDED", "DECK_STEFAN"}
    folded = [d for d in diagnostics if d.code == "DECK_INTEGER_FOLDED"]
    assert {d.severity for d in folded} == {Severity.INFO}


def test_a_division_of_literals_beside_a_name_is_read_one_way(tmp_path: Path) -> None:
    # Not settled by an ESATAN-TMS run: read as compiled, in every block, and noted.
    tm, diagnostics = _read(
        tmp_path,
        "$CONSTANTS\n$REAL\nK1 = 1.0;\nKC = K1 + 1 / 2;\nKD = 1 / 2 * K1;\n"
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = K1 + 1 / 2;\n"
        "D2 = 'b', T = 20.0, C = 1.0, QI = 1 / 2 * 10.0;\n",
    )
    params = tm.tmm.parameters
    assert params.get_parameter("KC") == pytest.approx(1.0)
    assert params.get_parameter("KD") == pytest.approx(0.0)
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(1.0)
    # Literals only: the preprocessor's real arithmetic, settled.
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(5.0)
    assert diagnostics.counts() == {"DECK_LITERAL_INTEGER_DIVISION": 3}


def test_a_constant_may_run_over_lines(tmp_path: Path) -> None:
    tm, diagnostics = _read(tmp_path, "$CONSTANTS\n$REAL\nK1 = 2.0 *\n   3.0;\nK2 = K1\n* 2.0;\n")
    assert tm.tmm.parameters.get_parameter("K1") == pytest.approx(6.0)
    assert tm.tmm.parameters.get_parameter("K2") == pytest.approx(12.0)
    assert not diagnostics.codes()


def test_a_constant_that_cannot_be_computed_is_an_error(tmp_path: Path) -> None:
    tm, diagnostics = _read(
        tmp_path, "$CONSTANTS\n$INTEGER\nNI = 5;\n$REAL\nBAD = NI / 0;\nGOOD = 1.0;\n"
    )
    assert not tm.tmm.parameters.contains("BAD")
    assert tm.tmm.parameters.get_parameter("GOOD") == pytest.approx(1.0)
    assert diagnostics.codes() == {"DECK_CONSTANT_NOT_READ"}


def test_an_expression_over_lines_is_the_one_in_a_line(tmp_path: Path) -> None:
    tm, _ = _read(
        tmp_path,
        "$CONSTANTS\n$INTEGER\nNI = 7;\n$REAL\nK = 4.0;\n"
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = K +\n      7 / 2;\n"
        "D2 = 'b', T = 20.0, C = 1.0, QI = 1.0 +\n      7 / 2;\n"
        "$CONDUCTORS\nGL(1, 2) = K * 1.0\n      + NI / 2;\n",
    )
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(7.0)
    # Literals only: the preprocessor's real arithmetic.
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(4.5)
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(7.0)


def test_a_sum_of_thousands_of_terms_is_read(tmp_path: Path) -> None:
    total = "\n      + ".join(["K * 7 / 2"] * 2000)
    tm, diagnostics = _read(
        tmp_path,
        f"$CONSTANTS\n$REAL\nK = 2.0;\nZ = {total};\n"
        f"$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = {total};\n"
        f"D2 = 'b', T = 20.0, C = 1.0, QI = MAX({total} + 7 / 2, 1.0);\n",
    )
    assert diagnostics.worst_severity() != Severity.ERROR
    assert tm.tmm.parameters.get_parameter("Z") == pytest.approx(14000.0)
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(14000.0)
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(14003.0)
