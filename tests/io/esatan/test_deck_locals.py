"""$LOCALS of a ``.d`` file: typed values, computed in order, replaced by value."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector


def _read(tmp_path: Path, body: str) -> tuple[pc.ThermalModel, ESATANReader, DiagnosticCollector]:
    deck = tmp_path / "locals.d"
    deck.write_text(f"$MODEL LOCS\n{body}$ENDMODEL LOCS\n", encoding="utf-8")
    tm = pc.ThermalModel("locs")
    reader = ESATANReader(tm)
    return tm, reader, reader.parse_analysis_file(deck)


@pytest.fixture
def reader() -> ESATANReader:
    return ESATANReader(pc.tmm.ThermalMathematicalModel("locs"))


def test_a_reference_is_replaced_by_the_value_not_the_text(tmp_path: Path) -> None:
    tm, reader, diagnostics = _read(
        tmp_path,
        "$LOCALS\n$REAL\nL = 1.0 + 2.0;\nNEG = -3.0;\n"
        "$CONSTANTS\n$CHARACTER\nS = 'L';\n"
        "$NODES\nD1 = 'L', T = 20.0, C = 1.0, QI = 2.0 * L;\n"
        "D2 = 'b', T = NEG, C = 1.0, QI = NEG ** 2;\n",
    )
    assert reader.locals == {"L": "3.0", "NEG": "-3.0"}
    nodes = tm.tmm.nodes
    assert nodes.get_qi(1) == pytest.approx(6.0)
    assert nodes.get_qi(2) == pytest.approx(9.0)
    assert nodes.get_T(2) == pytest.approx(273.15 - 3.0)
    # A character string is not a reference.
    assert tm.tmm.parameters.get_parameter("S") == "L"
    assert not diagnostics.codes()


def test_locals_are_computed_in_order_with_fortran_typing(reader: ESATANReader) -> None:
    out = reader.parse_locals(
        "$INTEGER\nI1 = 16;\nI2 = 19;\nSUM = (I1 + I2) / 2;\n"
        "$REAL\nA = 2.0;\nB = A * 3;\nC = B + A;\nREAL*R = 1.5D0;\n"
        "$CHARACTER\nNAME = 'PANEL';\nSAME = NAME;\n"
    )
    assert out["SUM"] == "17"
    assert out["B"] == "6.0"
    assert out["C"] == "8.0"
    assert out["R"] == "1.5"
    assert out["NAME"] == "'PANEL'"
    assert out["SAME"] == "'PANEL'"
    assert not reader.diagnostics.codes()


def test_the_exponent_of_a_number_is_no_local(tmp_path: Path) -> None:
    path = tmp_path / "exponent.d"
    path.write_text(
        "$MODEL EXPONENT\n$LOCALS\n$INTEGER\nE = 3;\nD2 = 4;\n$NODES\n"
        "D1 = 'a', T = 0.0, QI = 1.E+2, QS = 1.0E+2, QA = 2.D2, QE = E * 1.E1 + D2;\n"
        "$ENDMODEL EXPONENT\n",
        encoding="utf-8",
    )
    model = pc.ThermalModel("exponent")
    ESATANReader(model).parse_analysis_file(path)
    nodes = model.tmm.nodes
    found = [nodes.get_qi(1), nodes.get_qs(1), nodes.get_qa(1), nodes.get_qe(1)]
    assert found == [100.0, 100.0, 200.0, 34.0]


def test_an_untyped_local_takes_the_type_of_its_value(reader: ESATANReader) -> None:
    out = reader.parse_locals("N = 7 / 3 * 3;\nI = 6 / 3;\nX = 7.0 / 2;\nS = 'ON';\n")
    assert out == {"N": "7.0", "I": "2", "X": "3.5", "S": "'ON'"}


def test_literals_only_are_computed_in_real_arithmetic(reader: ESATANReader) -> None:
    # As in the data blocks: only an expression that reads a name is compiled.
    out = reader.parse_locals(
        "$REAL\nHALF = 7 / 2;\nTWO = 2.0 *\n  1.0;\n$INTEGER\nI1 = 7;\nIH = I1 / 2;\n"
    )
    assert out == {"HALF": "3.5", "TWO": "2.0", "I1": "7", "IH": "3"}
    assert not reader.diagnostics.codes()


def test_a_value_of_another_type_takes_the_declared_one(reader: ESATANReader) -> None:
    out = reader.parse_locals("$INTEGER\nN = 2.7;\n$REAL\nX = 2;\n")
    assert out == {"N": "2", "X": "2.0"}
    assert reader.diagnostics.counts() == {"DECK_LOCAL_TYPE_MISMATCH": 2}


def test_an_integer_local_stands_for_a_node_number(tmp_path: Path) -> None:
    tm, _reader, diagnostics = _read(
        tmp_path,
        "$LOCALS\n$INTEGER\nN1 = 1;\nN2 = N1 + 1;\n"
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 20.0, C = 1.0;\n"
        "$CONDUCTORS\nGL(N1, N2) = 0.5;\n",
    )
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(0.5)
    assert not diagnostics.codes()


def test_a_local_that_cannot_be_computed_is_an_error(reader: ESATANReader) -> None:
    out = reader.parse_locals("$REAL\nBAD = LATER + 1.0;\nLATER = 1.0;\nGOOD = LATER;\n")
    assert out == {"LATER": "1.0", "GOOD": "1.0"}
    assert reader.diagnostics.codes() == {"DECK_LOCAL_NOT_READ"}


def test_expression_values_given_by_the_caller_keep_their_meaning(
    reader: ESATANReader,
) -> None:
    reader.parse_constants("$REAL\nK = 2 * X;\nY = X;\n", subs={"X": "1.0 + 2.0"})
    params = reader._tmm.parameters
    assert params.get_parameter("K") == pytest.approx(6.0)
    assert params.get_parameter("Y") == pytest.approx(3.0)
