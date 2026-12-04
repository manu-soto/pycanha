"""Array elements in the expressions of a ``.d`` file."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.esatan import arrays
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def reader() -> ESATANReader:
    return ESATANReader(pc.tmm.ThermalMathematicalModel("elements"))


def test_indices() -> None:
    parsed = arrays.parse_definition("A(2, 3) = 1, 2, 3, 4, 5, 6", "INTEGER")
    assert isinstance(parsed, arrays.DeckArray)
    assert parsed.element((1, 3)) == 5
    # One index addresses the storage, as for a whole array in Fortran.
    assert parsed.element((4,)) == 4
    with pytest.raises(arrays.ArrayDefinitionError, match=r"outside 1\.\.3"):
        parsed.element((1, 4))
    with pytest.raises(arrays.ArrayDefinitionError, match="3 indices for 2 dimensions"):
        parsed.element((1, 1, 1))
    beyond = arrays.parse_definition("KV(2) = 1.0, 2.0, 3.0", "REAL")
    assert isinstance(beyond, arrays.DeckArray)
    assert beyond.element((3,)) == 3.0


def test_elements_take_their_values(reader: ESATANReader) -> None:
    reader.parse_constants("$INTEGER\nN = 2;\n")
    reader.parse_arrays(
        "$REAL\nKVEC(3) = 1.5, -2.5, 3.5;\nCX(2, 3) = 0.0, 10.0, 1.0, 20.0, 2.0, 30.0;\n"
        "$INTEGER\nIDX(2) = 3, 1;\n"
    )
    reader.parse_nodes(
        "D1 = 'a', T = 20.0, QI = KVEC(N) * 2.0;\n"
        "D2 = 'b', T = 20.0, QI = CX(2, IDX(1)) + KVEC(IDX(2));\n"
    )
    nodes = reader._tmm.nodes
    assert nodes.get_qi(1) == pytest.approx(-5.0)
    assert nodes.get_qi(2) == pytest.approx(31.5)
    assert reader.diagnostics.codes() <= {"DECK_INTEGER_FOLDED"}


def test_integer_elements_divide_as_integers(tmp_path: Path) -> None:
    # ESATAN-TMS: IARR(3) / 2 * 1.0 is 2.0 with IARR(3) = 5; RARR(2) / 2 is 2.5.
    deck = tmp_path / "elements.d"
    deck.write_text(
        "$MODEL ELEMENTS\n$ARRAYS\n$INTEGER\nIARR(3) = 1, 3, 5;\n$REAL\nRARR(2) = 1.0, 5.0;\n"
        "$NODES\nD1 = 'a', T = 20.0, QI = IARR(3) / 2 * 1.0;\n"
        "D2 = 'b', T = 20.0, QI = RARR(2) / 2;\n"
        "$CONDUCTORS\nGL(1, 2) = IARR(2) / 2 * 0.5;\n$ENDMODEL ELEMENTS\n",
        encoding="utf-8",
    )
    tm = pc.ThermalModel("elements")
    diagnostics = ESATANReader(tm).parse_analysis_file(deck)
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(2.0)
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(2.5)
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(0.5)
    assert diagnostics.codes() == {"DECK_INTEGER_FOLDED"}


def test_unresolvable_elements_are_errors(reader: ESATANReader) -> None:
    reader.parse_arrays("$REAL\nKVEC(2) = 1.0;\n")
    reader.parse_nodes(
        "D1 = 'a', T = 20.0, QI = KVEC(5);\nD2 = 'b', T = 20.0, QI = KVEC(2);\n"
        "D3 = 'c', T = 20.0, QI = KVEC(1.5);\n"
    )
    assert reader.diagnostics.counts() == {"DECK_ARRAY_ELEMENT": 3}


def test_a_constant_may_read_an_element(reader: ESATANReader) -> None:
    reader.parse_arrays("$INTEGER\nIV(2) = 7, 9;\n")
    reader.parse_constants("$REAL\nHALF = IV(1) / 2;\n")
    assert reader._tmm.parameters.get_parameter("HALF") == pytest.approx(3.0)
