"""$ALIAS of a ``.d`` file: names for node numbers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def reader_with_alias() -> ESATANReader:
    reader = ESATANReader(pc.tmm.ThermalMathematicalModel("alias"))
    reader.parse_alias("probe = D2;\n")
    return reader


def test_conductor_pairs_and_entity_references(tmp_path: Path) -> None:
    deck = tmp_path / "alias.d"
    deck.write_text(
        "$MODEL ALIASED\n"
        "$NODES\nD1 = 'LINK:probe', T = 20.0, C = 1.0, QI = 2.0 * C:probe;\n"
        "D2 = 'b', T = 30.0, C = 4.0;\nD3 = 'c', T = 40.0;\n"
        "$ALIAS\nprobe = D2; # the sensor\n  other_end=D3;\n"
        "$CONDUCTORS\nGL(1, probe) = 1.5;\nGL(probe, other_end) = GL(1, probe) * 2.0;\n"
        "GR(other_end, 1) = 0.1;\n$ENDMODEL ALIASED\n",
        encoding="utf-8",
    )
    tm = pc.ThermalModel("alias")
    reader = ESATANReader(tm)
    diagnostics = reader.parse_analysis_file(deck)
    assert reader.aliases == {"probe": 2, "other_end": 3}
    gl = tm.tmm.conductive_couplings
    assert gl.get_coupling_value(1, 2) == pytest.approx(1.5)
    assert gl.get_coupling_value(2, 3) == pytest.approx(3.0)
    assert tm.tmm.radiative_couplings.get_coupling_value(1, 3) == pytest.approx(0.1)
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(8.0)
    assert diagnostics.codes() == {"DECK_STEFAN"}


def test_aliases_are_case_sensitive(reader_with_alias: ESATANReader) -> None:
    assert reader_with_alias._resolve_aliases("GL(1, Probe) = T:probe;") == "GL(1, Probe) = T2;"


def test_label_is_left_alone(reader_with_alias: ESATANReader) -> None:
    text = "D1 = 'T:probe', QI = T:probe;"
    assert reader_with_alias._resolve_aliases(text) == "D1 = 'T:probe', QI = T2;"


def test_unreadable_alias_is_an_error() -> None:
    reader = ESATANReader(pc.tmm.ThermalMathematicalModel("alias"))
    assert reader.parse_alias("good = D4;\nbad = 7;\n") == {"good": 4}
    assert reader.diagnostics.codes() == {"DECK_ALIAS_NOT_READ"}


def test_alias_before_nodes_is_an_error(tmp_path: Path) -> None:
    deck = tmp_path / "order.d"
    deck.write_text(
        "$MODEL ORDER\n$ALIAS\nP = D1;\n$NODES\nD1 = 'a', T = 1.0;\n$ENDMODEL ORDER\n",
        encoding="utf-8",
    )
    diagnostics = ESATANReader(pc.ThermalModel("o")).parse_analysis_file(deck)
    assert diagnostics.codes() == {"DECK_BLOCK_ORDER"}
