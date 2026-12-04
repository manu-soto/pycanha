"""Definitions ESATAN-TMS refuses, or that a model cannot hold twice, are reported."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path


def _read(tmp_path: Path, body: str) -> tuple[pc.ThermalModel, dict[str, int]]:
    deck = tmp_path / "refused.d"
    deck.write_text(f"$MODEL REFUSED\n{body}$ENDMODEL REFUSED\n", encoding="utf-8")
    tm = pc.ThermalModel("refused")
    return tm, ESATANReader(tm).parse_analysis_file(deck).counts()


def test_a_node_defined_twice_keeps_the_first(tmp_path: Path) -> None:
    tm, counts = _read(
        tmp_path,
        "$NODES\nD1 = 'first', T = 20.0, C = 1.0;\nD1 = 'second', T = 50.0, C = 9.0;\n"
        "X2 = 'off', T = 0.0;\nD2 = 'on', T = 0.0;\n",
    )
    assert tm.tmm.nodes.get_C(1) == pytest.approx(1.0)
    assert not tm.tmm.nodes.is_node(2)
    assert counts["DECK_REPEATED_NODE"] == 2


def test_a_conductor_to_an_undefined_node_is_dropped(tmp_path: Path) -> None:
    tm, counts = _read(
        tmp_path,
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 20.0, C = 1.0;\n"
        "$CONDUCTORS\nGL(1, 2) = 0.5;\nGL(1, 7) = 0.5;\n",
    )
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(0.5)
    assert counts == {"DECK_CONDUCTOR_UNKNOWN_NODE": 1}


def test_the_documented_block_by_block_example_reads_its_conductor() -> None:
    tm = pc.ThermalModel("example")
    reader = ESATANReader(tm)
    reader.parse_constants("$CONSTANTS\n$REAL\n  k = 0.5;\n")
    reader.parse_nodes("D1 = 'a', T = 20.0; D2 = 'b', T = 30.0;")
    reader.parse_conductors("GL(1,2) = k * 2;", conductor_type="GL")
    reader._apply_pending_formulas()
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.0)
    assert not reader.diagnostics.codes()


def test_a_constant_defined_twice_keeps_the_first(tmp_path: Path) -> None:
    tm, counts = _read(
        tmp_path,
        "$CONSTANTS\n$REAL\nK = 1.0;\n$CONSTANTS\n$REAL\nK = 2.0;\n"
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\n",
    )
    assert tm.parameters.get_parameter("K") == pytest.approx(1.0)
    assert counts == {"DECK_REPEATED_CONSTANT": 1}
