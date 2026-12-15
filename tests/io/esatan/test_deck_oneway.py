"""One-way (GF) conductors of a ``.d`` file become the model's one-way couplings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

_NODES = (
    "$NODES\nB1 = 'up', T = 100.0;\nD2 = 'down', T = 20.0, C = 1.0;\n"
    "D3 = 'other', T = 0.0, C = 1.0;\nX4 = 'off', T = 0.0;\n"
)


def _read(tmp_path: Path, body: str) -> tuple[pc.ThermalModel, ESATANReader, dict[str, int]]:
    deck = tmp_path / "oneway.d"
    deck.write_text(f"$MODEL ONEWAY\n{body}$ENDMODEL ONEWAY\n", encoding="utf-8")
    tm = pc.ThermalModel("oneway")
    reader = ESATANReader(tm)
    return tm, reader, reader.parse_analysis_file(deck).counts()


def test_the_order_of_the_nodes_is_kept(tmp_path: Path) -> None:
    tm, _reader, counts = _read(
        tmp_path, _NODES + "$CONDUCTORS\nGF(1, 2) = 0.8;\nGF(2, 3) = 0.6;\nGF(3, 2) = 0.2;\n"
    )
    gf = tm.tmm.one_way_couplings
    assert gf.get_coupling_value(1, 2) == pytest.approx(0.8)
    assert not gf.coupling_exists(2, 1)
    # Both directions given: two couplings, not one.
    assert gf.get_coupling_value(2, 3) == pytest.approx(0.6)
    assert gf.get_coupling_value(3, 2) == pytest.approx(0.2)
    assert gf.num_couplings == 3
    assert "DECK_PARALLEL_CONDUCTORS" not in counts


def test_it_carries_heat_into_the_downstream_node_only(tmp_path: Path) -> None:
    tm, _reader, _counts = _read(tmp_path, _NODES + "$CONDUCTORS\nGF(1, 2) = 0.5;\n")
    # G (T_up - T_down), with the temperatures in kelvin or Celsius alike.
    assert tm.tmm.flow_one_way(1, 2) == pytest.approx(0.5 * (100.0 - 20.0))


def test_parallel_ones_are_added_and_a_gl_stays_apart(tmp_path: Path) -> None:
    tm, _reader, counts = _read(
        tmp_path, _NODES + "$CONDUCTORS\nGF(1, 2) = 0.5;\nGL(1, 2) = 0.1;\nGF(1, 2) = 0.25;\n"
    )
    assert tm.tmm.one_way_couplings.get_coupling_value(1, 2) == pytest.approx(0.75)
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(0.1)
    assert counts["DECK_PARALLEL_CONDUCTORS"] == 1


def test_an_expression_becomes_a_formula_of_the_coupling(tmp_path: Path) -> None:
    tm, _reader, _counts = _read(
        tmp_path,
        "$CONSTANTS\n$REAL\nMDOT = 0.002;\nCPF = 900.0;\n"
        + _NODES
        + "$CONDUCTORS\nGF(1, 2) = MDOT * CPF;\nGF(1, 2) = 0.2;\n",
    )
    assert tm.tmm.one_way_couplings.get_coupling_value(1, 2) == pytest.approx(2.0)
    assert len(list(tm.tmm.formulas.formulas)) == 1
    tm.tmm.parameters.set_parameter("MDOT", 0.004)
    tm.tmm.formulas.apply_formulas()
    assert tm.tmm.one_way_couplings.get_coupling_value(1, 2) == pytest.approx(3.8)


def test_inactive_and_undefined_nodes(tmp_path: Path) -> None:
    tm, reader, counts = _read(
        tmp_path, _NODES + "$CONDUCTORS\nGF(2, 4) = 0.3;\nGF(9, 2) = 0.3;\nGF(1, 2) = 0.1;\n"
    )
    assert ("GF", 2, 4, 0.3) in reader.inactive_conductors
    assert counts["DECK_CONDUCTOR_UNKNOWN_NODE"] == 1
    assert tm.tmm.one_way_couplings.num_couplings == 1


def test_left_out_by_the_caller(tmp_path: Path) -> None:
    tm = pc.ThermalModel("oneway")
    reader = ESATANReader(tm)
    reader.parse_nodes("D1, 20.0, 1.0;\nD2, 30.0, 1.0;\n")
    reader.parse_conductors("GF(1, 2) = 0.5;\nGL(1, 2) = 1.0;\n", conductor_type=("GL", "GR"))
    assert tm.tmm.one_way_couplings.num_couplings == 0
    assert reader.diagnostics.counts() == {"DECK_CONDUCTOR_TYPE_FILTER": 1}
