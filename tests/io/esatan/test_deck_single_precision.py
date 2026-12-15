"""A REAL literal of a .d formula counts in single precision; a data value of literals in double."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

TABS = 273.15


def _single(value: float) -> float:
    return float(np.float32(value))


_CONDUCTORS = (
    "$CONDUCTORS\n"
    "GL(1, 2) = K * 0.1;\n"  # a formula: 0.1 is single precision
    "GL(2, 3) = K * 0.1D0;\n"  # a D exponent: double precision
    "GL(1, 3) = 0.1 * 3.0;\n"  # literals only: computed in double precision
    "GR(1, 2) = 0.08;\n"  # a plain value: double precision
    "GR(2, 3) = K * L;\n"  # a local constant: double precision
    "GR(1, 3) = K * 1.0E-1 + 2;\n"  # an E exponent: single; an integer: exact
)
_DECK = (
    "$MODEL SP\n$LOCALS\n$REAL\nL = 0.1;\n$NODES\n"
    "D1 = 'a', T = 20.0, C = K * 0.4;\nD2 = 'b', T = 40.0, C = 0.4;\nB3 = 'c', T = TB + 0.1;\n"
    + _CONDUCTORS
    + "$CONSTANTS\n$REAL\nK = 2.0;\nTB = 10.0;\n$ENDMODEL SP\n"
)


def _read(tmp_path: Path, text: str) -> pc.ThermalModel:
    deck = tmp_path / "sp.d"
    deck.write_text(text, encoding="utf-8")
    tm = pc.ThermalModel("sp")
    ESATANReader(tm).parse_analysis_file(deck)
    return tm


@pytest.mark.parametrize("with_d_exponent", [True, False])
def test_literals_of_formulas_and_of_values(tmp_path: Path, with_d_exponent: bool) -> None:
    text = _DECK if with_d_exponent else _DECK.replace("GL(2, 3) = K * 0.1D0;\n", "")
    tm = _read(tmp_path, text)
    nodes, gl, gr = tm.tmm.nodes, tm.tmm.conductive_couplings, tm.tmm.radiative_couplings
    assert nodes.get_C(1) == pytest.approx(2.0 * _single(0.4), rel=1e-15)
    assert nodes.get_C(1) != pytest.approx(0.8, rel=1e-12)
    assert nodes.get_C(2) == 0.4
    assert nodes.get_T(3) == pytest.approx(10.0 + _single(0.1) + TABS, rel=1e-15)
    assert gl.get_coupling_value(1, 2) == pytest.approx(2.0 * _single(0.1), rel=1e-15)
    if with_d_exponent:
        assert gl.get_coupling_value(2, 3) == pytest.approx(0.2, rel=1e-15)
    assert gl.get_coupling_value(1, 3) == pytest.approx(0.1 * 3.0, rel=1e-15)
    assert gr.get_coupling_value(1, 2) == 0.08
    assert gr.get_coupling_value(2, 3) == pytest.approx(0.2, rel=1e-15)
    assert gr.get_coupling_value(1, 3) == pytest.approx(2.0 * _single(0.1) + 2.0, rel=1e-15)


def test_a_block_read_on_its_own(tmp_path: Path) -> None:
    tm = pc.ThermalModel("sp")
    reader = ESATANReader(tm)
    reader.parse_constants("$REAL\nK = 2.0;\n")
    reader.parse_nodes("D1, 20.0, 1.0;\nD2, 30.0, 1.0;\n")
    reader.parse_conductors("GL(1, 2) = K * 0.1;\nGR(1, 2) = K * 0.1D0;\n")
    reader._apply_pending_formulas()
    gl = tm.tmm.conductive_couplings.get_coupling_value(1, 2)
    assert gl == pytest.approx(2.0 * _single(0.1), rel=1e-15)
    assert tm.tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(0.2, rel=1e-15)
