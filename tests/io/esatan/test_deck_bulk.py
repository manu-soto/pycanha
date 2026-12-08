"""Conductors added together keep what one-by-one addition gives."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

_DECK = (
    "$MODEL BULK\n$CONSTANTS\n$REAL\nK = 1.0;\n"
    "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 10.0, C = 1.0;\n"
    "D3 = 'c', T = 0.0, C = 1.0;\nX4 = 'off', T = 0.0;\nD5 = 'e', T = 0.0, C = 1.0;\n"
    "$CONDUCTORS\nGL(1, 2) = 0.5;\nGL(2, 1) = 0.25;\nGL(1, 3) = K * 2;\nGL(3, 1) = 0.1;\n"
    "GR(1, 2) = 0.3;\nGL(2, 3) = 1.0D-1;\nGL(3, 4) = 0.7;\nGL(3, 9) = 0.2;\n"
    "GL(2, 5) = 0.1;\nGL(5, 2) = 0.2;\nGL(2, 5) = 0.3;\n"
    "GL(1, 5) = -0.5;\nGL(5, 1) = 0.75;\nGL(3, 5) = -0.2;\nGL(5, 5) = 0.5 + 0.1;\n"
    "$INITIAL\n      QI1 = GL(1, 2, 2)\n      GL(1, 2, 2) = 0.5D0\n"
    "$ENDMODEL BULK\n"
)


def test_mixed_definitions(tmp_path: Path) -> None:
    deck = tmp_path / "bulk.d"
    deck.write_text(_DECK, encoding="utf-8")
    tm = pc.ThermalModel("bulk")
    reader = ESATANReader(tm)
    diagnostics = reader.parse_analysis_file(deck, apply_initial=True)
    gl = tm.tmm.conductive_couplings
    # Parallel numbers summed; a formula and a number on one pair, both kept.
    assert gl.get_coupling_value(1, 3) == pytest.approx(2.1)
    assert tm.tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(0.3)
    assert gl.get_coupling_value(2, 3) == pytest.approx(0.1)
    # Summed in file order, to the last bit (0.1 + (0.2 + 0.3) differs).
    assert gl.get_coupling_value(2, 5) == 0.1 + 0.2 + 0.3
    # $INITIAL read the second conductor of the pair, then set it: 0.5 + 0.5.
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(0.25)
    assert gl.get_coupling_value(1, 2) == pytest.approx(1.0)
    # An inactive node's conductor aside, an undefined node's refused.
    assert ("GL", 3, 4, 0.7) in reader.inactive_conductors
    # A negative conductor of a pair whose sum is not is kept; the model
    # refuses a negative pair and a pair of one node, in one record.
    assert gl.get_coupling_value(1, 5) == pytest.approx(0.25)
    assert diagnostics.counts()["DECK_COUPLINGS_REJECTED"] == 1
    counts = diagnostics.counts()
    assert counts["DECK_CONDUCTOR_UNKNOWN_NODE"] == 1
    assert counts["DECK_PARALLEL_CONDUCTORS"] == 1
