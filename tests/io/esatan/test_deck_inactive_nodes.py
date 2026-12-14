"""Inactive (``X``) nodes of a ``.d`` file: kept aside with their conductors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

    Read = tuple[pc.ThermalModel, ESATANReader, DiagnosticCollector]

_DECK = (
    "$MODEL INACTIVE\n"
    "$CONSTANTS\n$REAL\nK = 2.0;\n"
    "$NODES\n"
    "D1 = 'a', T = 20.0, C = 10.0, QI = 1.0;\n"
    "D2 = 'b', T = 10.0, C = 5.0, QI = 0.5 * QI3;\n"
    "X3 = 'spare', T = 80.0, C = 100.0, QI = 50.0, A = 0.2;\n"
    "X4 = 'spare formula', T = 1.0, QI = K * 3.0;\n"
    "$CONDUCTORS\n"
    "GL(1, 2) = 0.8;\nGL(1, 3) = 2.0;\nGL(3, 2) = K * A3;\nGR(3, 1) = 0.5;\n"
    "GL(2, 1) = C3 * 0.01;\n"
    "$ENDMODEL INACTIVE\n"
)


@pytest.fixture
def read(tmp_path: Path) -> Read:
    deck = tmp_path / "inactive.d"
    deck.write_text(_DECK, encoding="utf-8")
    tm = pc.ThermalModel("inactive")
    reader = ESATANReader(tm)
    pc.log.clear_records()
    diagnostics = reader.parse_analysis_file(deck)
    return tm, reader, diagnostics


def test_inactive_nodes_are_outside_the_network(read: Read) -> None:
    tm, reader, _ = read
    assert tm.tmm.nodes.num_nodes == 2
    assert set(reader.inactive_nodes) == {3, 4}
    spare = reader.inactive_nodes[3]
    assert pytest.approx(100.0) == spare.C
    assert spare.qi == pytest.approx(50.0)
    assert spare.a == pytest.approx(0.2)


def test_their_conductors_are_kept_aside(read: Read) -> None:
    tm, reader, _ = read
    assert reader.inactive_conductors == [
        ("GL", 1, 3, 2.0),
        ("GL", 3, 2, "K * A3"),
        ("GR", 3, 1, 0.5),
    ]
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(0.8 + 1.0)
    # No pycanha-core warning about a node that does not exist.
    assert not [r for r in pc.log.records(50) if r.message.startswith("Node does not exist")]


def test_their_entities_are_read_as_fixed_values(read: Read) -> None:
    tm, _, _ = read
    # QI2 = 0.5 * QI3 and GL(2, 1) = C3 * 0.01 read the inactive node.
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(25.0)


def test_diagnostics(read: Read) -> None:
    _, _, diagnostics = read
    assert diagnostics.counts() == {
        "DECK_INACTIVE_NODE": 2,
        "DECK_INACTIVE_FORMULA": 1,
        "DECK_INACTIVE_CONDUCTOR": 3,
        "DECK_PARALLEL_CONDUCTORS": 1,
    }
    severities = {d.code: d.severity for d in diagnostics}
    assert severities["DECK_INACTIVE_NODE"] is Severity.INFO
    assert severities["DECK_INACTIVE_FORMULA"] is Severity.WARNING
