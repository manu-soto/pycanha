"""What the model cannot hold is dropped with a coded diagnostic, never silently."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def reader() -> ESATANReader:
    reader = ESATANReader(pc.tmm.ThermalMathematicalModel("dropped"))
    reader.parse_nodes("D1, 20.0, 1.0;\nD2, 30.0, 1.0;\nD3, 40.0, 1.0;\n")
    return reader


def _severities(reader: ESATANReader) -> dict[str, Severity]:
    return {d.code: d.severity for d in reader.diagnostics}


class TestConductorKinds:
    @pytest.mark.parametrize(
        ("definition", "code", "severity"),
        [
            ("GV(1, 2) = 0.2;", "DECK_GV_NO_VFAC", Severity.INFO),
            ("GF(SUB:1, 2) = 0.5;", "DECK_CONDUCTOR_NOT_READ", Severity.ERROR),
            ("M(1, 2) = 0.01;", "DECK_FLUID_CONDUCTOR", Severity.ERROR),
            ("GP(1, 2) = 4.0;", "DECK_FLUID_CONDUCTOR", Severity.ERROR),
            ("GL(SUB:1, 2) = 0.5;", "DECK_CONDUCTOR_NOT_READ", Severity.ERROR),
            ("GX(1, 2) = 0.5;", "DECK_CONDUCTOR_NOT_READ", Severity.ERROR),
        ],
    )
    def test_one_diagnostic_and_no_coupling(
        self, reader: ESATANReader, definition: str, code: str, severity: Severity
    ) -> None:
        reader.parse_conductors(definition + "\nGL(2, 3) = 1.0;\n")
        assert _severities(reader) == {code: severity}
        tmm = reader._tmm
        assert tmm.conductive_couplings.get_coupling_value(1, 2) == 0.0
        assert tmm.radiative_couplings.get_coupling_value(1, 2) == 0.0
        assert tmm.conductive_couplings.get_coupling_value(2, 3) == pytest.approx(1.0)

    def test_gv_is_an_error_when_vfac_is_called(self, tmp_path: Path) -> None:
        deck = tmp_path / "gv.d"
        deck.write_text(
            "$MODEL GV\n$NODES\nD1, 20.0, 1.0;\nD2, 30.0, 1.0;\n$CONDUCTORS\nGV(1, 2) = 0.2;\n"
            "$INITIAL\nC     CALL VFAC is in a comment here\n      CALL VFAC\n$ENDMODEL GV\n",
            encoding="utf-8",
        )
        diagnostics = ESATANReader(pc.ThermalModel("gv")).parse_analysis_file(deck)
        assert "DECK_GV_CONDUCTOR" in diagnostics.codes()
        assert "DECK_GV_NO_VFAC" not in diagnostics.codes()

    def test_each_conductor_is_counted(self, reader: ESATANReader) -> None:
        reader.parse_conductors("M(1, 2) = 0.1;\nGP(2, 3) = 0.1;\nM(1, 3) = 0.1;\n")
        assert reader.diagnostics.counts() == {"DECK_FLUID_CONDUCTOR": 3}

    def test_a_kind_left_out_by_the_caller_is_info(self, reader: ESATANReader) -> None:
        reader.parse_conductors("GL(1, 2) = 1.0;\nGR(1, 2) = 0.5;\n", conductor_type="GL")
        assert _severities(reader) == {"DECK_CONDUCTOR_TYPE_FILTER": Severity.INFO}

    def test_gl_and_gr_draw_no_diagnostic(self, reader: ESATANReader) -> None:
        reader.parse_conductors("GL(1, 2) = 1.0;\nGR(1, 2) = 0.5;\n")
        assert not reader.diagnostics.codes()


class TestNodes:
    def test_fluid_node_and_its_conductors(self, reader: ESATANReader) -> None:
        pc.log.clear_records()
        reader.parse_nodes(
            "F5 = 'pipe', A = 0.1, FD = 0.01, FL = 1.0, P = 1.0E5, T = 20.0;\n"
            "H6 = 'mix', FD = 0.01, FL = 1.0, P = 1.0E5, T = 20.0;\n"
        )
        reader.parse_conductors("GL(1, 5) = 2.0;\nGL(1, 2) = 1.0;\n")
        assert reader.diagnostics.counts() == {"DECK_FLUID_NODE": 3}
        assert not reader._tmm.nodes.is_node(5)
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.0)
        # No pycanha-core warning about a node that does not exist.
        assert not [r for r in pc.log.records(50) if r.level is pc.LogLevel.WARN]

    def test_incident_fluxes_are_a_warning(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D7 = 'p', T = 1.0, QAI = 2.0, QSI = 3.0;\nD8, 1.0, QEI = 0.5;\n")
        assert reader.diagnostics.counts() == {"DECK_INCIDENT_FLUX": 3}
        assert _severities(reader) == {"DECK_INCIDENT_FLUX": Severity.WARNING}
        assert reader._tmm.nodes.is_node(7)

    def test_unknown_entity_is_an_error(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D7 = 'p', T = 1.0, CAP = 2.0;\n")
        assert _severities(reader) == {"DECK_UNKNOWN_ENTITY": Severity.ERROR}

    def test_undefined_value(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D7 = 'p', T = 1.0, C = 2.0, ALP = U, EPS = u, QI = U;\n")
        assert reader.diagnostics.counts() == {"DECK_UNDEFINED_VALUE": 3}
        # Only QI enters the solution: the optical entities get an info record.
        severities = sorted(str(d.severity) for d in reader.diagnostics)
        assert severities == ["info", "info", "warning"]
        assert reader._tmm.nodes.get_C(7) == pytest.approx(2.0)
        assert not list(reader._tmm.formulas.formulas)
