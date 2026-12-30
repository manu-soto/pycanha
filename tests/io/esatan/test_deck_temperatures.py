"""Temperatures of a ``.d`` file: written in the model's unit, stored in kelvin."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector


def _deck(tmp_path: Path, body: str, name: str = "temps") -> Path:
    deck = tmp_path / f"{name}.d"
    deck.write_text(f"$MODEL TEMPS\n{body}$ENDMODEL TEMPS\n", encoding="utf-8")
    return deck


def _read(tmp_path: Path, body: str) -> tuple[pc.ThermalModel, ESATANReader, DiagnosticCollector]:
    tm = pc.ThermalModel("temps")
    reader = ESATANReader(tm)
    return tm, reader, reader.parse_analysis_file(_deck(tmp_path, body))


@pytest.fixture
def reader() -> ESATANReader:
    return ESATANReader(pc.tmm.ThermalMathematicalModel("temps"))


class TestStoredInKelvin:
    def test_default_unit_is_celsius(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D1 = 'a', T = 20.0, C = 1.0;\nB2 = 'b', T = -273.15;\n")
        nodes = reader._tmm.nodes
        assert nodes.get_T(1) == pytest.approx(293.15)
        assert nodes.get_T(2) == pytest.approx(0.0, abs=1e-12)
        assert reader.tabs == pytest.approx(273.15)

    def test_tabs_zero_means_kelvin(self, tmp_path: Path) -> None:
        tm, reader, diagnostics = _read(
            tmp_path, "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n$NODES\nD1 = 'a', T = 300.0;\n"
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(300.0)
        assert reader.tabs == 0.0
        assert diagnostics.codes() == {"DECK_TABS"}

    def test_another_tabs_is_added(self, tmp_path: Path) -> None:
        tm, _, diagnostics = _read(
            tmp_path, "$CONSTANTS\n$CONTROL\nTABS = 273.0;\n$NODES\nD1 = 'a', T = 20.0;\n"
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(293.0)
        assert diagnostics.codes() == {"DECK_TABS"}

    def test_tabs_of_a_later_constants_block_applies(self, tmp_path: Path) -> None:
        tm, reader, _ = _read(
            tmp_path,
            "$CONSTANTS\n$REAL\nK1 = 1.0;\n$NODES\nD1 = 'a', T = 300.0;\n"
            "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n",
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(300.0)
        assert reader.tabs == 0.0

    def test_the_first_tabs_counts(self, tmp_path: Path) -> None:
        tm, reader, _ = _read(
            tmp_path,
            "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n$NODES\nD1 = 'a', T = 300.0;\n"
            "$CONSTANTS\n$CONTROL\nTABS = 273.15;\n",
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(300.0)
        assert reader.tabs == 0.0
        assert tm.parameters.get_parameter("TABS") == 0.0

    def test_a_reused_reader_starts_from_the_default_tabs(self, tmp_path: Path) -> None:
        tm = pc.ThermalModel("reused")
        reader = ESATANReader(tm)
        reader.parse_analysis_file(_deck(tmp_path, "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n", "a"))
        reader.parse_analysis_file(_deck(tmp_path, "$NODES\nD1 = 'a', T = 20.0;\n", "b"))
        assert reader.tabs == pytest.approx(273.15)
        assert tm.tmm.nodes.get_T(1) == pytest.approx(293.15)

    def test_a_boundary_temperature_formula_is_offset(self, tmp_path: Path) -> None:
        tm, _, _ = _read(
            tmp_path,
            "$CONSTANTS\n$REAL\nTB = 25.0;\n$NODES\nD1 = 'a', T = 20.0;\nB2 = 'b', T = TB;\n",
        )
        assert tm.tmm.nodes.get_T(2) == pytest.approx(298.15)
        assert len(list(tm.tmm.formulas.formulas)) == 1

    def test_a_diffusion_node_temperature_expression_is_an_initial_value(
        self, tmp_path: Path
    ) -> None:
        # ESATAN-TMS solves the node from that value: no formula holds it.
        tm, _, diagnostics = _read(
            tmp_path,
            "$CONSTANTS\n$REAL\nTFIX = 50.0;\n"
            "$NODES\nD1 = 'a', T = TFIX + 0.5 * T2, C = 1.0;\nB2 = 'b', T = 10.0;\n"
            "X3 = 'c', T = TFIX;\n",
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(328.15)
        assert not list(tm.tmm.formulas.formulas)
        assert diagnostics.counts() == {"DECK_INACTIVE_NODE": 1}

    def test_an_initial_value_that_cannot_be_computed_is_an_error(self, tmp_path: Path) -> None:
        _, _, diagnostics = _read(
            tmp_path, "$NODES\nD1 = 'a', T = NOT_DEFINED * 2.0;\nD2 = 'b', T = T9;\n"
        )
        assert diagnostics.counts() == {"DECK_FORMULA_NOT_BUILT": 2}

    def test_expressions_read_temperatures_in_the_model_unit(self, tmp_path: Path) -> None:
        tm, _, _ = _read(
            tmp_path,
            "$NODES\nD1 = 'a', T = 20.0, QI = 0.1 * T2;\nB2 = 'b', T = 25.0;\n"
            "$CONDUCTORS\nGL(1, 2) = 1.0 + 0.01 * T2;\nGL(2, 1) = 0.5;\n",
        )
        assert tm.tmm.nodes.get_qi(1) == pytest.approx(2.5)
        # The symbolic conductor and the numeric one in parallel.
        assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.75)

    def test_expressions_in_a_kelvin_model_are_untouched(self, tmp_path: Path) -> None:
        tm, _, _ = _read(
            tmp_path,
            "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n"
            "$NODES\nD1 = 'a', T = 300.0, QI = 0.01 * T2;\nB2 = 'b', T = 250.0;\n",
        )
        assert tm.tmm.nodes.get_qi(1) == pytest.approx(2.5)

    def test_only_node_temperatures_are_rewritten(self, reader: ESATANReader) -> None:
        assert reader._in_user_temperatures("T6 * 2 + XT7 + T8X + TB + T9**2") == (
            "(T6 - 273.15) * 2 + XT7 + T8X + TB + (T9 - 273.15)**2"
        )

    def test_an_operations_block_assigning_tabs_sets_the_scale(self, tmp_path: Path) -> None:
        # ESATAN-TMS solves with the TABS of the moment: 20.0 is 20 K there.
        tm, _, diagnostics = _read(
            tmp_path,
            "$NODES\nD1 = 'a', T = 20.0;\n$EXECUTION\nC     TABS = 1.0 is a comment\n"
            "      TABS = 0.0\n      CALL SOLVFM\n",
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(20.0)
        assert diagnostics.counts()["DECK_TABS"] == 1

    @pytest.mark.parametrize(
        "lines",
        [
            "      TABS = 273.0\n     &     + 0.15\n",
            "      TABS = 2\n     173.15\n",
            "      TABS = 273.0 # the first part\n\u0020    +     + 0.15\n",
            "      TABS = 270.0\n     1     + 3.0\n     2     + 0.15\n",
        ],
    )
    def test_a_tabs_written_over_several_lines(self, tmp_path: Path, lines: str) -> None:
        tm, reader, diagnostics = _read(tmp_path, f"$NODES\nD1 = 'a', T = 20.0;\n$INITIAL\n{lines}")
        assert reader.tabs == pytest.approx(273.15)
        assert tm.tmm.nodes.get_T(1) == pytest.approx(293.15)
        counted = [d.message for d in diagnostics if d.code == "DECK_OPERATIONS_NOT_APPLIED"]
        assert not counted or "1 statement" in counted[0]


class TestControlConstantsInExpressions:
    def test_tabs_and_stefan_have_their_defaults(self, tmp_path: Path) -> None:
        tm, _, diagnostics = _read(
            tmp_path,
            "$CONSTANTS\n$REAL\nTREF = TABS + 20.0;\n"
            "$NODES\nD1 = 'a', T = 20.0, QI = 1.0E-3 * (T1 + TABS);\n"
            "D2 = 'b', T = 20.0, QI = STEFAN * 1.0E8;\n",
        )
        params = tm.parameters
        assert params.get_parameter("TREF") == pytest.approx(293.15)
        assert tm.tmm.nodes.get_qi(1) == pytest.approx(0.29315)
        assert tm.tmm.nodes.get_qi(2) == pytest.approx(5.6686)
        assert params.get_parameter("STEFAN") == pytest.approx(5.6686e-8)
        assert not diagnostics.codes()

    def test_a_tabs_the_file_sets_is_used(self, tmp_path: Path) -> None:
        tm, _, _ = _read(
            tmp_path,
            "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n$NODES\nD1 = 'a', T = 300.0, QI = TABS + 1.0;\n",
        )
        assert tm.tmm.nodes.get_qi(1) == pytest.approx(1.0)
