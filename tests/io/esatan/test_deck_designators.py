"""Unit designators and ``TEMP =`` of a ``.d`` file, converted as ESATAN-TMS does."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import pycanha as pc
from pycanha.io.esatan.units import convert_designators, to_celsius
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector


def _read(
    tmp_path: Path, body: str, options: str = ""
) -> tuple[pc.ThermalModel, ESATANReader, DiagnosticCollector]:
    deck = tmp_path / "units.d"
    header = f"$MODEL UNITS{', ' + options if options else ''}\n"
    deck.write_text(f"{header}{body}$ENDMODEL UNITS\n", encoding="utf-8")
    tm = pc.ThermalModel("units")
    reader = ESATANReader(tm)
    return tm, reader, reader.parse_analysis_file(deck)


@pytest.fixture
def reader() -> ESATANReader:
    return ESATANReader(pc.tmm.ThermalMathematicalModel("units"))


class TestUnitDesignators:
    @pytest.mark.parametrize(
        ("literal", "kelvin"),
        [
            # Each value in kelvin, sign included.
            ("77.0[K]", 77.0),
            ("25.0[C]", 298.15),
            ("-10.0[C]", 263.15),
            ("-40.0[F]", 233.15),
            ("-100.0[F]", 199.81667),
            ("491.67[R]", 273.15),
            ("1.0D2[K]", 100.0),
        ],
    )
    def test_node_temperature(self, reader: ESATANReader, literal: str, kelvin: float) -> None:
        reader.parse_nodes(f"D1 = 'a', T = {literal}, C = 1.0;\n")
        assert reader._tmm.nodes.get_T(1) == pytest.approx(kelvin)
        assert not reader.diagnostics.codes()

    def test_constant_is_stored_in_the_model_unit(self, reader: ESATANReader) -> None:
        reader.parse_constants("$REAL\nTSET = 300.0[K];\n")
        assert reader._tmm.parameters.get_parameter("TSET") == pytest.approx(26.85)

    def test_conductor_value(self, tmp_path: Path) -> None:
        tm, _, _ = _read(
            tmp_path,
            "$NODES\nD1 = 'a', T = 20.0;\nD2 = 'b', T = 20.0;\n"
            "$CONDUCTORS\nGL(1, 2) = 0.01 * 300.0[K];\n",
        )
        assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(0.2685)

    def test_string_is_left_alone(self) -> None:
        assert convert_designators("D1 = 'TANK[K]', T = 1.0[K];") == (
            "D1 = 'TANK[K]', T = (-272.15);"
        )

    def test_negative_value_stays_one_operand(self) -> None:
        assert convert_designators("C = 2.0 * 3.0[K];") == "C = 2.0 * (-270.15);"

    def test_unknown_unit_is_an_error(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D1 = 'a', T = 1.0[X];\n")
        assert "DECK_DESIGNATOR_NOT_READ" in reader.diagnostics.codes()

    def test_array_x_and_y_values(self, reader: ESATANReader) -> None:
        reader.parse_arrays("$REAL\nCX(2, 3)[K, .] = 273.15, 1.0, 4@373.15;\n")
        table = reader.arrays["CX"]
        assert table[:, 0].tolist() == pytest.approx([0.0, 100.0, 100.0])
        assert table[:, 1].tolist() == pytest.approx([1.0, 373.15, 373.15])

    def test_array_y_values(self, reader: ESATANReader) -> None:
        reader.parse_arrays("$REAL\nCY(2, 2)[., F] = 0.0, 32.0, 1.0, 212.0;\n")
        assert reader.arrays["CY"][:, 1].tolist() == pytest.approx([0.0, 100.0])

    def test_a_lookup_table_of_temperatures_is_in_kelvin(self, reader: ESATANReader) -> None:
        reader.parse_arrays("$REAL\nCX(2, 2)[K, .] = 200.0, 1.0, 300.0, 2.0;\n")
        lookup = reader._tmm.thermal_data.tables.get_table("CX")
        assert np.asarray(lookup.x).tolist() == pytest.approx([200.0, 300.0])

    def test_array_designators_need_pairs(self, reader: ESATANReader) -> None:
        reader.parse_arrays("$REAL\nCZ(3, 2)[K, .] = 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;\n")
        assert "DECK_DESIGNATOR_NOT_READ" in reader.diagnostics.codes()

    def test_a_tabs_reset_after_a_designator_is_an_error(self, tmp_path: Path) -> None:
        # ESATAN-TMS refuses the file; with strict=False it is read.
        tm, _, diagnostics = _read(
            tmp_path,
            "$CONSTANTS\n$REAL\nTSINK = 250.0[K];\n$NODES\nB9 = 'sink', T = TSINK;\n"
            "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n",
        )
        assert "DECK_TABS_AFTER_DESIGNATOR" in diagnostics.codes()
        assert tm.tmm.nodes.get_T(9) == pytest.approx(-23.15)

    def test_a_designator_after_a_tabs_reset_converts_to_celsius(self, tmp_path: Path) -> None:
        # What ESATAN-TMS does: 300.0[K] is 26.85, read as 26.85 K in a kelvin model.
        tm, _, diagnostics = _read(
            tmp_path,
            "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n$NODES\nD1 = 'a', T = 300.0[K];\n"
            "D2 = 'b', T = 290.0[K];\n",
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(26.85)
        assert diagnostics.counts()["DECK_DESIGNATOR_WITH_TABS"] == 1
        assert "DECK_TABS_AFTER_DESIGNATOR" not in diagnostics.codes()

    def test_a_designator_in_the_title_or_an_operations_block_is_not_data(
        self, tmp_path: Path
    ) -> None:
        deck = tmp_path / "titled.d"
        deck.write_text(
            "$MODEL TITLED\n  all temperatures in [K]\n"
            "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n$NODES\nD1 = 'a', T = 300.0;\n"
            "$EXECUTION\n      X = 1.0\n$ENDMODEL TITLED\n",
            encoding="utf-8",
        )
        tm = pc.ThermalModel("titled")
        # A valid deck: strict reads it.
        diagnostics = ESATANReader(tm, strict=True).parse_analysis_file(deck)
        assert "DECK_TABS_AFTER_DESIGNATOR" not in diagnostics.codes()
        assert tm.tmm.nodes.get_T(1) == pytest.approx(300.0)

    def test_designators_with_stefan_reset_are_read(self, tmp_path: Path) -> None:
        tm, _, diagnostics = _read(
            tmp_path,
            "$CONSTANTS\n$CONTROL\nSTEFAN = 5.67E-8;\n$NODES\nD1 = 'a', T = 300.0[K];\n",
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(300.0)
        assert diagnostics.codes() == {"DECK_SOLVER_SETTINGS"}


class TestModelTemperatureUnit:
    @pytest.mark.parametrize(
        ("unit", "written", "kelvin"),
        [("K", "300.0", 300.0), ("F", "-40.0", 233.15), ("R", "540.0", 300.0), ("C", "20", 293.15)],
    )
    def test_literal_temperatures(
        self, tmp_path: Path, unit: str, written: str, kelvin: float
    ) -> None:
        tm, _, diagnostics = _read(
            tmp_path, f"$NODES\nD1 = 'a', T = {written}, C = 2.0;\n", f"TEMP = {unit}"
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(kelvin)
        assert tm.tmm.nodes.get_C(1) == pytest.approx(2.0)
        assert not diagnostics.codes()

    def test_a_designator_overrides_the_model_unit(self, tmp_path: Path) -> None:
        tm, _, _ = _read(tmp_path, "$NODES\nD1 = 'a', T = 20.0[C];\n", "TEMP = K")
        assert tm.tmm.nodes.get_T(1) == pytest.approx(293.15)

    def test_an_expression_is_read_in_the_model_unit(self, tmp_path: Path) -> None:
        tm, _, diagnostics = _read(
            tmp_path,
            "$CONSTANTS\n$REAL\nTB = 20.0;\n$NODES\nB1 = 'a', T = TB;\n",
            "TEMP = K",
        )
        assert tm.tmm.nodes.get_T(1) == pytest.approx(293.15)
        assert diagnostics.codes() == {"DECK_TEMP_OPTION_EXPRESSION"}

    def test_other_options_are_still_reported(self, tmp_path: Path) -> None:
        _, _, diagnostics = _read(tmp_path, "$NODES\nD1 = 'a', T = 20.0;\n", "TEMP = K, NOSUCH")
        assert diagnostics.codes() == {"DECK_MODEL_OPTION"}

    def test_unknown_unit_is_an_error(self, tmp_path: Path) -> None:
        tm, _, diagnostics = _read(tmp_path, "$NODES\nD1 = 'a', T = 20.0;\n", "TEMP = X")
        assert diagnostics.codes() == {"DECK_TEMP_UNIT"}
        assert tm.tmm.nodes.get_T(1) == pytest.approx(293.15)


def test_to_celsius() -> None:
    assert to_celsius(0.0, "K") == pytest.approx(-273.15)
    assert to_celsius(212.0, "F") == pytest.approx(100.0)
    assert to_celsius(491.67, "r") == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="unknown temperature unit"):
        to_celsius(1.0, "X")
