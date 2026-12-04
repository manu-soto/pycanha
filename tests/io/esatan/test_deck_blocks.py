"""Blocks of a ``.d`` file: repeated ones, unknown keywords, block order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

_NODES = "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 30.0, C = 1.0;\n"


def _read(
    tmp_path: Path, body: str, *, strict: bool = False
) -> tuple[pc.ThermalModel, ESATANReader, DiagnosticCollector]:
    deck = tmp_path / "blocks.d"
    deck.write_text(f"$MODEL BLOCKS\n{body}$ENDMODEL BLOCKS\n", encoding="utf-8")
    tm = pc.ThermalModel("blocks")
    reader = ESATANReader(tm, strict=strict)
    return tm, reader, reader.parse_analysis_file(deck)


class TestRepeatedBlocks:
    def test_constants_and_arrays_blocks_are_all_read(self, tmp_path: Path) -> None:
        tm, reader, diagnostics = _read(
            tmp_path,
            "$CONSTANTS\n$INTEGER\nN1 = 2;\n$CHARACTER\nS1 = 'X';\n"
            + _NODES
            + "$CONSTANTS\nK1 = 0.5;\n$CONSTANTS\n$INTEGER\nN2 = N1 * 3;\n"
            "$ARRAYS\n$REAL\nCA(2, 2) = 0.0, 1.0, 1.0, 2.0;\n"
            "$ARRAYS\n$REAL\nCB(2, 2) = 0.0, 3.0, 1.0, 4.0;\n",
        )
        params = tm.tmm.parameters
        assert params.get_parameter("S1") == "X"
        # Read as REAL: the second block does not inherit $CHARACTER.
        assert params.get_parameter("K1") == pytest.approx(0.5)
        assert params.get_parameter("N2") == 6
        assert set(reader.arrays) == {"CA", "CB"}
        assert not diagnostics.codes()

    @pytest.mark.parametrize("block", ["$LOCALS", "$NODES", "$CONDUCTORS", "$EVENTS"])
    def test_a_second_single_block_is_an_error(self, tmp_path: Path, block: str) -> None:
        _, _, diagnostics = _read(tmp_path, f"{block}\n{_NODES}{block}\n")
        assert diagnostics.counts()["DECK_REPEATED_BLOCK"] >= 1
        with pytest.raises(EsatanParseError, match="DECK_REPEATED_BLOCK"):
            _read(tmp_path, f"{block}\n{_NODES}{block}\n", strict=True)

    def test_the_last_single_block_is_read(self, tmp_path: Path) -> None:
        # As the reader did before; ESATAN-TMS refuses the file.
        tm, _, _ = _read(tmp_path, _NODES + "$NODES\nD3 = 'c', T = 1.0;\n")
        assert tm.tmm.nodes.num_nodes == 1

    def test_operations_blocks_are_joined(self, tmp_path: Path) -> None:
        _, reader, diagnostics = _read(
            tmp_path,
            _NODES + "$VARIABLES1\n      QI1 = 1.0\n$EXECUTION\n      CALL SOLVFM\n"
            "$VARIABLES1\n      QI2 = 2.0\n",
        )
        assert reader.block_texts["$VARIABLES1"].split() == ["QI1", "=", "1.0", "QI2", "=", "2.0"]
        assert "DECK_OPERATIONS_JOINED" in diagnostics.codes()

    def test_execution_line_options(self, tmp_path: Path) -> None:
        _, reader, diagnostics = _read(
            tmp_path, _NODES + "$EXECUTION, DYSTOR = 50000\nC only a comment\n"
        )
        assert diagnostics.codes() == {"DECK_EXECUTION_OPTION"}
        assert "DYSTOR" not in reader.block_texts["$EXECUTION"]


class TestKeywords:
    @pytest.mark.parametrize(
        ("keyword", "code", "severity"),
        [
            ("$NODE", "DECK_UNKNOWN_KEYWORD", Severity.ERROR),
            ("$FLUID", "DECK_FOREIGN_KEYWORD", Severity.ERROR),
            ("$USER_LIBRARY", "DECK_FOREIGN_KEYWORD", Severity.ERROR),
            ("$PARAMETERS", "DECK_OBSOLETE_BLOCK", Severity.WARNING),
        ],
    )
    def test_its_text_is_skipped(
        self, tmp_path: Path, keyword: str, code: str, severity: Severity
    ) -> None:
        tm, _, diagnostics = _read(tmp_path, f"{_NODES}{keyword}\nD9 = 'lost', T = 1.0;\n")
        assert {d.code: d.severity for d in diagnostics} == {code: severity}
        # Not read as part of $NODES.
        assert tm.tmm.nodes.num_nodes == 2

    def test_commented_keywords_are_not_keywords(self, tmp_path: Path) -> None:
        tm, _, diagnostics = _read(
            tmp_path, _NODES + "# $NOSUCH\n$EXECUTION\nC     $NOSUCH\n      CALL SOLVFM # $X\n"
        )
        assert tm.tmm.nodes.num_nodes == 2
        assert "DECK_UNKNOWN_KEYWORD" not in diagnostics.codes()

    def test_keywords_in_lower_case(self, tmp_path: Path) -> None:
        tm, _, _ = _read(tmp_path, "$nodes\nD1 = 'a', T = 1.0;\n")
        assert tm.tmm.nodes.num_nodes == 1

    def test_sections_are_not_blocks(self, tmp_path: Path) -> None:
        _, reader, diagnostics = _read(
            tmp_path,
            _NODES + "$CONSTANTS\n$CONTROL\nRELXCA = 0.01;\n$EVENTS\n$TIMESTEP\nE1 = 1.0;\n"
            "$OUTPUT\nE2 = 2.0;\n",
        )
        assert "$OUTPUT" in reader.block_texts["$EVENTS"]
        assert "DECK_UNKNOWN_KEYWORD" not in diagnostics.codes()

    def test_one_line_functions_are_reported_and_removed(self, tmp_path: Path) -> None:
        tm, _, diagnostics = _read(
            tmp_path,
            "$CONSTANTS\nK = 2.0;\nDOUBLE PRECISION*FUNCTION*TWICE(X) = 2.0 * X;\n"
            "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nFUNCTION*HALF(X) = X / 2.0;\n"
            "D2 = 'b', T = 30.0, C = 1.0;\n",
        )
        assert diagnostics.counts() == {"DECK_FUNCTION_NOT_READ": 2}
        assert tm.tmm.nodes.num_nodes == 2
        assert tm.tmm.parameters.get_parameter("K") == pytest.approx(2.0)

    def test_title_and_envelope(self, tmp_path: Path) -> None:
        deck = tmp_path / "title.d"
        deck.write_text(
            "$MODEL TITLED\n  FIRST LINE # a comment\n  SECOND LINE\n" + _NODES + "$ENDMODEL #X\n",
            encoding="utf-8",
        )
        reader = ESATANReader(pc.ThermalModel("t"))
        assert not reader.parse_analysis_file(deck).codes()
        assert reader.title.split() == ["FIRST", "LINE", "SECOND", "LINE"]

    def test_conductors_before_nodes(self, tmp_path: Path) -> None:
        tm, _, diagnostics = _read(tmp_path, "$CONDUCTORS\nGL(1, 2) = 1.5;\n" + _NODES)
        assert "DECK_BLOCK_ORDER" in diagnostics.codes()
        assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.5)


class TestColumnOne:
    def test_a_capacitance_in_column_one_is_read(self, tmp_path: Path) -> None:
        tm, _, diagnostics = _read(
            tmp_path,
            "$CONSTANTS\n$REAL\nC = 4.0;\n"
            "$NODES\nD1 = 'a', T = 20.0,\nC = 2.0\n* 3.0;\nD2 = 'b', T = 30.0, C = 1.0;\n",
        )
        assert tm.tmm.parameters.get_parameter("C") == pytest.approx(4.0)
        assert tm.tmm.nodes.get_C(1) == pytest.approx(6.0)
        assert not diagnostics.codes()

    def test_a_fortran_comment_line_is_skipped_and_reported(self, tmp_path: Path) -> None:
        tm, reader, _ = _read(tmp_path, "$NODES\nC the nodes\n! and more\n" + _NODES[7:])
        assert tm.tmm.nodes.num_nodes == 2
        assert reader.diagnostics.counts() == {"DECK_COLUMN1_COMMENT": 2}
        # Directly given text is reported too.
        reader.parse_constants("$REAL\nC note\nK = 1.0;\n")
        assert reader.diagnostics.counts() == {"DECK_COLUMN1_COMMENT": 3}
