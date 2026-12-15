"""What the ``.d`` reader cannot carry over is reported as coded diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.diagnostics import Diagnostic, Severity
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

# A constant that cannot be evaluated (an ERROR) and an $OUTPUTS block (a WARNING).
_DECK = (
    "$MODEL DIAG\n$CONSTANTS\n$REAL\nK = UNKNOWN * 2.0;\n"
    "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\n$OUTPUTS\n      CALL PRNDTB(' ', 'T', CURRENT)\n"
    "$ENDMODEL DIAG\n"
)


def _deck(tmp_path: Path, text: str = _DECK, name: str = "diag.d") -> Path:
    deck = tmp_path / name
    deck.write_text(text, encoding="utf-8")
    return deck


def test_codes_and_severities(tmp_path: Path) -> None:
    diagnostics = ESATANReader(pc.ThermalModel("d")).parse_analysis_file(_deck(tmp_path))
    assert diagnostics.counts() == {"DECK_CONSTANT_NOT_READ": 1, "DECK_BLOCK_NOT_APPLIED": 1}
    assert diagnostics.worst_severity() is Severity.ERROR


def test_one_summary_line_at_the_worst_level(tmp_path: Path) -> None:
    pc.log.clear_records()
    ESATANReader(pc.ThermalModel("d")).parse_analysis_file(_deck(tmp_path))
    errors = [r.message for r in pc.log.records(50) if r.level is pc.LogLevel.ERROR]
    assert len(errors) == 1
    assert errors[0].startswith("Read ESATAN analysis file")


def test_strict_raises_on_the_first_error(tmp_path: Path) -> None:
    with pytest.raises(EsatanParseError, match="DECK_CONSTANT_NOT_READ"):
        ESATANReader(pc.ThermalModel("d"), strict=True).parse_analysis_file(_deck(tmp_path))


def test_strict_does_not_raise_on_a_warning(tmp_path: Path) -> None:
    deck = _deck(tmp_path, _DECK.replace("K = UNKNOWN * 2.0;", "K = 2.0;"))
    diagnostics = ESATANReader(pc.ThermalModel("d"), strict=True).parse_analysis_file(deck)
    assert diagnostics.codes() == {"DECK_BLOCK_NOT_APPLIED"}


def test_each_diagnostic_reaches_the_callback(tmp_path: Path) -> None:
    seen: list[Diagnostic] = []
    ESATANReader(pc.ThermalModel("d"), on_diagnostic=seen.append).parse_analysis_file(
        _deck(tmp_path)
    )
    assert [d.code for d in seen] == ["DECK_CONSTANT_NOT_READ", "DECK_BLOCK_NOT_APPLIED"]


def test_a_second_file_starts_afresh(tmp_path: Path) -> None:
    reader = ESATANReader(pc.ThermalModel("d"))
    reader.parse_arrays("$REAL\nCX(2, 2) = 0.0, 1.0, 1.0, 2.0;\n")
    reader.parse_analysis_file(_deck(tmp_path))
    clean = _deck(tmp_path, "$MODEL CLEAN\n$NODES\nD2 = 'b', T = 1.0;\n$ENDMODEL CLEAN\n", "c.d")
    assert not reader.parse_analysis_file(clean).codes()
    # Nothing of the earlier read is left on the reader.
    assert reader.arrays == {}
    assert reader.diagnostics.source.endswith("c.d")
