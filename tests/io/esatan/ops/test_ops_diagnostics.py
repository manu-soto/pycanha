"""Refusals reported through the diagnostics collector, and strict mode."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import parse_block

from .blocks import fixed_form


def test_parse_reports_refused_statements() -> None:
    diagnostics = DiagnosticCollector()
    text = "      X = T:PANEL:10\n  Y = 1\n      Z = 1; W = 2\n"
    block = parse_block(text, diagnostics=diagnostics)
    assert [r.construct for r in block.refused()] == [
        "submodel reference",
        "statement before column 7",
        "';' in a statement",
    ]
    assert [d.line for d in diagnostics.items] == [1, 2, 3]


def test_a_strict_collector_raises_at_parse() -> None:
    with pytest.raises(EsatanParseError):
        parse_block(fixed_form("READ(5, *) X"), diagnostics=DiagnosticCollector(strict=True))
