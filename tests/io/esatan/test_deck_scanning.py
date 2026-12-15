"""The string-method scanners of the ``.d`` reader give what a character-by-character scan gives."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import pycanha as pc
from pycanha.io.esatan.preprocessor import comment_start
from pycanha.io.esatan_reader import ESATANReader, _split_top_level

if TYPE_CHECKING:
    from pathlib import Path

_ALPHABET = "ab1 ;,()'\"#"


def _reference_split(text: str, sep: str, *, keep_empty: bool) -> list[str]:
    """Split at separators outside parentheses and strings, one character at a time."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote = ""
    for ch in text:
        if quote:
            if ch == quote:
                quote = ""
            buf.append(ch)
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    return parts if keep_empty else [p for p in parts if p]


def _reference_comment_start(line: str) -> int:
    quote = ""
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#":
            return i
    return -1


def _texts(count: int) -> list[str]:
    """Strings of separators, parentheses, quotes and '#' in every order (fixed seed)."""
    rng = np.random.default_rng(20261208)
    return [
        "".join(_ALPHABET[i] for i in rng.integers(0, len(_ALPHABET), int(rng.integers(0, 25))))
        for _ in range(count)
    ]


@pytest.mark.parametrize("keep_empty", [False, True])
@pytest.mark.parametrize("sep", [";", ","])
def test_the_splitter_matches_a_character_scan(sep: str, keep_empty: bool) -> None:
    for text in _texts(4000):
        expected = _reference_split(text, sep, keep_empty=keep_empty)
        assert _split_top_level(text, sep, keep_empty=keep_empty) == expected, text


def test_comment_start_matches_a_character_scan() -> None:
    for text in _texts(4000):
        assert comment_start(text) == _reference_comment_start(text), text


def test_couplings_the_model_refuses_are_reported(tmp_path: Path) -> None:
    deck = tmp_path / "refused.d"
    deck.write_text(
        "$MODEL REFUSED\n$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 10.0, C = 1.0;\n"
        "$CONDUCTORS\nGL(1, 2) = -0.5;\nGL(1, 1) = 0.3;\n$ENDMODEL REFUSED\n",
        encoding="utf-8",
    )
    tm = pc.ThermalModel("refused")
    diagnostics = ESATANReader(tm).parse_analysis_file(deck)
    assert diagnostics.codes() == {"DECK_COUPLINGS_REJECTED"}
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == 0.0
