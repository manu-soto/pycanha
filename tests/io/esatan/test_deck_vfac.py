"""View factors (GV) of a ``.d`` file turned into radiative conductors, as VFAC does."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path


def _read(
    tmp_path: Path, body: str, *, apply_initial: bool = False
) -> tuple[pc.ThermalModel, set[str]]:
    deck = tmp_path / "vfac.d"
    deck.write_text(f"$MODEL VIEW\n{body}$ENDMODEL VIEW\n", encoding="utf-8")
    tm = pc.ThermalModel("view")
    diagnostics = ESATANReader(tm).parse_analysis_file(deck, apply_initial=apply_initial)
    return tm, diagnostics.codes()


def _gr(tm: pc.ThermalModel, n1: int, n2: int) -> float:
    return float(tm.tmm.radiative_couplings.get_coupling_value(n1, n2))


def test_two_facing_plates(tmp_path: Path) -> None:
    # Large parallel plates: GR = A / (1/eps1 + 1/eps2 - 1).
    tm, codes = _read(
        tmp_path,
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, A = 2.0, EPS = 0.5;\n"
        "D2 = 'b', T = 0.0, C = 1.0, A = 2.0, EPS = 0.8;\n"
        "$CONDUCTORS\nGV(1, 2) = 1.0;\n$EXECUTION\n      CALL VFAC\n      CALL SOLVFM\n",
    )
    assert _gr(tm, 1, 2) == pytest.approx(2.0 / (1 / 0.5 + 1 / 0.8 - 1))
    assert "DECK_GV_VFAC" in codes
    assert "DECK_GV_CONDUCTOR" not in codes


def test_enclosed_body_with_a_self_view_factor(tmp_path: Path) -> None:
    # A body inside a concave enclosure, which sees itself: the reverse view
    # factor from reciprocity. GR = A1 / (1/eps1 + A1/A2 (1/eps2 - 1)).
    tm, _ = _read(
        tmp_path,
        "$CONSTANTS\n$REAL\nFSELF = 0.75;\n"
        "$NODES\nD1 = 'body', T = 20.0, C = 1.0, A = 1.0, EPS = 0.5;\n"
        "D2 = 'shell', T = 0.0, C = 1.0, A = 4.0, EPS = 0.25;\n"
        "$CONDUCTORS\nGV(1, 2) = 1.0;\nGV(2, 2) = FSELF;\n$EXECUTION\n      CALL VFAC\n",
    )
    assert _gr(tm, 1, 2) == pytest.approx(1.0 / (1 / 0.5 + 0.25 * (1 / 0.25 - 1)))


def test_vfac_in_initial_lets_the_block_apply(tmp_path: Path) -> None:
    tm, codes = _read(
        tmp_path,
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, A = 2.0, EPS = 0.5, QI = 0.0;\n"
        "D2 = 'b', T = 0.0, C = 1.0, A = 2.0, EPS = 0.8;\n"
        "$CONDUCTORS\nGV(1, 2) = 1.0;\n$INITIAL\n      CALL VFAC\n      QI1 = 5.0D0\n",
        apply_initial=True,
    )
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(5.0)
    assert _gr(tm, 1, 2) > 0.0
    assert "DECK_INITIAL_NOT_APPLIED" not in codes


def test_a_view_factor_to_an_undefined_node_is_an_error(tmp_path: Path) -> None:
    _, codes = _read(
        tmp_path,
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, A = 2.0, EPS = 0.5;\n"
        "$CONDUCTORS\nGV(1, 7) = 1.0;\n$EXECUTION\n      CALL VFAC\n",
    )
    assert "DECK_GV_CONDUCTOR" in codes
