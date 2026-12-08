"""Conductors added together keep what one-by-one addition gives."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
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


def test_products_read_as_numbers(tmp_path: Path) -> None:
    deck = tmp_path / "products.d"
    deck.write_text(
        "$MODEL P\n$LOCALS\n$REAL\nL = 3.0;\n"
        "$NODES\nD1 = 'a', T = 0.0, C = 9.5E-06 * L * 2;\nD2 = 'b', T = 0.0, C = 2.0D0 / 4;\n"
        "$CONDUCTORS\nGL(1, 2) = 2.0 * L / 4;\nGL(2, 1) = 0.5;\nGR(1, 2) = 1.0D-1 * L;\n"
        "$ENDMODEL P\n",
        encoding="utf-8",
    )
    tm = pc.ThermalModel("products")
    diagnostics = ESATANReader(tm).parse_analysis_file(deck)
    nodes = tm.tmm.nodes
    assert nodes.get_C(1) == pytest.approx(9.5e-6 * 3.0 * 2.0)
    assert nodes.get_C(2) == pytest.approx(0.5)
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(2.0)
    assert tm.tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(0.3)
    assert not list(tm.tmm.formulas.formulas)
    assert diagnostics.counts()["DECK_PARALLEL_CONDUCTORS"] == 1


_NODES = (
    "$NODES\n"
    + "".join(f"D{n} = 'n{n}', T = {n}.0, C = 1.0;\n" for n in range(1, 9))
    + "B9 = 'b', T = 0.0;\nX10 = 'off', T = 0.0;\n"
)
# A negative value, and a pair of one node below: what the model refuses.
_VALUES = ("0.25", "0.5", "1.5", "3.0E-2", "4.0D-2", "-0.5")
# A number, products of numbers (a local constant has its value in), and
# what goes one by one: a user constant, a sum, a quotient by zero.
_FORMS = ("{v}", "{v} * L / 4", "L * {v}", "{v} / 2 * 3", "K * {v}", "{v} + 0.25", "1.0 / 0.0")


def _random_deck(seed: int) -> str:
    rng = np.random.default_rng(seed)
    lines = []
    for _ in range(30):
        kind = "GR" if rng.random() < 0.3 else "GL"
        first, second = int(rng.integers(1, 5)), int(rng.choice([2, 3, 4, 5, 9, 10, 99]))
        value = _VALUES[int(rng.integers(len(_VALUES)))]
        form = _FORMS[int(rng.integers(len(_FORMS)))].format(v=value)
        lines.append(f"{kind}({first}, {second}) = {form};\n")
    return (
        "$MODEL RANDOM\n$LOCALS\n$REAL\nL = 3.0;\n$CONSTANTS\n$REAL\nK = 2.0;\n"
        + _NODES
        + "$CONDUCTORS\n"
        + "".join(lines)
        + "$ENDMODEL RANDOM\n"
    )


def _snapshot(deck: Path) -> tuple[np.ndarray, dict[str, int], list[object], int]:
    tm = pc.ThermalModel("random")
    reader = ESATANReader(tm)
    diagnostics = reader.parse_analysis_file(deck)
    tables = []
    arrays = (tm.tmm.conductive_couplings.to_arrays(), tm.tmm.radiative_couplings.to_arrays())
    for kind, (first, second, values) in enumerate(arrays):
        low, high = np.minimum(first, second), np.maximum(first, second)
        order = np.lexsort((high, low))
        tables.append(np.column_stack((np.full(low.size, kind), low, high, values))[order])
    formulas = len(list(tm.tmm.formulas.formulas))
    return np.vstack(tables), diagnostics.counts(), list(reader.inactive_conductors), formulas


def _one_by_one(self: ESATANReader, definitions: list[str], wanted: set[str]) -> list[str]:
    return definitions


@pytest.mark.parametrize("seed", range(40))
def test_bulk_as_one_by_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    deck = tmp_path / "random.d"
    deck.write_text(_random_deck(seed), encoding="utf-8")
    bulk = _snapshot(deck)
    with monkeypatch.context() as patch:
        patch.setattr(ESATANReader, "_add_literal_conductors", _one_by_one)
        single = _snapshot(deck)
    np.testing.assert_array_equal(bulk[0], single[0])
    assert bulk[1:] == single[1:]
