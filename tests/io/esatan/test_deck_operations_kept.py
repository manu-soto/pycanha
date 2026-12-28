"""``ESATANReader(operations="keep")``: the operations blocks as written, for who runs them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha import ThermalModel
from pycanha.io import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

DECK = """\
$MODEL KEPT
  $NODES
    D1 = 'A', T = 20.0, C = 10.0, QI = INTRP1(0.0, TAB, 1);
    B2 = 'B', T = T1 + 1.0;
  $CONDUCTORS
    GL(1, 2) = 0.5;
  $CONSTANTS
    $REAL
      POWER = 2.0;
    $INTEGER
      COUNT = 3;
  $ARRAYS
    $REAL
      TAB(2, 2) = 0.0, 1.0, 10.0, 2.0;
    $INTEGER
      WHICH(2) = 1, 2;
  $EXECUTION
      QI1 = 1.23456789012D-1
      CALL SOLVFM
$ENDMODEL KEPT
"""


@pytest.fixture
def deck(tmp_path: Path) -> Path:
    path = tmp_path / "kept.d"
    path.write_text(DECK, encoding="latin-1")
    return path


def test_the_blocks_are_kept_as_written_and_not_translated(deck: Path) -> None:
    reader = ESATANReader(ThermalModel("kept"), operations="keep")
    # That the blocks change nothing in the model is no news to who runs them.
    assert not reader.parse_analysis_file(deck).codes()
    assert "QI1 = 1.23456789012D-1" in reader.block_texts["$EXECUTION"]
    translated = ESATANReader(ThermalModel("translated")).parse_analysis_file(deck)
    assert translated.codes() == {"DECK_OPERATIONS_NOT_APPLIED"}


def test_the_arrays_are_given_with_their_types_and_dimensions(deck: Path) -> None:
    reader = ESATANReader(ThermalModel("kept"), operations="keep")
    reader.parse_analysis_file(deck)
    arrays = reader.array_definitions
    assert {name: array.type for name, array in arrays.items()} == {
        "TAB": "REAL",
        "WHICH": "INTEGER",
    }
    assert tuple(arrays["TAB"].dims) == (2, 2)


def test_a_zero_argument_is_a_zero_in_any_type(deck: Path) -> None:
    """The interpolation of node 1 is made: its argument 0.0 needs no D exponent."""
    model = ThermalModel("kept")
    diagnostics = ESATANReader(model).parse_analysis_file(deck)
    assert "DECK_UNSUPPORTED_ARGUMENT" not in diagnostics.codes()
    model.tmm.formulas.apply_formulas()
    assert model.tmm.nodes.get_qi(1) == pytest.approx(1.0)


def test_another_value_of_operations_is_refused() -> None:
    with pytest.raises(ValueError, match="operations"):
        ESATANReader(ThermalModel("x"), operations="run")  # type: ignore[arg-type]
