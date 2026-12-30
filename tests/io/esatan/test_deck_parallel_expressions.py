"""What an expression of a data block reads of a pair with more than one conductor.

In ESATAN-TMS ``GL(1, 9)`` is the first conductor of the pair and ``GL(1, 9, 2)``
the second; pycanha's coupling holds their sum.  The temperatures are heat
balances with a sink at 0 deg C.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from pycanha import ThermalModel
from pycanha.io import ESATANReader
from pycanha.io.esatan import run

from .ops.blocks import fixed_form

if TYPE_CHECKING:
    from pathlib import Path


def _deck(folder: Path, conductors: str, *, load: str = "5.0", **blocks: tuple[str, ...]) -> Path:
    text = f"""\
$MODEL PAIRS
$NODES
D1 = 'ONE', T = 20.0, C = 100.0, QI = 10.0;
D2 = 'TWO', T = 20.0, C = 100.0, QI = {load};
B9 = 'SINK', T = 0.0;
$CONDUCTORS
{conductors}
$CONSTANTS
$REAL
K1 = 0.25;
$CONTROL
RELXCA = 1.0D-10; NLOOP = 5000;
$SUBROUTINES
"""
    for name, lines in blocks.items():
        text += f"${name.upper()}\n{fixed_form(*lines)}\n"
    deck = folder / "pairs.d"
    deck.write_text(text + "$ENDMODEL PAIRS\n", encoding="latin-1")
    return deck


def _read(deck: Path, *, apply_initial: bool = False) -> tuple[ThermalModel, set[str]]:
    tm = ThermalModel("pairs")
    found = ESATANReader(tm).parse_analysis_file(deck, apply_initial=apply_initial)
    return tm, {item.code for item in found}


def _steady(deck: Path) -> np.ndarray:
    values: np.ndarray = np.asarray(run(deck).solutions["steady"].T.values)[-1] - 273.15
    return values[:2]


@pytest.mark.parametrize(
    ("pair", "read", "expected"),
    [
        ("GL(1, 9) = 1.0; GL(1, 9) = 0.5;", "GL(1, 9) * 2.0", 2.0),
        ("GL(1, 9) = 1.0; GL(1, 9) = 0.5;", "GL(9, 1) * 2.0", 2.0),
        ("GL(1, 9) = 1.0; GL(9, 1) = 0.5;", "GL(1, 9, 2) * 2.0", 1.0),
        ("GL(1, 9) = 1.0; GL(1, 9) = 0.5; GL(1, 9) = 0.125;", "GL(1, 9, 2) * 2.0", 1.0),
        ("GL(1, 9) = K1 * 2.0; GL(1, 9) = 3.0;", "GL(1, 9) * 2.0", 1.0),
        ("GL(1, 9) = 3.0; GL(1, 9) = K1 * 2.0;", "GL(1, 9) * 2.0", 6.0),
        ("GL(1, 9) = 3.0; GL(1, 9) = K1 * 2.0;", "GL(1, 9, 2) * 2.0", 1.0),
        ("GR(1, 9) = 0.002; GR(1, 9) = 0.004;", "GR(1, 9) * 500.0", 1.0),
        # One conductor only: its number says nothing more.
        ("GL(1, 9) = 1.0;", "GL(1, 9, 1) * 2.0", 2.0),
        ("GL(1, 9) = K1 * 2.0;", "GL(1, 9, 1) * 2.0", 1.0),
    ],
)
def test_an_expression_reads_one_conductor_of_the_pair(
    tmp_path: Path, pair: str, read: str, expected: float
) -> None:
    tm, _ = _read(_deck(tmp_path, f"{pair}\nGL(2, 9) = {read};", load=read))
    # The load's formula comes before the conductors' that it reads.
    tm.tmm.formulas.apply_formulas()
    assert tm.tmm.conductive_couplings.get_coupling_value(2, 9) == pytest.approx(expected)
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(expected)


def test_a_conductor_may_be_computed_from_the_one_before_it(tmp_path: Path) -> None:
    pair = "GL(1, 9) = 1.0; GL(1, 9) = GL(1, 9) * 0.5;"
    tm, _ = _read(_deck(tmp_path, f"{pair}\nGL(2, 9) = GL(1, 9, 2) + GL(1, 9);"))
    couplings = tm.tmm.conductive_couplings
    assert couplings.get_coupling_value(1, 9) == pytest.approx(1.5)
    assert couplings.get_coupling_value(2, 9) == pytest.approx(1.5)


def test_an_interpolation_reads_the_temperatures_of_its_own_conductor(tmp_path: Path) -> None:
    pair = "GL(1, 9) = CNDFNC(1, COND, 1); GL(1, 9) = 10.0;"
    deck = _deck(tmp_path, f"{pair}\nGL(2, 9) = GL(1, 9) * 1.0;")
    text = deck.read_text(encoding="latin-1")
    text = text.replace("T = 20.0, C = 100.0, QI = 10.0", "T = 100.0, C = 100.0, QI = 10.0")
    arrays = "$ARRAYS\n$REAL\nCOND(2,2) = 0.0, 1.0, 100.0, 2.0;\n$CONTROL\n"
    deck.write_text(text.replace("$CONTROL\n", arrays), encoding="latin-1")
    tm, _ = _read(deck)
    tm.tmm.formulas.apply_formulas()
    # At the mean of 100 and 0 deg C, not of 20 and 0.
    couplings = tm.tmm.conductive_couplings
    assert couplings.get_coupling_value(1, 9) == pytest.approx(11.5)
    assert couplings.get_coupling_value(2, 9) == pytest.approx(1.5)


def test_the_conductors_of_a_submodel_come_before_those_of_its_main_model(tmp_path: Path) -> None:
    deck = tmp_path / "pairs.d"
    deck.write_text(
        """\
$MODEL PAIRS
$MODEL PANEL
$NODES
D1 = 'ONE', T = 20.0, C = 100.0, QI = 10.0;
D2 = 'TWO', T = 20.0, C = 100.0, QI = 5.0;
B9 = 'SINK', T = 0.0;
$CONDUCTORS
GL(1, 9) = 1.0;
GL(2, 9) = GL(1, 9) * 2.0;
$ENDMODEL PANEL
$NODES
D1 = 'OTHER', T = 20.0, C = 100.0;
$CONDUCTORS
GL(PANEL:1, PANEL:9) = 7.0;
GL(1, PANEL:9) = 3.0;
$CONSTANTS
$CONTROL
RELXCA = 1.0D-10; NLOOP = 5000;
$SUBROUTINES
$EXECUTION
      CALL SOLVFM
$ENDMODEL PAIRS
""",
        encoding="latin-1",
    )
    reader = ESATANReader(ThermalModel("pairs"))
    reader.parse_analysis_file(deck)
    assert list(reader.conductor_parts.values()) == [[1.0, 7.0]]
    # 10 W by 1 + 7 W/K, and 5 W by twice the first conductor.
    solution = run(deck).solutions["steady"]
    found = np.sort(np.asarray(solution.T.values)[-1] - 273.15)
    np.testing.assert_allclose(found, [0.0, 0.0, 10.0 / 8.0, 5.0 / 2.0], atol=1e-5)


def test_a_conductor_computed_from_itself_is_an_error(tmp_path: Path) -> None:
    pair = "GL(1, 9) = GL(1, 9, 2) * 0.5; GL(1, 9) = GL(1, 9) * 0.5;"
    _, codes = _read(_deck(tmp_path, f"{pair}\nGL(2, 9) = 0.5;"))
    assert "DECK_FORMULA_NOT_BUILT" in codes


def test_the_formula_follows_the_conductor_it_reads(tmp_path: Path) -> None:
    pair = "GL(1, 9) = 1.0; GL(1, 9) = 0.5;"
    deck = _deck(tmp_path, f"{pair}\nGL(2, 9) = GL(1, 9) * 2.0;", initial=("GL(1, 9) = 4.0D0",))
    tm, _ = _read(deck, apply_initial=True)
    tm.tmm.formulas.apply_formulas()
    couplings = tm.tmm.conductive_couplings
    assert couplings.get_coupling_value(1, 9) == pytest.approx(4.5)
    assert couplings.get_coupling_value(2, 9) == pytest.approx(8.0)


def test_an_initial_that_changes_the_other_conductor_is_not_applied(tmp_path: Path) -> None:
    pair = "GL(1, 9) = 1.0; GL(1, 9) = 0.5;"
    deck = _deck(tmp_path, f"{pair}\nGL(2, 9) = GL(1, 9) * 2.0;", initial=("GL(1, 9, 2) = 4.0D0",))
    tm, codes = _read(deck, apply_initial=True)
    assert "DECK_INITIAL_APPLIED" not in codes
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 9) == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("execution", "expected"),
    [
        (("CALL SOLVFM",), (10.0 / 1.5, 5.0 / 2.0)),
        # The block gives the first conductor another value, before and after a solution.
        (("GL(1, 9) = 4.0D0", "CALL SOLVFM"), (10.0 / 4.5, 5.0 / 8.0)),
        (("CALL SOLVFM", "GL(1, 9) = 4.0D0", "CALL SOLVFM"), (10.0 / 4.5, 5.0 / 8.0)),
        # The value it had: nothing changes.
        (("GL(1, 9, 2) = 0.5D0", "CALL SOLVFM"), (10.0 / 1.5, 5.0 / 2.0)),
    ],
)
def test_a_run_reads_the_first_conductor(
    tmp_path: Path, execution: tuple[str, ...], expected: tuple[float, float]
) -> None:
    pair = "GL(1, 9) = 1.0; GL(1, 9) = 0.5;"
    deck = _deck(tmp_path, f"{pair}\nGL(2, 9) = GL(1, 9) * 2.0;", execution=execution)
    np.testing.assert_allclose(_steady(deck), expected, atol=1e-5)


def test_a_run_refuses_another_value_for_the_other_conductor(tmp_path: Path) -> None:
    pair = "GL(1, 9) = 1.0; GL(1, 9) = 0.5;"
    deck = _deck(
        tmp_path,
        f"{pair}\nGL(2, 9) = GL(1, 9) * 2.0;",
        execution=("GL(1, 9, 2) = 4.0D0", "CALL SOLVFM"),
    )
    with pytest.raises(Exception, match="another conductor of the pair"):
        run(deck)
