"""``run`` on decks whose ``$VARIABLES1`` gives the loads together, with thermostatic heaters.

A heater is updated before each ``$VARIABLES1``, writes the QI of its nodes and
switches with a temperature the loads of the block move.  Each deck runs twice, with the
assignments together and one by one, and must give the same loads to the last
bit; the solver, on several threads, may not repeat a temperature so far.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from pycanha.io.esatan import run
from pycanha.io.esatan.ops import batches
from pycanha.io.esatan.ops.batches import Batch

from .ops.blocks import fixed_form

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pycanha.io.esatan import DeckRun

NODES = range(1, 11)
HEATED = 1

#: Node 1 between 18 and 22 deg C with 40 W.
THERMOSTAT = (
    "CALL HEATER_DEFINE('H1', 'HOT', 18.0D0, 22.0D0, 1, 'HOT', 0, "
    "0, 40.0D0, 0, 1.0D0, 1.0D0, 1, 1, 1, 1.0D0, 1.0D0, 0.0D0)"
)
ORBITS = ("TIMEND = 6000.0D0", "DTIMEI = 20.0D0", "OUTINT = 20.0D0", "CALL SLCRNC")
GIVEN = (
    *(f"QS{n} = INTCYC(TIMEM, ORBTIM, PS{n}, 1, PERIOD, 0.0D0)" for n in NODES),
    *(f"QI{n} = {n}.5D0" for n in NODES if n != HEATED),
)


def _run(
    folder: Path,
    execution: Sequence[str],
    given: Sequence[str],
    monkeypatch: Any,
    *,
    alone: bool,
) -> DeckRun:
    """``folder`` gets the deck, and the number of batches that ran is checked."""
    lines = [
        "$MODEL SMALL",
        "$NODES",
        *(
            f"D{n} = '{'HOT' if n == HEATED else 'COLD'}', T = 20.0, C = {100.0 * n};"
            for n in NODES
        ),
        "B99 = 'SINK', T = 0.0;",
        "$CONDUCTORS",
        *(f"GL({n}, 99) = 1.0;" for n in NODES),
        "$CONSTANTS",
        "$REAL",
        "PERIOD = 3000.0;",
        "$CONTROL",
        "RELXCA = 1.0D-9; NLOOP = 5000;",
        "$ARRAYS",
        "$REAL",
        "ORBTIM(4) = 0.0, 900.0, 2100.0, 3000.0;",
        *(f"PS{n}(4) = {n}.0, {20 + n}.0, 0.0, {n}.0;" for n in NODES),
        "$INITIAL",
        fixed_form(THERMOSTAT),
        "$EXECUTION",
        fixed_form(*execution),
        "$VARIABLES1",
        fixed_form(*given),
        "$ENDMODEL SMALL",
        "",
    ]
    deck = folder / "given.d"
    deck.write_text("\n".join(lines), encoding="latin-1")
    ran: list[bool] = []
    together = Batch.run

    def counted(batch: Batch, *args: Any) -> bool:
        ran.append(together(batch, *args))
        return ran[-1]

    with monkeypatch.context() as patch:
        patch.setattr(Batch, "run", counted)
        if alone:
            patch.setattr(batches, "SHORTEST", 1_000_000)
        result = run(deck, folder / ("alone" if alone else "together"))
    assert all(ran)
    assert bool(ran) is not alone
    return result


def _same(
    folder: Path, execution: Sequence[str], given: Sequence[str], monkeypatch: Any
) -> list[float]:
    """The power of the heated node in the transient, once found the same as one by one."""
    ran = _run(folder, execution, given, monkeypatch, alone=False)
    alone = _run(folder, execution, given, monkeypatch, alone=True)
    assert list(ran.solutions) == list(alone.solutions)
    for name, solution in ran.solutions.items():
        other = alone.solutions[name]
        assert np.array_equal(solution.QS.values, other.QS.values)
        assert np.array_equal(solution.QI.values, other.QI.values)
        assert np.asarray(solution.T.values) == pytest.approx(np.asarray(other.T.values), abs=1e-9)
    power: list[float] = np.asarray(ran.solutions["transient"].QI.values)[:, 0].tolist()
    return power


@pytest.mark.parametrize(
    "execution",
    [
        ORBITS,
        (*ORBITS, "TIMEO = 0.0D0", *ORBITS),
        ("CALL SOLVFM", *ORBITS),
    ],
    ids=["transient", "one after another", "from a steady state"],
)
def test_a_thermostat_with_the_loads_given_together(
    tmp_path: Path, monkeypatch: Any, execution: Sequence[str]
) -> None:
    power = _same(tmp_path, execution, GIVEN, monkeypatch)
    assert set(power) == {0.0, 40.0}
    assert np.count_nonzero(np.diff(power)) >= 2  # Off, and on again.


def test_a_load_the_block_gives_to_the_heated_node(tmp_path: Path, monkeypatch: Any) -> None:
    """The block runs after the heater: its QI is the one that stays."""
    given = (*GIVEN, f"QI{HEATED} = 1.5D0")
    assert set(_same(tmp_path, ORBITS, given, monkeypatch)) == {1.5}
