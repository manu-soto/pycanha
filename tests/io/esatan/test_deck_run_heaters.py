"""``run`` on decks with thermostatic heaters: what they read again, and how their steps iterate.

The expected temperatures are the test's own heat balances of a node, or two,
joined to a sink at 0 deg C by 0.5 W/K each.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

from pycanha.io.esatan import run

from .ops.blocks import fixed_form

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pycanha.io.esatan import DeckRun

TABS = 273.15
GL = 0.5
CAPACITY = 100.0
STEP = 60.0


def _heater(
    power: str = "10.0D0",
    *,
    load: str = "0",
    shares: str = "0",
    band: tuple[str, str] = ("500.0D0", "501.0D0"),
    transient: int = 1,
    depends: int = 0,
) -> str:
    """HEATER_DEFINE on the nodes HOT, always on by default."""
    return (
        f"CALL HEATER_DEFINE('H1', 'HOT', {band[0]}, {band[1]}, 1, 'HOT', {shares}, {depends}, "
        f"{power}, {load}, 1.0D0, 1.0D0, {transient}, 1, 1, 1.0D0, 1.0D0, 0.0D0)"
    )


def _run(
    folder: Path,
    *,
    initial: tuple[str, ...],
    execution: tuple[str, ...],
    nodes: int = 1,
    arrays: str = "",
    variables2: tuple[str, ...] = ("CONTINUE",),
    iteration: Literal["direct", "esatan"] = "direct",
) -> DeckRun:
    hot = [f"D{i} = 'HOT', T = 20.0, C = {CAPACITY};" for i in range(1, nodes + 1)]
    lines = [
        "$MODEL SMALL",
        "$NODES",
        *hot,
        "B9 = 'SINK', T = 0.0;",
        "$CONDUCTORS",
        *(f"GL({i}, 9) = {GL};" for i in range(1, nodes + 1)),
        "$CONSTANTS",
        "$CONTROL",
        "RELXCA = 1.0D-11; NLOOP = 5000;",
        "$ARRAYS",
        "$REAL",
        f"{arrays}SPARE(1) = 0.0;",
        "$INITIAL",
        fixed_form(*initial),
        "$EXECUTION",
        fixed_form(*execution),
        "$VARIABLES2",
        fixed_form(*variables2),
        "$ENDMODEL SMALL",
        "",
    ]
    deck = folder / "heated.d"
    deck.write_text("\n".join(lines), encoding="latin-1")
    return run(deck, folder / iteration, iteration=iteration)


TRANSIENT = ("TIMEND = 300.0D0", f"DTIMEI = {STEP}D0", f"OUTINT = {STEP}D0", "CALL SLCRNC")


def _deg_c(result: DeckRun, solution: str) -> np.ndarray:
    values: np.ndarray = np.asarray(result.solutions[solution].T.values) - TABS
    return values


def _step(start: float, power_before: float, power_after: float) -> float:
    """The end of a Crank-Nicolson step from ``start`` with the two powers at its ends."""
    rate = CAPACITY / STEP
    heat = rate * start + 0.5 * (power_before - GL * start) + 0.5 * power_after
    return heat / (rate + 0.5 * GL)


def test_a_heater_reads_its_arrays_again_for_each_solution(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        nodes=2,
        arrays="PWR(2, 2) = 0.0, 10.0, 10000.0, 10.0;\nSHR(2) = 0.5, 0.5;\n",
        initial=(
            _heater(load="PWR", shares="SHR", depends=1),
            *("SHR(1) = 0.1D0", "SHR(2) = 0.9D0"),
        ),
        execution=(
            "CALL SOLVFM",
            *("PWR(2, 1) = 20.0D0", "PWR(2, 2) = 20.0D0"),
            "CALL SOLVFM",
        ),
    )
    last = _deg_c(result, "steady")[-1]
    assert last == pytest.approx([20.0 * 0.1 / GL, 20.0 * 0.9 / GL, 0.0])


def test_a_heater_keeps_the_scalars_it_was_defined_with(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        initial=("PWR = 10.0D0", _heater("PWR"), "PWR = 20.0D0"),
        execution=("CALL SOLVFM",),
    )
    assert _deg_c(result, "steady")[-1, 0] == pytest.approx(10.0 / GL)


def test_a_load_array_changed_during_a_transient_is_followed(tmp_path: Path) -> None:
    """20 W from the end of the first step on; the solver at work takes the new values."""
    result = _run(
        tmp_path,
        arrays="PWR(2, 2) = 0.0, 10.0, 10000.0, 10.0;\n",
        initial=(_heater(load="PWR", depends=1),),
        execution=TRANSIENT,
        variables2=("PWR(2, 1) = 20.0D0", "PWR(2, 2) = 20.0D0"),
    )
    expected = [20.0, _step(20.0, 10.0, 10.0)]
    for _ in range(4):
        expected.append(_step(expected[-1], 20.0, 20.0))
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(expected, abs=1e-7)


def _proportional(t: float) -> float:
    """40 W at 15 deg C and below, none from 40 deg C on."""
    return 40.0 * min(max((40.0 - t) / 25.0, 0.0), 1.0)


def _by_node_temperature(t: float) -> float:
    """The table (0, 40), (100, 0) read at the node's own temperature."""
    return 40.0 - 0.4 * t


@pytest.mark.parametrize(
    ("definition", "power"),
    [
        (
            _heater("40.0D0", band=("15.0D0", "40.0D0"), transient=2),
            _proportional,
        ),
        (_heater(load="PWT", depends=3), _by_node_temperature),
    ],
    ids=["proportional", "load-by-temperature"],
)
def test_a_power_that_follows_a_temperature_is_that_of_the_second_iteration(
    tmp_path: Path, definition: str, power: Callable[[float], float]
) -> None:
    """Whatever ``iteration`` is, for more iterations would give another power."""
    expected = [20.0]
    for _ in range(5):
        start = expected[-1]
        before = power(start)
        rate = CAPACITY / STEP
        end = (rate * start + before) / (rate + GL)  # The forward step, implicit in the node.
        for _ in range(2):
            end = _step(start, before, power(end))
        expected.append(end)
    for iteration in ("direct", "esatan"):
        result = _run(
            tmp_path,
            arrays="PWT(2, 2) = 0.0, 40.0, 100.0, 0.0;\n",
            initial=(definition,),
            execution=TRANSIENT,
            iteration=iteration,  # type: ignore[arg-type]
        )
        assert _deg_c(result, "transient")[:, 0] == pytest.approx(expected, abs=1e-8)
        said = [d.code for d in result.diagnostics if d.code == "OPS_HEATER_ITERATION"]
        assert len(said) == (iteration == "direct")


def test_a_constant_power_leaves_the_iteration_as_asked(tmp_path: Path) -> None:
    result = _run(tmp_path, initial=(_heater(),), execution=TRANSIENT)
    assert "OPS_HEATER_ITERATION" not in {d.code for d in result.diagnostics}
    expected = [20.0]
    for _ in range(5):
        expected.append(_step(expected[-1], 10.0, 10.0))
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(expected, abs=1e-8)
