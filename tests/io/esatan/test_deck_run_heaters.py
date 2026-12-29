"""``run`` on decks with thermostatic heaters: what they read again, and how their steps iterate.

The expected temperatures are the test's own heat balances of a node, or two,
joined to a sink at 0 deg C by 0.5 W/K each.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

from pycanha.io.esatan import run
from pycanha.io.esatan.ops import OpsRuntimeError, OpsUnsupportedError

from .ops.blocks import fixed_form

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pycanha.io.esatan import DeckRun

TABS = 273.15
GL = 0.5
CAPACITY = 100.0
STEP = 60.0
ITERATIONS: tuple[Literal["direct", "esatan"], ...] = ("direct", "esatan")


def _heater(
    power: str = "10.0D0",
    *,
    name: str = "H1",
    on: str = "HOT",
    load: str = "0",
    shares: str = "0",
    band: tuple[str, str] = ("500.0D0", "501.0D0"),
    transient: int = 1,
    depends: int = 0,
    state: int = 1,
) -> str:
    """HEATER_DEFINE on the nodes HOT, always on by default."""
    return (
        f"CALL HEATER_DEFINE('{name}', '{on}', {band[0]}, {band[1]}, 1, '{on}', {shares}, "
        f"{depends}, {power}, {load}, 1.0D0, 1.0D0, {transient}, {state}, 1, 1.0D0, 1.0D0, 0.0D0)"
    )


def _run(
    folder: Path,
    *,
    initial: tuple[str, ...],
    execution: tuple[str, ...],
    nodes: int = 1,
    load: str = "0.0",
    arrays: str = "",
    control: str = "",
    subroutines: tuple[str, ...] = (),
    variables1: tuple[str, ...] = (),
    variables2: tuple[str, ...] = ("CONTINUE",),
    iteration: Literal["direct", "esatan"] = "direct",
) -> DeckRun:
    hot = [
        f"D{i} = 'HOT', T = 20.0, C = {CAPACITY}, QI = {load};"
        if load != "0.0"
        else f"D{i} = 'HOT', T = 20.0, C = {CAPACITY};"
        for i in range(1, nodes + 1)
    ]
    lines = [
        "$MODEL SMALL",
        "$NODES",
        *hot,
        "B9 = 'SINK', T = 0.0;",
        "$CONDUCTORS",
        *(f"GL({i}, 9) = {GL};" for i in range(1, nodes + 1)),
        "$CONSTANTS",
        "$CONTROL",
        f"RELXCA = 1.0D-11; NLOOP = 5000;{control}",
        "$ARRAYS",
        "$REAL",
        f"{arrays}SPARE(1) = 0.0;",
        *(["$SUBROUTINES", fixed_form(*subroutines)] if subroutines else []),
        "$INITIAL",
        fixed_form(*initial),
        "$EXECUTION",
        fixed_form(*execution),
        *(["$VARIABLES1", fixed_form(*variables1)] if variables1 else []),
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


def test_heaters_whose_names_differ_in_a_sign_keep_their_own_tables(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        nodes=2,
        arrays=(
            "PWA(2, 2) = 0.0, 10.0, 10000.0, 10.0;\nPWB(2, 2) = 0.0, 30.0, 10000.0, 30.0;\n"
            "PWC(2, 2) = 0.0, 5.0, 10000.0, 5.0;\n"
        ),
        initial=(
            _heater(name="H-1", on="#1", load="PWA", depends=1),
            _heater(name="H.1", on="#2", load="PWB", depends=1),
            # Defined again, it lets its first table go.
            _heater(name="H-1", on="#1", load="PWC", depends=1),
        ),
        execution=("CALL SOLVFM",),
    )
    assert _deg_c(result, "steady")[-1] == pytest.approx([5.0 / GL, 30.0 / GL, 0.0])


def test_the_arrays_of_a_heater_may_be_completed_after_its_definition(tmp_path: Path) -> None:
    given: dict[str, Any] = {
        "arrays": "PWR(2, 2) = 0.0, 20.0;\n",
        "execution": ("CALL SOLVFM",),
    }
    first = (_heater(load="PWR", depends=1),)
    last = ("PWR(1, 2) = 9999.0D0", "PWR(2, 2) = 20.0D0")
    result = _run(tmp_path, initial=(*first, *last), **given)
    assert _deg_c(result, "steady")[-1, 0] == pytest.approx(20.0 / GL)
    with pytest.raises(OpsRuntimeError):
        _run(tmp_path, initial=first, **given)


@pytest.mark.parametrize("block", ["variables1", "variables2"])
def test_a_heater_defined_during_a_solution_is_iterated_from_its_start(
    tmp_path: Path, block: str
) -> None:
    """Its power follows the temperature, though no heater does when the solution starts."""
    definition = _heater("40.0D0", band=("15.0D0", "40.0D0"), transient=2)
    given: dict[str, Any] = {block: (definition,)}
    expected = [20.0]
    for step in range(5):
        start = expected[-1]
        # That of $VARIABLES2 acts from the second step on.
        works = block == "variables1" or step > 0
        before = _proportional(start) if works else 0.0
        end = (CAPACITY / STEP * start + before) / (CAPACITY / STEP + GL)
        for _ in range(2):
            end = _step(start, before, _proportional(end) if works else 0.0)
        expected.append(end)
    found = [
        _deg_c(
            _run(
                tmp_path,
                initial=("CONTINUE",),
                execution=TRANSIENT,
                iteration=iteration,
                **given,
            ),
            "transient",
        )[:, 0]
        for iteration in ITERATIONS
    ]
    assert found[0] == pytest.approx(found[1], abs=1e-9)
    assert found[0] == pytest.approx(expected, abs=1e-7)


def test_a_load_array_may_be_named_again_during_a_transient(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        arrays="PWR(2, 2) = 0.0, 10.0, 10000.0, 10.0;\nPWS(2, 2) = 0.0, 20.0, 10000.0, 20.0;\n",
        initial=(_heater(load="PWR", depends=1),),
        execution=TRANSIENT,
        variables2=(_heater(load="PWS", depends=1),),
    )
    expected = [20.0, _step(20.0, 10.0, 10.0)]
    for _ in range(4):
        expected.append(_step(expected[-1], 20.0, 20.0))
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("iteration", ITERATIONS)
def test_a_heater_takes_another_load_array_with_the_step(
    tmp_path: Path, iteration: Literal["direct", "esatan"]
) -> None:
    """Defined again in $VARIABLES1, it has already given its load for the start of the step."""
    arrays = (
        "PWR(2, 2) = 0.0, 10.0, 10000.0, 10.0;\nPWS(2, 3) = 0.0, 20.0, 9.0, 20.0, 10.0, 20.0;\n"
    )
    given: dict[str, Any] = {
        "arrays": arrays,
        "initial": (_heater(load="PWR", depends=1),),
        "execution": TRANSIENT,
        "iteration": iteration,
    }
    other = "IF (TIMEN .GT. 100.0D0 .AND. LOOPCT .EQ. {}) THEN"
    block = (_heater(load="PWS", depends=1), "ENDIF")
    result = _run(tmp_path, variables1=(other.format(0), *block), **given)
    expected = [20.0]
    for before, after in ((10.0, 10.0), (10.0, 20.0), *[(20.0, 20.0)] * 3):
        expected.append(_step(expected[-1], before, after))
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(expected, abs=1e-7)
    with pytest.raises(OpsUnsupportedError, match="LOOPCT = 1") as caught:
        _run(tmp_path, variables1=(other.format(1), *block), **given)
    assert caught.value.construct.startswith("heater defined with another load array")


def test_a_load_array_may_be_named_again_at_the_end_of_a_solution(tmp_path: Path) -> None:
    arrays = (
        "PWR(2, 2) = 0.0, 10.0, 10000.0, 10.0;\nPWS(2, 3) = 0.0, 20.0, 9.0, 20.0, 10.0, 20.0;\n"
    )
    result = _run(
        tmp_path,
        arrays=arrays,
        initial=(_heater(load="PWR", depends=1),),
        execution=(*TRANSIENT, "CALL SOLVFM"),
        variables2=("IF (TIMEN .GT. 290.0D0) THEN", _heater(load="PWS", depends=1), "ENDIF"),
    )
    assert _deg_c(result, "steady")[-1, 0] == pytest.approx(20.0 / GL)


#: A heater of 10 W whose sensor stays between its two temperatures.
BETWEEN = ("0.0D0", "100.0D0")


@pytest.mark.parametrize("iteration", ITERATIONS)
@pytest.mark.parametrize(("again", "power"), [(None, 10.0), (0, 0.0), (1, 10.0)])
def test_a_steady_state_leaves_a_heater_on(
    tmp_path: Path, iteration: Literal["direct", "esatan"], again: int | None, power: float
) -> None:
    """Whatever its initial state, until it is defined again."""
    redefined = () if again is None else (_heater(band=BETWEEN, state=again),)
    result = _run(
        tmp_path,
        initial=(_heater(band=BETWEEN, state=0),),
        execution=("CALL SOLVFM", *redefined, *TRANSIENT),
        iteration=iteration,
    )
    expected = [10.0 / GL]
    for _ in range(5):
        expected.append(_step(expected[-1], power, power))
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize(("first", "then"), [(1, 0), (0, 1)])
def test_a_heater_defined_again_starts_from_its_initial_state(
    tmp_path: Path, first: int, then: int
) -> None:
    result = _run(
        tmp_path,
        initial=(_heater(band=BETWEEN, state=first),),
        execution=TRANSIENT,
        variables2=(
            *("IF (TIMEN .GT. 100.0D0 .AND. TIMEN .LT. 130.0D0) THEN",),
            *(_heater(band=BETWEEN, state=then), "ENDIF"),
        ),
    )
    expected = [20.0]
    for power in (10.0 * first,) * 2 + (10.0 * then,) * 3:
        expected.append(_step(expected[-1], power, power))
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(expected, abs=1e-7)


def test_the_totals_are_of_all_the_steps_though_the_time_is_set_back(tmp_path: Path) -> None:
    """On for the 300 s of a solution, and off for those of the next, which starts at 0 again."""
    status = "CALL HEATER_STATUS('H1', CURRENT, X, I, X, NS, TON, DC)"
    result = _run(
        tmp_path,
        initial=(_heater(band=BETWEEN, state=1),),
        execution=(
            *TRANSIENT,
            *("TIMEO = 0.0D0", _heater(band=BETWEEN, state=0)),
            *("CALL SLCRNC", status, "T9 = 100.0D0 * DC + TON / 300.0D0", "CALL SOLVFM"),
        ),
    )
    assert _deg_c(result, "steady")[-1, -1] == pytest.approx(51.0)


def test_a_damped_step_ends_with_the_power_at_its_own_temperature(tmp_path: Path) -> None:
    """And says that ESATAN's is another."""
    result = _run(
        tmp_path,
        control=" DAMPT = 0.5;",
        initial=(_heater("40.0D0", band=("15.0D0", "40.0D0"), transient=2),),
        execution=TRANSIENT,
    )
    expected = [20.0]
    for _ in range(5):
        start = end = expected[-1]
        for _ in range(200):
            end = _step(start, _proportional(start), _proportional(end))
        expected.append(end)
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(expected, abs=1e-6)
    said = [d for d in result.diagnostics if d.code == "OPS_DAMPT_HEATER"]
    assert len(said) == 1


def test_a_heater_cannot_write_a_load_given_by_an_expression(tmp_path: Path) -> None:
    with pytest.raises(OpsUnsupportedError, match="gives by an expression") as caught:
        _run(tmp_path, load="SPARE(1) + 1.0", initial=(_heater(),), execution=("CALL SOLVFM",))
    assert caught.value.construct == "heater on a node whose load is an expression"


def test_a_heater_takes_the_arrays_of_the_model_only(tmp_path: Path) -> None:
    routine = (
        "SUBROUTINE HEAT(P)",
        "DOUBLE PRECISION P(2, 2)",
        _heater(load="P", depends=1),
        "END",
    )
    with pytest.raises(OpsUnsupportedError, match="named without subscripts"):
        _run(
            tmp_path,
            arrays="PWR(2, 2) = 0.0, 10.0, 10000.0, 10.0;\n",
            subroutines=routine,
            initial=("CALL HEAT(PWR(1, 1))",),
            execution=("CALL SOLVFM",),
        )
