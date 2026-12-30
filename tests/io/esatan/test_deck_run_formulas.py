"""``run`` on decks whose data blocks hold expressions that the operations blocks also touch.

ESATAN-TMS writes the assignments of ``$NODES`` and ``$CONDUCTORS`` at the end of
the ``$VARIABLES1`` of the model that has them, or where it says ``GENMOR``.  The
expected temperatures are heat balances: each node has 0.5 W/K to a sink at 0 deg C
unless the test says otherwise.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from pycanha.io.esatan import DeckNotSupportedError, DeckRun, run
from pycanha.io.esatan.ops import OpsRuntimeError

from .ops.blocks import fixed_form

if TYPE_CHECKING:
    from pathlib import Path

TABS = 273.15
STEADY = ("CALL SOLVFM",)
TRANSIENT = ("TIMEND = 180.0D0", "DTIMEI = 60.0D0", "OUTINT = 60.0D0", "CALL SLCRNC")


def _blocks(blocks: dict[str, tuple[str, ...]]) -> str:
    return "".join(f"\n${name}\n{fixed_form(*lines)}" for name, lines in blocks.items())


def _run(
    folder: Path,
    *,
    hot: str = "T = 20.0, C = 100.0, QI = QLD",
    two: str = "T = 20.0, C = 100.0",
    sink: str = "0.0",
    status: str = "B",
    link: str = "0.5",
    execution: tuple[str, ...] = STEADY,
    iteration: Any = "direct",
    constants: str = "",
    **blocks: Any,
) -> DeckRun:
    text = f"""\
$MODEL SMALL
$NODES
D1 = 'HOT', {hot};
D2 = 'TWO', {two};
{status}9 = 'SINK', T = {sink};
$CONDUCTORS
GL(1, 9) = {link};
GL(2, 9) = 0.5;
$CONSTANTS
$REAL
QLD = 5.0; COND = 0.5;
$INTEGER
NK = 3;{constants}
$CONTROL
RELXCA = 1.0D-10; NLOOP = 5000;
$ARRAYS
$REAL
TAB(2) = 30.0, 1.0; TBL(2, 2) = -100.0, 6.0, 100.0, 6.0;
$INTEGER
KTAB(2) = 1, 2;
$TABLE
TVC(TX)
0.0, 1.0,
10.0, 3.0,
1000.0, 3.0;"""
    ordered = {"INITIAL": blocks.pop("initial", ("CONTINUE",)), "EXECUTION": execution}
    ordered |= {name.upper(): lines for name, lines in blocks.items()}
    deck = folder / "small.d"
    deck.write_text(f"{text}{_blocks(ordered)}\n$ENDMODEL SMALL\n", encoding="latin-1")
    return run(deck, iteration=iteration)


def _deg_c(result: DeckRun, solution: str = "steady") -> np.ndarray:
    values: np.ndarray = np.asarray(result.solutions[solution].T.values) - TABS
    return values


def _ends(start: float, loads: list[tuple[float, float]], sink: float = 0.0) -> list[float]:
    """The ends of 60 s Crank-Nicolson steps with the loads of their two ends."""
    found = [start]
    for before, after in loads:
        rate, flow = 100.0 / 60.0, 0.5 * (before + after) + 0.5 * sink
        found.append(((rate - 0.25) * found[-1] + flow) / (rate + 0.25))
    return found


def test_the_expressions_are_evaluated_in_the_order_of_the_file(tmp_path: Path) -> None:
    """One that reads another above it has its new value; one below it, the value before."""
    given: dict[str, Any] = {
        "execution": TRANSIENT,
        "variables2": ("QLD = QLD + 1.0D0",),
        "iteration": "esatan",
    }
    each = [5.0, 6.0, 7.0]
    result = _run(tmp_path, two="T = 20.0, C = 100.0, QI = QI1 * 3.0", **given)
    found = _deg_c(result, "transient")
    assert found[:, 0] == pytest.approx(_ends(20.0, [(q, q) for q in each]))
    assert found[:, 1] == pytest.approx(_ends(20.0, [(3 * q, 3 * q) for q in each]))
    result = _run(
        tmp_path,
        hot="T = 20.0, C = 100.0, QI = QI2 * 3.0",
        two="T = 20.0, C = 100.0, QI = QLD",
        **given,
    )
    late = [(3 * before, 3 * after) for before, after in zip([5.0, *each], each, strict=False)]
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(_ends(20.0, late))


@pytest.mark.parametrize("variables1", [("CONTINUE",), ("QI2 = 40.0D0",)])
def test_a_load_that_follows_another_is_the_same_load(
    tmp_path: Path, variables1: tuple[str, ...]
) -> None:
    """Two equal nodes, the second with the first one's load: none of their data changes."""
    result = _run(
        tmp_path,
        hot="T = 20.0, C = 100.0, QI = 60.0 - 1.5 * T1",
        two="T = 20.0, C = 100.0, QI = QI1",
        execution=TRANSIENT,
        variables1=variables1,
        iteration="esatan",
    )
    found = _deg_c(result, "transient")
    assert found[:, 1] == pytest.approx(found[:, 0], abs=1e-9)
    assert abs(found[-1, 0] - 20.0) > 1.0


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
@pytest.mark.parametrize("power", ["QLD", "QLD * 2.0 - 0.25 * T1"])
def test_a_genmor_that_is_not_reached_leaves_the_values(
    tmp_path: Path, iteration: str, power: str
) -> None:
    result = _run(
        tmp_path,
        hot=f"T = 20.0, C = 100.0, QI = {power}",
        execution=TRANSIENT,
        variables1=("IF (STEPCT .EQ. 0 .AND. LOOPCT .EQ. 0) THEN", "GENMOR", "ENDIF"),
        variables2=("QLD = QLD + 1.0D0",),
        iteration=iteration,
    )
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(_ends(20.0, [(5.0, 5.0)] * 3))


def test_a_solution_starts_with_what_the_one_before_left(tmp_path: Path) -> None:
    """The first statements read the load of the last solution, though its data are others."""
    result = _run(
        tmp_path,
        execution=("CALL SOLVFM", "QLD = 9.0D0", "NK = 4", "CALL SOLVFM"),
        variables1=("IF (NK .EQ. 4) THEN", "QI2 = QI1", "NK = 5", "ENDIF"),
    )
    assert _deg_c(result)[-1] == pytest.approx([18.0, 10.0, 0.0])
    result = _run(
        tmp_path,
        initial=("QI1 = 20.0D0",),
        variables1=("IF (NK .EQ. 3) THEN", "QI2 = QI1", "NK = 5", "ENDIF"),
    )
    assert _deg_c(result)[-1] == pytest.approx([10.0, 40.0, 0.0])


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
def test_a_status_changed_in_variables1_restarts_the_step(tmp_path: Path, iteration: str) -> None:
    """The node stays where it was, and the other goes on as if nothing had changed."""
    given: dict[str, Any] = {
        "link": "0.3 + 0.01 * T1",
        "execution": TRANSIENT,
        "variables2": ("QLD = QLD + 1.0D0",),
        "iteration": iteration,
    }
    switch = "IF (TIMEN .GT. 100.0D0 .AND. LOOPCT .EQ. 0) CALL STATST('N2', 'B')"
    plain = _deg_c(_run(tmp_path, variables1=("CONTINUE",), **given), "transient")
    found = _deg_c(_run(tmp_path, variables1=(switch,), **given), "transient")
    assert found[:, 0] == pytest.approx(plain[:, 0], abs=1e-9)
    assert found[:, 1] == pytest.approx([20.0, *[plain[1, 1]] * 3], abs=1e-9)


#: What the statements after the one that changes the status of the sink leave, seen by the next
#: $VARIABLES1: a load of a node above the sink in the file, and a conductor.
SEEN = {"QI1": 2.5, "10.0D0 * GL(1, 9)": 4.0}


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
@pytest.mark.parametrize("seen", SEEN)
@pytest.mark.parametrize(
    ("status", "first", "then"), [("B", "B", "D"), ("B", "D", "B"), ("D", "D", "B")]
)
def test_what_reads_a_temperature_given_by_an_expression_when_its_status_changes(
    tmp_path: Path, status: str, first: str, then: str, seen: str, iteration: str
) -> None:
    """The sink goes from 5 to 20 deg C where its expression is, if it is a boundary then."""
    switch = ("NK = 0", "KTAB(1) = 1", "COND = 2.0D0", f"CALL STATST('N9', '{then}')")
    result = _run(
        tmp_path,
        hot="T = 20.0, C = 100.0, QI = T9 * 0.5",
        two="T = 20.0, C = 100.0, QI = QLD",
        sink="COND * 10.0, C = 1.0D12",
        status=status,
        link="0.02 * T9",
        initial=("KTAB(1) = 0", f"CALL STATST('N9', '{first}')"),
        variables1=(
            *("IF (KTAB(1) .EQ. 1) THEN", f"QLD = {seen}", "KTAB(1) = 0", "ENDIF"),
            *("IF (STEPCT .EQ. 1 .AND. NK .EQ. 3) THEN", *switch, "ENDIF"),
        ),
        execution=TRANSIENT,
        iteration=iteration,
    )
    expected = 1.0 if then == "D" and seen != "QI1" else SEEN[seen]
    assert np.asarray(result.solutions["transient"].QI.values)[-1, 1] == pytest.approx(expected)


def test_a_conductor_is_the_mean_of_a_table_between_its_temperatures(tmp_path: Path) -> None:
    # 0.1 times the integral of the table from 0 to T is the load, 5 W: 20 to 10 degC, 30 to 20.
    result = _run(
        tmp_path,
        hot="T = 2.0, C = 100.0, QI = QLD",
        variables1=("GL(1, 9) = 0.1D0 * CNDFN3(T1, T9, TVC)",),
    )
    assert _deg_c(result)[0, 0] == pytest.approx(20.0)


@pytest.mark.parametrize("status", ["B", "D"])
def test_a_boundary_temperature_follows_the_converged_step(tmp_path: Path, status: str) -> None:
    """A quarter of the hot node's at each time, also of a node that a block made a boundary."""
    given: dict[str, Any] = {"sink": "T1 * 0.25, C = 100.0", "status": status}
    initial = ("CALL STATST('N9', 'B')",)
    found = _deg_c(_run(tmp_path, initial=initial, execution=TRANSIENT, **given), "transient")
    assert found[1:, 2] == pytest.approx(0.25 * found[1:, 0], abs=1e-6)
    assert found[-1, 0] < 19.0


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
def test_an_entity_above_one_with_a_fixed_expression_reads_what_was_assigned_to_it(
    tmp_path: Path, iteration: str
) -> None:
    """QI2 is 9 W until the end of $VARIABLES1, where it is 6 W again, after QI1."""
    result = _run(
        tmp_path,
        hot="T = 20.0, C = 100.0, QI = QI2 * 0.5",
        two="T = 20.0, C = 100.0, QI = NK * 2.0",
        variables1=("QI2 = 9.0D0",),
        iteration=iteration,
    )
    assert _deg_c(result)[-1, :2] == pytest.approx([9.0, 12.0])


#: On below 7 deg C, and off when it is defined.
ON_THE_SINK = (
    "CALL HEATER_DEFINE('H1', 'SINK', 7.0D0, 8.0D0, 1, 'TWO', 0, 0, 10.0D0, 0, "
    "1.0D0, 1.0D0, 1, 0, 1, 1.0D0, 1.0D0, 0.0D0)"
)


@pytest.mark.parametrize(("sink", "first"), [("5.0", 10.0), ("QLD", 0.0), ("NK * 1.0", 0.0)])
def test_a_heater_has_its_initial_state_until_there_is_something_to_measure(
    tmp_path: Path, sink: str, first: float
) -> None:
    """A temperature by an expression has no value in the first $VARIABLES1."""
    result = _run(tmp_path, sink=sink, initial=(ON_THE_SINK,), execution=TRANSIENT)
    loads = np.asarray(result.solutions["transient"].QI.values)[:, 1]
    assert loads == pytest.approx([first, 10.0, 10.0, 10.0])


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
def test_a_heater_measures_what_the_statements_of_the_block_would(
    tmp_path: Path, iteration: str
) -> None:
    """A sink that goes 5, 10, 15 deg C, by its expression: the heater reads the one before."""
    given: dict[str, Any] = {
        "sink": "QLD",
        "execution": TRANSIENT,
        "variables2": ("QLD = QLD + 5.0D0",),
        "iteration": iteration,
    }
    heater = (
        "CALL HEATER_DEFINE('H1', 'SINK', 7.0D0, 8.0D0, 1, 'TWO', 0, 0, 10.0D0, 0, "
        "1.0D0, 1.0D0, 1, 1, 1, 1.0D0, 1.0D0, 0.0D0)"
    )
    own = ("QI2 = 0.0D0", "IF (T9 .LT. 7.0D0) QI2 = 10.0D0")
    found = _deg_c(_run(tmp_path, initial=(heater,), **given), "transient")
    expected = _deg_c(_run(tmp_path, variables1=own, **given), "transient")
    assert found == pytest.approx(expected, abs=1e-9)
    late = [(12.5, 12.5), (15.0, 5.0), (7.5, 7.5)]
    assert found[:, 1] == pytest.approx(_ends(20.0, late), abs=1e-7)


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
@pytest.mark.parametrize(
    ("routine", "written"),
    [
        ("GETGL(CURRENT, D1, D9)", "GL(1, 9)"),
        ("FLUXL(D9, D9, D1, D1)", "GL(1, 9) * (T1 - T9)"),
        ("FLUXGL('SINK', CURRENT, 'HOT', CURRENT)", "GL(1, 9) * (T1 - T9)"),
    ],
)
def test_a_library_routine_reads_what_the_statements_would(
    tmp_path: Path, iteration: str, routine: str, written: str
) -> None:
    """A conductor and a sink that change with T1 and with time, as the block before left them."""
    given: dict[str, Any] = {
        "link": "0.5 + 0.01 * T1",
        "sink": "QLD",
        "execution": TRANSIENT,
        "variables2": ("QLD = QLD + 5.0D0",),
        "iteration": iteration,
    }
    found, expected = (
        _deg_c(_run(tmp_path, variables1=(f"QI2 = 3.0D0 * {power}",), **given), "transient")
        for power in (routine, written)
    )
    assert found == pytest.approx(expected, abs=1e-9)
    assert abs(expected[-1, 1] - 20.0) > 1.0


@pytest.mark.parametrize(
    ("hot", "variables1", "power"),
    [
        ("QI = QLD", ("QI1 = 20.0D0",), 5.0),
        ("QI = QLD", ("QLD = 8.0D0", "QI1 = 20.0D0"), 8.0),
        ("QI = QLD", ("GENMOR", "QI1 = 20.0D0"), 20.0),
        ("QI = QLD", ("GENMOR", "QI1 = QI1 * 3.0D0"), 15.0),
        ("QI = QLD", ("QLD = 8.0D0", "GENMOR", "QLD = 9.0D0"), 8.0),
        ("QI = QLD", ("CALL SETNDR('HOT', 'QI', 20.0D0, CURRENT)",), 5.0),
        ("QI = NK * 2.0", ("QI1 = 20.0D0",), 6.0),
        ("QI = NK * 2.0", ("GENMOR", "QI1 = 20.0D0"), 20.0),
        ("QI = 4.0 * 2.0", ("QI1 = 20.0D0",), 20.0),  # A number, and no expression to repeat.
    ],
)
def test_an_expression_has_the_last_word_where_esatan_evaluates_it(
    tmp_path: Path, hot: str, variables1: tuple[str, ...], power: float
) -> None:
    result = _run(tmp_path, hot=f"T = 20.0, C = 100.0, {hot}", variables1=variables1)
    assert _deg_c(result)[-1] == pytest.approx([power / 0.5, 0.0, 0.0], abs=1e-7)


@pytest.mark.parametrize("link", ["COND", "COND + 0.001 * (T1 - T1)"])
def test_the_expression_of_a_conductor_has_it_too(tmp_path: Path, link: str) -> None:
    result = _run(tmp_path, link=link, variables1=("GL(1, 9) = 4.0D0",))
    assert _deg_c(result)[-1, 0] == pytest.approx(5.0 / 0.5)
    result = _run(tmp_path, link=link, variables1=("GENMOR", "GL(1, 9) = 4.0D0"))
    assert _deg_c(result)[-1, 0] == pytest.approx(5.0 / 4.0)


@pytest.mark.parametrize("power", ["QLD", "NK * 1.0", "QLD + 0.0 * T1"])
@pytest.mark.parametrize("variables1", [{}, {"variables1": ("CONTINUE",)}])
def test_a_value_assigned_between_the_steps_does_not_last(
    tmp_path: Path, power: str, variables1: dict[str, Any]
) -> None:
    """$VARIABLES2 leaves it for the results, and the next step computes the expression."""
    given: dict[str, Any] = {
        "hot": f"T = 20.0, C = 100.0, QI = {power}",
        "execution": TRANSIENT,
        **variables1,
    }
    plain = _run(tmp_path, **given)
    result = _run(tmp_path, **given, variables2=("QI1 = 9.0D0",))
    assert _deg_c(result, "transient") == pytest.approx(_deg_c(plain, "transient"), abs=1e-9)
    assert result.solutions["transient"].QI.values[1:, 0] == pytest.approx([9.0] * 3)
    # What its own data are given does last.
    result = _run(tmp_path, **given, variables2=("QLD = QLD + 1.0D0",))
    changed = _deg_c(result, "transient")[-1, 0] - _deg_c(plain, "transient")[-1, 0]
    assert (changed > 0.1) == ("QLD" in power)


def test_data_changed_after_the_statements_wait_for_the_next_block(tmp_path: Path) -> None:
    """ESATAN has already evaluated the expression that reads them."""
    given = ("GENMOR", "QLD = QLD + 1.0D0", "QI2 = QLD")
    loads = _run(tmp_path, execution=TRANSIENT, variables1=given).solutions["transient"].QI
    assert loads.values[1:, 1] == pytest.approx(loads.values[1:, 0] + 1.0)
    given = ("QLD = 8.0D0", "GENMOR", "QLD = 9.0D0")
    assert _deg_c(_run(tmp_path, variables1=given))[-1, 0] == pytest.approx(16.0)


def test_genmor_after_a_step_evaluates_the_expressions(tmp_path: Path) -> None:
    given = ("QI1 = 9.0D0", "QLD = 7.0D0", "GENMOR", "QI2 = QI1 + 1.0D0")
    loads = _run(tmp_path, execution=TRANSIENT, variables2=given).solutions["transient"].QI
    assert loads.values[1:, :2] == pytest.approx(np.tile([7.0, 8.0], (3, 1)))


def test_the_statements_read_what_the_block_before_left(tmp_path: Path) -> None:
    """QLD grows by one at each $VARIABLES1, so the value read is one less than the new one."""
    counted: tuple[str, ...] = ("QLD = QLD + 1.0D0", "QI2 = QI1")
    loads = _run(tmp_path, execution=TRANSIENT, variables1=counted).solutions["transient"].QI
    assert loads.values[1:, 1] == pytest.approx(loads.values[1:, 0] - 1.0)
    counted = ("QLD = QLD + 1.0D0", "GENMOR", "QI2 = QI1")
    loads = _run(tmp_path, execution=TRANSIENT, variables1=counted).solutions["transient"].QI
    assert loads.values[1:, 1] == pytest.approx(loads.values[1:, 0])


@pytest.mark.parametrize(
    ("hot", "blocks", "expected"),
    [
        ("TAB(1)", {}, 30.0),
        ("QLD * 2.0", {"initial": ("QLD = 7.0D0",)}, 14.0),
        ("QLD * 2.0", {"variables1": ("QLD = 7.0D0",)}, 14.0),
        ("QLD * 2.0", {"initial": ("QLD = 7.0D0", "GENMOR", "QLD = 8.0D0")}, 14.0),
        ("QLD * 2.0", {"variables2": ("QLD = 7.0D0",)}, 10.0),  # The solution has started.
        ("TAB(1)", {"initial": ("TAB(1) = 7.0D0",)}, 7.0),
        ("KTAB(NK - 1) * 1.0", {"initial": ("KTAB(1) = 9", "NK = 2")}, 9.0),
        ("NK * 2.0", {"initial": ("NK = 4",)}, 8.0),
        ("T2 + QLD", {}, 25.0),
        ("T2 + QLD", {"initial": ("T2 = 40.0D0",)}, 45.0),
        ("QLD * 2.0", {"initial": ("T1 = 33.0D0",)}, 33.0),
        ("QLD * 2.0", {"initial": ("T1 = 33.0D0", "GENMOR")}, 33.0),
        ("QLD * 2.0", {"subroutines": ("SUBROUTINE UNUSED", "QLD = 7.0D0", "END")}, 10.0),
    ],
)
def test_an_initial_temperature_is_computed_when_the_solution_starts(
    tmp_path: Path, hot: str, blocks: dict[str, Any], expected: float
) -> None:
    """With what the blocks have left by then, unless one gave the node a temperature."""
    result = _run(tmp_path, hot=f"T = {hot}, C = 100.0", execution=TRANSIENT, **blocks)
    found = _deg_c(result, "transient")
    assert found[0, 0] == pytest.approx(expected)
    # Once: from there the node cools with its own time constant (Crank-Nicolson).
    step = (100.0 / 60.0 - 0.25) / (100.0 / 60.0 + 0.25)
    assert found[:, 0] == pytest.approx(expected * step ** np.arange(4), abs=1e-7)


@pytest.mark.parametrize("block", ["initial", "variables1"])
def test_a_boundary_temperature_follows_its_expression(tmp_path: Path, block: str) -> None:
    given: dict[str, Any] = {block: ("QLD = 6.0D0",)}
    result = _run(tmp_path, sink="QLD * 2.0", **given)
    assert _deg_c(result)[-1] == pytest.approx([12.0 + 6.0 / 0.5, 12.0, 12.0])


def _after(minute: int, *lines: str) -> tuple[str, ...]:
    """``lines`` at the end of the step that ends then."""
    time = f"TIMEN .GT. {minute * 60 - 10}.0D0 .AND. TIMEN .LT. {minute * 60 + 10}.0D0"
    return (f"IF ({time}) THEN", *lines, "END IF")


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
def test_the_temperature_of_a_node_made_a_boundary_is_its_expression(
    tmp_path: Path, iteration: str
) -> None:
    """The expression was the initial value; a node made diffusive again goes on from there."""
    variables2 = (
        *_after(1, "CALL STATST('N1', 'B')"),
        *_after(3, "CALL STATST('N1', 'D')"),
        "QLD = QLD + 1.0D0",
    )
    result = _run(
        tmp_path,
        hot="T = QLD * 4.0, C = 100.0, QI = 3.0",
        two="T = 20.0, C = 100.0, QI = T1 * 0.1",
        execution=("TIMEND = 240.0D0", *TRANSIENT[1:]),
        variables2=variables2,
        iteration=iteration,
    )
    first, second = _deg_c(result, "transient")[:, 0], result.solutions["transient"].QI.values[:, 1]
    assert first[[0, 2, 3]] == pytest.approx([20.0, 24.0, 28.0])
    assert second[2:4] == pytest.approx([2.4, 2.8])
    for start, end in ((0, 1), (3, 4)):
        mean = (first[start] + first[end]) / 2.0
        assert 100.0 * (first[end] - first[start]) / 60.0 == pytest.approx(3.0 - 0.5 * mean)


@pytest.mark.parametrize("sink", ["QLD * 2.0", "NK * 2.0"])
def test_the_expression_of_a_boundary_node_made_diffusive_rests(tmp_path: Path, sink: str) -> None:
    variables2 = (
        *_after(1, "CALL STATST('N9', 'D')"),
        *_after(3, "CALL STATST('N9', 'B')"),
        "QLD = QLD + 1.0D0",
    )
    result = _run(
        tmp_path,
        sink=f"{sink}, C = 200.0",
        execution=("TIMEND = 240.0D0", *TRANSIENT[1:]),
        variables2=variables2,
    )
    found = _deg_c(result, "transient")
    given = [10.0, 10.0, 16.0] if "QLD" in sink else [6.0, 6.0, 6.0]
    assert found[[0, 1, 4], 2] == pytest.approx(given)
    for start in (1, 2):
        mean = (found[start] + found[start + 1]) / 2.0
        flow = 0.5 * (mean[0] - mean[2]) + 0.5 * (mean[1] - mean[2])
        assert 200.0 * (found[start + 1, 2] - found[start, 2]) / 60.0 == pytest.approx(flow)


def test_a_status_set_before_the_solution_decides_what_the_expression_is(tmp_path: Path) -> None:
    given: tuple[str, ...] = ("CALL STATST('N1', 'B')", "QLD = 8.0D0")
    result = _run(tmp_path, hot="T = QLD * 4.0, C = 100.0", initial=given)
    assert _deg_c(result)[-1] == pytest.approx([32.0, 0.0, 0.0], abs=1e-7)
    given = ("CALL STATST('N9', 'D')", "CALL STATST('N1', 'B')", "QLD = 8.0D0")
    result = _run(tmp_path, hot="T = QLD * 4.0, C = 100.0", sink="QLD, C = 200.0", initial=given)
    assert _deg_c(result)[-1] == pytest.approx([32.0, 32.0, 32.0], abs=1e-6)


# -- submodels ---------------------------------------------------------------------------

#: Each of the three nodes has 0.5 W/K to the sink; the links between them pass nothing here.
TREE = """\
$MODEL TOP
$MODEL PANEL
$MODEL LEAF
$NODES
D1 = 'TIP', T = {leaf_t}, C = 100.0, QI = {leaf_q};
$CONDUCTORS
$CONSTANTS
$REAL
QLE = 7.0;{leaf_blocks}
$ENDMODEL LEAF
$NODES
D1 = 'SKIN', T = 20.0, C = 100.0, QI = {panel_q};
D2 = 'RIB', T = 20.0, C = 100.0, QI = 3.0;
$CONDUCTORS{panel_link}
$CONSTANTS
$REAL
QLD = 5.0;{panel_blocks}
$ENDMODEL PANEL
$NODES
D1 = 'HOT', T = 20.0, C = 100.0, QI = QMA;
B9 = 'SINK', T = 0.0;
$CONDUCTORS
GL(1, 9) = 0.5; GL(PANEL:1, 9) = 0.5; GL(PANEL:2, 9) = 0.5; GL(PANEL:LEAF:1, 9) = 0.5;{main_link}
$CONSTANTS
$REAL
QMA = 1.0;
$CONTROL
RELXCA = 1.0D-10; NLOOP = 5000;
$EXECUTION
{execution}{main_blocks}
$ENDMODEL TOP
"""


def _tree(
    folder: Path,
    *,
    leaf: tuple[str, ...] = (),
    panel: tuple[str, ...] = (),
    main: tuple[str, ...] = (),
    execution: tuple[str, ...] = STEADY,
    **data: str,
) -> list[float]:
    """The last temperatures of HOT, PANEL:1, PANEL:2 and PANEL:LEAF:1, by $VARIABLES1."""
    names = {"leaf_t": "20.0", "leaf_q": "QLE", "panel_q": "QLD", "panel_link": "", "main_link": ""}
    tree = TREE.replace("QLD = 5.0;", f"QLD = 5.0;{data.pop('panel_constants', '')}")
    names |= data
    blocks = {
        f"{name}_blocks": _blocks({"VARIABLES1": lines}) if lines else ""
        for name, lines in (("leaf", leaf), ("panel", panel), ("main", main))
    }
    text = tree.format(**names, **blocks, execution=fixed_form(*execution))
    deck = folder / "tree.d"
    deck.write_text(text, encoding="latin-1")
    result = run(deck)
    head = (result.directory / "tree_steady_T.csv").read_text(encoding="utf-8").splitlines()
    found = dict(zip(head[0].split(","), head[-1].split(","), strict=True))
    return [float(found[name]) for name in ("T1", "T:panel:1", "T:panel:2", "T:panel__leaf:1")]


def test_a_model_above_has_the_last_word_over_an_expression(tmp_path: Path) -> None:
    """Of its own block, and not of the submodel's: that runs first, with its data blocks'."""
    own = _tree(tmp_path, panel=("QI1 = 9.0D0",), leaf=("QI1 = 9.0D0",), main=("QI1 = 9.0D0",))
    assert own == pytest.approx([2.0, 10.0, 6.0, 14.0])
    above = _tree(tmp_path, main=("QI:PANEL:1 = 9.0D0",), panel=("QI:LEAF:1 = 4.0D0",))
    assert above == pytest.approx([2.0, 18.0, 6.0, 8.0])
    both = _tree(
        tmp_path,
        leaf=("QLE = 1.0D0",),
        panel=("QI:LEAF:1 = QI:LEAF:1 * 2.0D0",),
        main=("QI:PANEL:LEAF:1 = QI:PANEL:LEAF:1 + 3.0D0",),
    )
    assert both == pytest.approx([2.0, 10.0, 6.0, 10.0])


def test_the_expressions_of_a_submodel_without_statements_are_evaluated_too(
    tmp_path: Path,
) -> None:
    """PANEL has no $VARIABLES1: its 10 W - 0.5 W/K * T1 balance the sink's 0.5 W/K at 10 deg C."""
    main = ("QI1 = 1.0D0", "QI:PANEL:2 = QI:PANEL:1")
    found = _tree(tmp_path, panel_q="10.0 - 0.5 * T1", main=main)
    assert found == pytest.approx([2.0, 10.0, 10.0, 14.0])


@pytest.mark.parametrize("genmor", [False, True])
def test_the_expression_of_a_conductor_belongs_to_the_model_that_has_it(
    tmp_path: Path, genmor: bool
) -> None:
    """A link of 1 W/K, or of 1000 where the assignment comes after GENMOR."""
    before = ("GENMOR",) if genmor else ()

    def pair(link: float, first: float, second: float) -> list[float]:
        return list(np.linalg.solve([[0.5 + link, -link], [-link, 0.5 + link]], [first, second]))

    link = 1000.0 if genmor else 1.0
    found = _tree(
        tmp_path,
        main_link=" GL(PANEL:1, PANEL:2) = QMA * 1.0;",
        main=(*before, "GL(PANEL:1, PANEL:2) = 1000.0D0"),
    )
    assert found[1:3] == pytest.approx(pair(link, 5.0, 3.0))
    found = _tree(
        tmp_path,
        panel_link="\nGL(1, LEAF:1) = QLD * 0.2;",
        panel=(*before, "GL(1, LEAF:1) = 1000.0D0"),
    )
    assert [found[1], found[3]] == pytest.approx(pair(link, 5.0, 7.0))


def test_the_initial_temperature_of_a_submodel_uses_its_own_constants(tmp_path: Path) -> None:
    found = TREE.format(
        leaf_t="QLE * 2.0",
        leaf_q="0.0",
        panel_q="0.0",
        panel_link="",
        main_link="",
        leaf_blocks=_blocks({"INITIAL": ("QLE = 11.0D0",)}),
        panel_blocks="",
        main_blocks="",
        execution=fixed_form(*TRANSIENT),
    )
    deck = tmp_path / "tree.d"
    deck.write_text(found, encoding="latin-1")
    start = np.asarray(run(deck).solutions["transient"].T.values)[0] - TABS
    assert 22.0 in start.round(9).tolist()


def test_conductors_of_two_models_between_the_same_nodes(tmp_path: Path) -> None:
    """The part given by an expression is evaluated with its model; two of them may not be."""
    once = ("IF (LOOPCT .EQ. 0) THEN", "GENMOR", "ENDIF", "QLD = 40.0D0")

    def pair(link: float) -> list[float]:
        return list(np.linalg.solve([[0.5 + link, -link], [-link, 0.5 + link]], [5.0, 3.0]))

    data: dict[str, Any] = {
        "panel_link": "\nGL(1, 2) = 0.2 * QLD;",
        "main_link": " GL(PANEL:1, PANEL:2) = 1.0;",
    }
    assert _tree(tmp_path, panel=once, **data)[1:3] == pytest.approx(pair(2.0))
    data["main_link"] = " GL(PANEL:1, PANEL:2) = QMA * 3.0;"
    assert _tree(tmp_path, **data)[1:3] == pytest.approx(pair(4.0))
    data["main"] = ("QI:PANEL:2 = 0.6D0 * QI:PANEL:1",)
    assert _tree(tmp_path, **data)[1:3] == pytest.approx(pair(4.0))
    for submodel, block, link in (
        ("panel", once, "QMA * 3.0"),
        ("main", ("PANEL:QLD = 5.0D0",), "QMA * 3.0"),
        ("main", ("QI:PANEL:1 = 9.0D0",), "QI:PANEL:1 * 0.6"),
        ("main", ("CALL SETNDR('SKIN', 'QI', 9.0D0, CURRENT)",), "QI:PANEL:1 * 0.6"),
        ("main", ("CALL STATST('N1', 'B')",), "T:PANEL:1 * 0.1"),
        ("main", ("QI9(1) = 9.0D0",), "QI:PANEL:1 * 0.6"),
        ("main", ("CALL SETGL(CURRENT, 1, 9, 2.0D0)",), "GL(1, 9) * 0.6"),
        ("main", ("CALL FETCHT(CURRENT)",), "T:PANEL:1 * 0.1"),
    ):
        data |= {"panel": (), "main": (), submodel: block}
        data["main_link"] = f" GL(PANEL:1, PANEL:2) = {link};"
        with pytest.raises(DeckNotSupportedError, match="by an expression in two models"):
            _tree(tmp_path, **data)


def test_a_heater_on_a_node_of_a_submodel_is_refused_before_solving(tmp_path: Path) -> None:
    heater = ON_THE_SINK.replace("'TWO'", "'SKIN'")
    with pytest.raises(DeckNotSupportedError, match="selects nodes of a submodel"):
        _tree(tmp_path, execution=(heater, *STEADY))


def test_the_initial_temperature_of_a_submodel_is_computed_with_its_first_statements(
    tmp_path: Path,
) -> None:
    """After what its own $VARIABLES1 changes, and before that of the model above runs."""
    for blocks, start in (
        ({"leaf_blocks": _blocks({"VARIABLES1": ("QLE = 12.0D0",)})}, 24.0),
        ({"panel_blocks": _blocks({"VARIABLES1": ("LEAF:QLE = 12.0D0",)})}, 14.0),
    ):
        names = {"leaf_t": "QLE * 2.0", "leaf_q": "0.0", "panel_q": "0.0"}
        names |= dict.fromkeys(
            ("panel_link", "main_link", "leaf_blocks", "panel_blocks", "main_blocks"), ""
        )
        text = TREE.format(**names | blocks, execution=fixed_form(*TRANSIENT))
        deck = tmp_path / "tree.d"
        deck.write_text(text, encoding="latin-1")
        found = np.asarray(run(deck).solutions["transient"].T.values)[0] - TABS
        assert start in found.round(9).tolist()


# -- constants computed from others ------------------------------------------------------

DERIVED = "\n$REAL\nQTW = QLD * 2.0; QPL = QTW + 1.0;"
OF_DERIVED: dict[str, Any] = {"constants": DERIVED, "hot": "T = 20.0, C = 100.0, QI = QTW"}
OF_DERIVED["two"] = "T = 20.0, C = 100.0, QI = QPL"


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
def test_a_constant_computed_from_another_follows_it(tmp_path: Path, iteration: str) -> None:
    """QTW = 2 QLD and QPL = QTW + 1, whatever block gives QLD its value."""
    execution = (*STEADY, "QTW = 7.0D0", *STEADY, "QLD = 20.0D0", *STEADY)
    result = _run(
        tmp_path,
        initial=("QLD = 10.0D0",),
        execution=execution,
        iteration=iteration,
        **OF_DERIVED,
    )
    expected = [[40.0, 42.0, 0.0], [40.0, 42.0, 0.0], [80.0, 82.0, 0.0]]
    assert _deg_c(result) == pytest.approx(np.array(expected), abs=1e-5)


def test_a_constant_computed_from_one_that_variables1_changes(tmp_path: Path) -> None:
    result = _run(tmp_path, variables1=("QLD = 10.0D0",), **OF_DERIVED)
    assert _deg_c(result)[-1] == pytest.approx([40.0, 42.0, 0.0], abs=1e-5)
    # From a temperature: QLD = 0.1 T1 gives 0.2 T1 of the 0.5 T1 the sink takes; with 9 W more, 30.
    hot = "T = 20.0, C = 100.0, QI = QTW + 9.0"
    result = _run(tmp_path, variables1=("QLD = 0.1D0 * T1",), **{**OF_DERIVED, "hot": hot})
    assert _deg_c(result)[-1] == pytest.approx([30.0, 14.0, 0.0], abs=1e-4)


@pytest.mark.parametrize(
    ("variables1", "expected"),
    [
        # The entities are evaluated first and read what the block gave.
        (("QTW = 50.0D0",), [100.0, 22.0]),
        # Where the block says GENMOR, with the constant after them.
        (("GENMOR", "QTW = 50.0D0"), [100.0, 22.0]),
    ],
)
def test_a_value_given_to_a_constant_with_an_expression(
    tmp_path: Path, variables1: tuple[str, ...], expected: list[float]
) -> None:
    result = _run(tmp_path, variables1=variables1, **OF_DERIVED)
    assert _deg_c(result)[-1][:2] == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
def test_a_step_starts_with_the_load_the_constant_had(tmp_path: Path, iteration: str) -> None:
    """10 W hold HOT at 20 deg C, and 30 W come in the second step of 60 s: the step takes the
    mean of the two, 100 / 60 (T - 20) = 20 - 0.5 (20 + T) / 2, so T = 580 / 23.
    """
    variables1 = ("IF (TIMEN .GT. 90.0D0) QLD = 15.0D0",)
    result = _run(
        tmp_path, variables1=variables1, execution=TRANSIENT, iteration=iteration, **OF_DERIVED
    )
    found = _deg_c(result, "transient")[:3, 0]
    assert found == pytest.approx([20.0, 20.0, 580.0 / 23.0], abs=1e-5)


@pytest.mark.parametrize(
    ("change", "gain"),
    [("QLD = 0.0D0\n      IF (T1 .LT. 17.0D0) QLD = 15.0D0", None), ("QLD = 0.1D0 * T1", 0.1)],
)
def test_the_rounds_of_a_step_read_the_constant_of_the_round_before(
    tmp_path: Path, change: str, gain: float | None
) -> None:
    """ESATAN's iteration has three rounds in a step, and each load is the one before's."""

    def load(temperature: float) -> float:
        given = 15.0 * (temperature < 17.0) if gain is None else gain * temperature
        return 2.0 * given

    rate, expected = 100.0 / 60.0, [20.0]
    kept = load(20.0)
    for _ in range(3):
        old = expected[-1]
        first, kept = kept, load(old)
        guess = (rate * old + first) / (rate + 0.5)
        half = rate * old + 0.5 * (first - 0.5 * old)
        for _ in range(2):
            now, kept = kept, load(guess)
            guess = (half + 0.5 * now) / (rate + 0.25)
        expected.append(guess)
    result = _run(
        tmp_path,
        variables1=(change,),
        execution=TRANSIENT,
        iteration="esatan",
        **OF_DERIVED,
    )
    assert _deg_c(result, "transient")[:, 0] == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("iteration", ["direct", "esatan"])
def test_a_value_given_before_a_transient_is_its_first_load(tmp_path: Path, iteration: str) -> None:
    execution = ("QTW = 7.0D0", *TRANSIENT)
    result = _run(tmp_path, execution=execution, iteration=iteration, **OF_DERIVED)
    loads = np.asarray(result.solutions["transient"].QI.values)[:, 0]
    assert loads == pytest.approx([7.0, 10.0, 10.0, 10.0])


def test_the_case_of_a_name_does_not_count_in_a_constant(tmp_path: Path) -> None:
    constants = "\n$REAL\nQtw = qld * 2.0; qpl = QTW + 1.0;"
    execution = ("QLD = 10.0D0", *STEADY)
    result = _run(tmp_path, execution=execution, **(OF_DERIVED | {"constants": constants}))
    assert _deg_c(result)[-1] == pytest.approx([40.0, 42.0, 0.0], abs=1e-5)
    with pytest.raises(DeckNotSupportedError, match=r"NK is changed .* and NTW"):
        _run(
            tmp_path,
            constants="\nNTW = nk * 2;",
            hot="T = 20.0, C = 100.0, QI = NTW / 4 * QLD",
            execution=("NK = 9", *STEADY),
        )


def test_a_constant_without_a_value_stops_only_what_reads_it(tmp_path: Path) -> None:
    given = {"constants": "\n$REAL\nRES = 1.0 / QLD;", "execution": ("QLD = 0.0D0", *STEADY)}
    hot = "T = 20.0, C = 100.0, QI = QLD + 5.0"
    assert _deg_c(_run(tmp_path, hot=hot, **given))[-1][0] == pytest.approx(10.0, abs=1e-5)
    readers: tuple[dict[str, Any], ...] = (
        {"hot": "T = 20.0, C = 100.0, QI = RES"},
        {"hot": hot, "variables2": ("QLD = RES",)},
        {"hot": hot, "constants": given["constants"] + " RTW = RES * 2.0;"},
    )
    for reader in readers:
        with pytest.raises(OpsRuntimeError, match="'RES': its expression has no value now"):
            _run(tmp_path, **(given | reader))


def test_the_constant_of_a_submodel_computed_from_another(tmp_path: Path) -> None:
    data: dict[str, Any] = {"panel_constants": " QTW = QLD * 2.0;", "panel_q": "QTW"}
    assert _tree(tmp_path, **data) == pytest.approx([2.0, 20.0, 6.0, 14.0])
    blocks: tuple[dict[str, Any], ...] = (
        {"panel": ("QLD = 8.0D0",)},
        {"main": ("PANEL:QLD = 8.0D0",)},
    )
    for block in blocks:
        assert _tree(tmp_path, **block, **data) == pytest.approx([2.0, 32.0, 6.0, 14.0])


@pytest.mark.parametrize(
    ("constants", "hot", "change", "stale"),
    [
        ("\nNTW = NK * 2;", "QI = NTW / 4 * QLD", "NK = 9", "NTW"),
        ("\n$CONTROL\nDTIMEI = QLD * 2.0;", "QI = QLD", "QLD = 9.0D0", "DTIMEI"),
        ("\n$REAL\nQST = STEFAN * 1.0D8;", "QI = QST", "STEFAN = 5.0D-8", "QST"),
    ],
)
def test_a_constant_that_cannot_follow_is_refused(
    tmp_path: Path, constants: str, hot: str, change: str, stale: str
) -> None:
    name = change.partition(" ")[0]
    hot = f"T = 20.0, C = 100.0, {hot}"
    _run(tmp_path, constants=constants, hot=hot)
    with pytest.raises(DeckNotSupportedError, match=f"{name} is changed .* and {stale}"):
        _run(tmp_path, constants=constants, hot=hot, execution=(change, *STEADY))


@pytest.mark.parametrize(
    ("constants", "change", "message"),
    [
        (
            "\n$CONTROL\nDTIMEI = QLD * 2.0;",
            "DTIMEI = 5.0D0",
            "DTIMEI is changed .* not last",
        ),
        ("\n$CONTROL\nTIMEN = 0.0;\n$REAL\nQAT = TIMEN * 0.1;", "", "QAT is computed from TIMEN"),
    ],
)
def test_a_constant_the_run_would_leave_behind_is_refused(
    tmp_path: Path, constants: str, change: str, message: str
) -> None:
    execution = (change, *STEADY) if change else STEADY
    with pytest.raises(DeckNotSupportedError, match=message):
        _run(tmp_path, constants=constants, execution=execution)


# -- what is said before solving ---------------------------------------------------------


def test_a_variable_nobody_gives_a_value_is_reported_before_solving(tmp_path: Path) -> None:
    with pytest.raises(DeckNotSupportedError, match="WATTS has no value") as caught:
        _run(tmp_path, variables1=("QI1 = WATTS * 2.0D0",))
    assert [problem.allow for problem in caught.value.problems] == [None]
    # A value it may get, in a branch or from a routine, is seen as the run goes.
    given: tuple[str, ...] = ("IF (LOOPCT .GE. -9) WATTS = 4.0D0", "GENMOR", "QI1 = WATTS")
    assert _deg_c(_run(tmp_path, variables1=given))[-1, 0] == pytest.approx(8.0)
    routine = ("SUBROUTINE GIVE(X)", "DOUBLE PRECISION X", "X = 4.0D0", "END")
    given = ("DOUBLE PRECISION WATTS", "CALL GIVE(WATTS)", "GENMOR", "QI1 = WATTS")
    found = _run(tmp_path, subroutines=routine, variables1=given)
    assert _deg_c(found)[-1, 0] == pytest.approx(8.0)


@pytest.mark.parametrize(
    ("before", "refused"),
    [
        (("METHOD = 1", "CALL SOLVFM", "METHOD = 0"), False),
        (("METHOD = 1", "CALL SOLVFM"), True),
        (("METHOD = 0", "METHOD = 1"), True),
    ],
)
def test_a_control_constant_counts_as_it_is_when_the_transient_starts(
    tmp_path: Path, before: tuple[str, ...], refused: bool
) -> None:
    execution = (*before, *TRANSIENT)
    if refused:
        with pytest.raises(DeckNotSupportedError, match="METHOD"):
            _run(tmp_path, execution=execution)
        return
    assert _deg_c(_run(tmp_path, execution=execution), "transient").shape == (4, 3)


def test_a_transient_in_a_loop_that_always_runs_is_checked_first(tmp_path: Path) -> None:
    loop = ("DO 10 K = 1, {}", "CALL SLCRNC", "10| CONTINUE")
    with pytest.raises(DeckNotSupportedError, match="TIMEND"):
        _run(tmp_path, execution=("CALL SOLVFM", loop[0].format(2), *loop[1:]))
    result = _run(tmp_path, execution=("CALL SOLVFM", loop[0].format(0), *loop[1:]))
    assert _deg_c(result)[-1, 0] == pytest.approx(10.0)


def test_an_output_of_a_library_routine_is_a_change_of_the_model(tmp_path: Path) -> None:
    """The table of a conductor's expression would keep the value of the deck."""
    with pytest.raises(DeckNotSupportedError, match="KTAB is changed by"):
        _run(
            tmp_path,
            hot="T = 20.0, C = 100.0 * KTAB(1), QI = QLD",
            variables1=("CALL THRMST(T1, 30.0D0, 10.0D0, KTAB(1))",),
        )


# -- arrays given to a routine -------------------------------------------------------------


@pytest.mark.parametrize(
    ("call", "routine", "expected"),
    [
        ("CALL PICK(TAB(2), X)", ("DOUBLE PRECISION A(2), X", "X = A(1)"), 1.0),
        ("CALL PICK(TAB(1), X)", ("DOUBLE PRECISION A(0:1), X", "X = A(1) + A(0)"), 31.0),
        ("CALL PICK(TAB(1), X)", ("DIMENSION A(2)", "A(2) = 4.0D0", "X = 0.0D0"), 4.0),
    ],
)
def test_an_element_starts_a_routines_array(
    tmp_path: Path, call: str, routine: tuple[str, ...], expected: float
) -> None:
    """The elements after it, in the order they are stored, and what is written to them stays."""
    result = _run(
        tmp_path,
        hot="T = 20.0, C = 100.0",
        subroutines=("SUBROUTINE PICK(A, X)", *routine, "END"),
        variables1=(
            *("DOUBLE PRECISION X", "TAB(2) = 1.0D0", call, "QI1 = X"),
            "IF (X .EQ. 0.0D0) QI1 = TAB(2)",
        ),
    )
    assert _deg_c(result)[-1, 0] == pytest.approx(expected / 0.5)


@pytest.mark.parametrize(
    ("call", "routine", "expected"),
    [
        ("CALL PICK(QLD, X)", ("DOUBLE PRECISION A(1), X", "X = A(1)", "A(1) = 1.0D0"), 6.0),
        ("CALL PICK(W, X)", ("DOUBLE PRECISION A, X", "X = A", "A = 1.0D0"), 5.0),
        ("CALL PICK(W, X)", ("DOUBLE PRECISION A, X", "CALL INNER(A, X)"), 7.0),
    ],
)
def test_a_value_and_an_array_are_passed_for_each_other(
    tmp_path: Path, call: str, routine: tuple[str, ...], expected: float
) -> None:
    """A single value is an array's only element, and an array its first for a single value."""
    inner = ("SUBROUTINE INNER(A, X)", "DOUBLE PRECISION A(2), X", "X = A(1) + A(2) - 1.0D0", "END")
    result = _run(
        tmp_path,
        hot="T = 20.0, C = 100.0",
        subroutines=("SUBROUTINE PICK(A, X)", *routine, "END", *inner),
        variables1=(
            *("DOUBLE PRECISION X, W(2)", "QLD = 5.0D0", "W(1) = 4.0D0", "W(2) = 4.0D0"),
            *(call, "QI1 = X + (W(1) - 4.0D0) * 0.0D0"),
            *("IF (W(1) .EQ. 1.0D0) QI1 = X + 1.0D0", "IF (QLD .EQ. 1.0D0) QI1 = X + 1.0D0"),
        ),
    )
    assert _deg_c(result)[-1, 0] == pytest.approx(expected / 0.5)


def test_a_single_value_has_no_second_element(tmp_path: Path) -> None:
    routine = ("SUBROUTINE PICK(A, X)", "DOUBLE PRECISION A(2), X", "X = A(2)", "END")
    block = ("DOUBLE PRECISION X", "CALL PICK(QLD, X)", "QI1 = X")
    with pytest.raises(OpsRuntimeError, match=r"A\(2\) is past the end of .*QLD"):
        _run(tmp_path, subroutines=routine, variables1=block, hot="T = 20.0, C = 100.0")


def test_a_text_may_be_filled_part_by_part(tmp_path: Path) -> None:
    block: tuple[str, ...] = ("CHARACTER*4 S", "S(1:2) = 'AB'", "S(3:4) = 'CD'", "GENMOR")
    result = _run(tmp_path, variables1=(*block, "IF (S .EQ. 'ABCD') QI1 = 7.0D0"))
    assert _deg_c(result)[-1, 0] == pytest.approx(14.0)
    block = (*block[:2], "GENMOR")
    result = _run(tmp_path, variables1=(*block, "IF (S(2:2) .EQ. 'B') QI1 = 7.0D0"))
    assert _deg_c(result)[-1, 0] == pytest.approx(14.0)
    with pytest.raises(OpsRuntimeError, match="before all its characters are given"):
        _run(tmp_path, variables1=(*block, "IF (S .EQ. 'AB') QI1 = 7.0D0"))


def test_the_elements_of_an_array_of_the_model_passed_whole_are_refused(tmp_path: Path) -> None:
    routine = ("SUBROUTINE PICK(A, X)", "DOUBLE PRECISION A(2, 2), X", "X = {}", "END")
    block = ("DOUBLE PRECISION X", "CALL PICK(TBL, X)", "QI1 = X")
    given: dict[str, Any] = {"variables1": block, "hot": "T = 20.0, C = 100.0"}
    lines = tuple(line.format("A(2, 1)") for line in routine)
    with pytest.raises(DeckNotSupportedError, match="TBL") as caught:
        _run(tmp_path, subroutines=lines, **given)
    assert [problem.allow for problem in caught.value.problems] == [
        "elements of a model array passed whole to a routine"
    ]
    # Passed on whole to a library routine it is the array.
    lines = tuple(line.format("INTRP1(0.0D0, A, 1)") for line in routine)
    result = _run(tmp_path, subroutines=lines, **given)
    assert _deg_c(result)[-1, 0] == pytest.approx(12.0)


def test_a_load_that_reads_the_time_has_its_value_at_the_start(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        hot="T = 20.0, C = 100.0, QI = 0.1 * TIMEM",
        execution=("TIMEO = 60.0D0", *TRANSIENT),
    )
    solution = result.solutions["transient"]
    np.testing.assert_allclose(solution.QI.times, [60.0, 120.0, 180.0])
    np.testing.assert_allclose(solution.QI.values[:, 0], [6.0, 12.0, 18.0], rtol=1e-6)
    expected = _ends(20.0, [(6.0, 12.0), (12.0, 18.0)])
    np.testing.assert_allclose(_deg_c(result, "transient")[:, 0], expected, rtol=1e-6)
