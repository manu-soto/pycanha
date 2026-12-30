"""The transient schedule: SLCRNC around pycanha's Crank-Nicolson solver.

The order of calls, counters and times follows ESATAN's rule, built below
for 0 to 600 s, step 100 s, output every 200 s: $VARIABLES1 and $OUTPUTS
once at the start; per step $VARIABLES1 at the start temperatures (LOOPCT 0,
TIMEM the step's start), before the first two iterations of the step's end
(LOOPCT 1 and 2, TIMEM the step's end), $VARIABLES2 once, and $OUTPUTS every
OUTINT.  How many iterations a step takes, and the temperatures in between,
belong to the solver.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import (
    OpsRuntimeError,
    OpsUnsupportedError,
    ThermalModelView,
    ir,
    parse_block,
)
from pycanha.io.esatan.ops.library import Routine
from pycanha.io.esatan.ops.routines import default_library
from pycanha.io.esatan.ops.run import OpsRun

from .blocks import fixed_form
from .test_ops_run import CODATA_STEFAN, TABS, _model

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pycanha.io.esatan.ops.ftypes import Value
    from pycanha.io.esatan.ops.library import CallContext, Library
    from pycanha.io.esatan.ops.storage import CName, FArray, Ref

#: The rule's calls: (block, STEPCT, TIMEO, TIMEN, TIMEM), with LOOPCT for $VARIABLES1.
SCHEDULE: list[tuple[str, int, float, float, float]] = [
    ("V1:0", 0, 0.0, 100.0, 0.0),
    ("OUT", 0, 0.0, 0.0, 0.0),
]
for _k in range(6):
    _old, _new = 100.0 * _k, 100.0 * (_k + 1)
    SCHEDULE += [
        ("V1:0", _k, _old, _new, _old),
        ("V1:1", _k, _old, _new, _new),
        ("V1:2", _k, _old, _new, _new),
        ("V2", _k + 1, _old, _new, _new),
    ]
    if _k % 2 == 1:
        SCHEDULE.append(("OUT", _k + 1, _old, _new, _new))

TRANSIENT = ("TIMEO = 0.0D0", "TIMEND = 600.0D0", "DTIMEI = 100.0D0", "OUTINT = 200.0D0")
#: One block call: tag, STEPCT, LOOPCT, TIMEO, TIMEN, TIMEM, DTIMEU.
Record = tuple[str, int, int, float, float, float, float]


def _recording(view: ThermalModelView) -> tuple[Library, list[Record]]:
    records: list[Record] = []

    def rec(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        control = view.control
        block = {"VARIABLES1": "V1", "VARIABLES2": "V2", "OUTPUTS": "OUT"}
        tag = block[str(control["OPBLOK"]).strip()]
        if tag == "V1":
            tag = f"V1:{control['LOOPCT']}"
        old, new, middle = (float(control[name]) for name in ("TIMEO", "TIMEN", "TIMEM"))
        step = float(control.get("DTIMEU", math.nan))  # unset before a transient
        counters = (int(control["STEPCT"]), int(control["LOOPCT"]))
        records.append((tag, *counters, old, new, middle, step))

    library = default_library()
    library.register(Routine("REC", (), rec))
    return library, records


def _run(
    control: dict[str, Value], *execution: str, **blocks: tuple[str, ...]
) -> tuple[ThermalModel, list[Record]]:
    tm, view = _model({"STEFAN": CODATA_STEFAN, **control})
    library, records = _recording(view)
    parsed: dict[str, ir.Block] = {
        name: parse_block(fixed_form(*blocks.get(name.lstrip("$"), ()), "CALL REC"), name=name)
        for name in ("$VARIABLES1", "$VARIABLES2", "$OUTPUTS")
    }
    lines = execution or (*TRANSIENT, "RELXCA = 1.0D-6", "NLOOP = 500", "CALL SLCRNC")
    parsed["$EXECUTION"] = parse_block(fixed_form(*lines), name="$EXECUTION")
    strict = DiagnosticCollector(strict=True)
    OpsRun(tm, view, parsed, library=library, diagnostics=strict).run()
    return tm, records


def test_slcrnc_calls_the_blocks_in_esatans_order() -> None:
    _, records = _run({})
    # A step may take fewer than two iterations: compare what both have.
    got = [(r[0], r[1], *r[3:6]) for r in records]
    expected = [e for e in SCHEDULE if e in got or e[0] != "V1:2"]
    assert got == expected
    assert {r[6] for r in records} == {100.0}  # DTIMEU
    for k, record in enumerate(records):
        if record[0] == "V2":
            last_v1 = max(int(r[0][3:]) for r in records[:k] if r[0].startswith("V1"))
            assert record[2] >= last_v1  # LOOPCT: the step's iterations


def test_method_2_runs_variables1_at_every_iteration() -> None:
    # ESATAN with METHOD = 2: per step V1 at LOOPCT 0, 1, ..., n, then V2 with LOOPCT n.
    _, records = _run({"METHOD": 2})
    loopcts: list[int] = []
    for record in records[2:]:  # after the first $VARIABLES1 and $OUTPUTS
        if record[0].startswith("V1"):
            loopcts.append(record[2])
        elif record[0] == "V2":
            assert loopcts == list(range(record[2] + 1))
            loopcts = []


def test_solver_names_the_analysis_and_outime_none_skips_outputs() -> None:
    tm, records = _run({"OUTIME": "NONE"}, VARIABLES2=("MODE = SOLVER",))
    assert "OUT" not in {r[0] for r in records}
    assert tm.tmm.parameters.get_parameter("MODE") == "TRTH  "


def test_a_steady_solution_then_a_transient() -> None:
    # ESATAN: the first $VARIABLES1 of the transient keeps the steady LOOPCT.
    _, records = _run({}, "CALL SOLVFM", *TRANSIENT, "CALL SLCRNC")
    first = next(k for k, r in enumerate(records) if r[0].startswith("V1") and r[4] == 100.0)
    assert records[first][1] == 1
    assert records[first][2] == records[first - 1][2]  # LOOPCT
    assert records[first + 1][:2] == ("OUT", 1)


#: TIMEO, TIMEND, DTIMEI, OUTINT -> the runs of equal steps the rule gives, as
#: (from, to, step), and the output times after the first where not every step has one.
STEPS: dict[str, tuple[tuple[float, ...], list[tuple[float, float, float]], tuple[float, ...]]] = {
    "end": ((0.0, 450.0, 100.0, 100.0), [(0.0, 400.0, 100.0), (400.0, 450.0, 50.0)], ()),
    "output": ((0.0, 600.0, 100.0, 150.0), [(0.0, 600.0, 75.0)], (150.0, 300.0, 450.0, 600.0)),
    "start": ((50.0, 500.0, 100.0, 100.0), [(50.0, 450.0, 100.0), (450.0, 500.0, 50.0)], ()),
    "short": ((0.0, 60.0, 100.0, 100.0), [(0.0, 60.0, 60.0)], ()),
    "fine": ((0.0, 100.0, 40.0, 30.0), [(0.0, 90.0, 30.0), (90.0, 100.0, 10.0)], ()),
}


def _slcrnc(start: float, end: float, step: float, interval: float) -> tuple[str, ...]:
    values = {"TIMEO": start, "TIMEND": end, "DTIMEI": step, "OUTINT": interval}
    return (*(f"{name} = {value}D0" for name, value in values.items()), "CALL SLCRNC")


@pytest.mark.parametrize("case", sorted(STEPS))
def test_the_end_and_every_output_time_close_a_step(case: str) -> None:
    # Every output time and TIMEND end a step; from one to the next the steps
    # are DTIMEI while two remain, then one step, or two equal ones when the
    # rest is longer than DTIMEI. DTIMEU is the step under way.
    (start, end, step, interval), runs, outputs = STEPS[case]
    criteria = ("RELXCA = 1.0D-9", "NLOOP = 500")
    tm, records = _run({}, *criteria, *_slcrnc(start, end, step, interval))
    lengths = [length for low, high, length in runs for _ in range(round((high - low) / length))]
    ends = [start + sum(lengths[: k + 1]) for k in range(len(lengths))]
    steps = [r for r in records if r[0] == "V2"]
    assert [r[4] for r in steps] == pytest.approx(ends, abs=1e-9)
    assert [r[6] for r in steps] == pytest.approx(lengths, abs=1e-9)
    assert [r[4] for r in records if r[0] == "OUT"][1:] == pytest.approx(outputs or ends, abs=1e-9)
    assert records[0][4] == pytest.approx(ends[0])
    assert records[0][6] == pytest.approx(lengths[0])
    # The same steps asked for one run of equal steps at a time.
    expected, _ = _run(
        {}, *criteria, *(line for low, high, dt in runs for line in _slcrnc(low, high, dt, dt))
    )
    for number in (1, 2):
        held = expected.tmm.nodes.get_T(number)
        assert tm.tmm.nodes.get_T(number) == pytest.approx(held, abs=1e-7)


def test_a_long_run_is_one_run_of_the_solver() -> None:
    from pycanha.io.esatan.ops.run import _Grid  # noqa: PLC0415 - the private grid

    grid = _Grid.esatan(0.0, 5427.5, 10.0, 60.0, every_iteration=False)
    assert grid.steps == 543
    assert grid.ends[-3:] == pytest.approx((5410.0, 5418.75, 5427.5), abs=1e-9)
    assert len(grid.outputs) == 91
    assert grid.pieces(0) == [(0, 543)]
    assert grid.pieces(542) == [(542, 543)]


def _crank_nicolson(steps: int, dt: float) -> list[tuple[float, float]]:
    """The two nodes of ``_damped_run`` by the trapezoidal rule, each step a 2 x 2 linear solve."""
    capacity = np.diag([100.0, 100.0]) / dt
    conductance = np.array([[3.4, -3.4], [-3.4, 3.5]])
    load = np.array([5.0, 0.0])
    t = np.array([50.0, 0.0])
    ends = []
    for _ in range(steps):
        t = np.linalg.solve(capacity + conductance / 2, (capacity - conductance / 2) @ t + load)
        ends.append((float(t[0]), float(t[1])))
    return ends


def _damped_run(dampt: str, *, strict: bool = False) -> tuple[list[tuple[float, float]], set[str]]:
    tm = ThermalModel("damped")
    for number, celsius, flux, boundary in (
        (1, 50.0, 5.0, False),
        (2, 0.0, 0.0, False),
        (9, 0.0, 0.0, True),
    ):
        node = pcc.tmm.Node(number)
        node.T, node.C, node.qi = celsius + TABS, 0.0 if boundary else 100.0, flux
        if boundary:
            node.type = pcc.tmm.NodeType.BOUNDARY
        tm.tmm.add_node(node)
    tm.tmm.add_conductive_coupling(1, 2, 3.4)
    tm.tmm.add_conductive_coupling(2, 9, 0.1)
    deck = {1: 50.0, 2: 0.0, 9: 0.0}
    view = ThermalModelView(tm, control={}, temperature_offset=TABS, deck_temperatures=deck)
    ends: list[tuple[float, float]] = []

    def rec(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        ends.append((tm.tmm.nodes.get_T(1) - TABS, tm.tmm.nodes.get_T(2) - TABS))

    library = default_library()
    library.register(Routine("REC", (), rec))
    lines = ("TIMEO = 0.0D0", "TIMEND = 500.0D0", "DTIMEI = 100.0D0", "OUTINT = 100.0D0")
    lines += ("RELXCA = 1.0D-9", "NLOOP = 1000", "METHOD = 2", dampt, "CALL SLCRNC")
    blocks = {
        "$VARIABLES2": parse_block(fixed_form("CALL REC"), name="$VARIABLES2"),
        "$EXECUTION": parse_block(fixed_form(*lines), name="$EXECUTION"),
    }
    diagnostics = DiagnosticCollector(strict=strict)
    OpsRun(tm, view, blocks, library=library, diagnostics=diagnostics).run()
    return ends, diagnostics.codes()


def test_dampt_does_not_change_the_temperatures() -> None:
    ends, codes = _damped_run("DAMPT = 0.5D0")
    expected = _crank_nicolson(5, 100.0)
    assert len(ends) == len(expected)
    for got, exact in zip(ends, expected, strict=True):
        assert got == pytest.approx(exact, abs=1e-7)
    assert "OPS_DAMPT" in codes


def test_a_second_slcrnc_goes_on_from_the_end_of_the_first() -> None:
    steps = ("TIMEO = 0.0D0", "DTIMEI = 100.0D0", "OUTINT = 100.0D0", "RELXCA = 1.0D-9")
    in_two = ("TIMEND = 300.0D0", "CALL SLCRNC", "TIMEND = 600.0D0", "CALL SLCRNC")
    _, one = _run({}, *steps, "TIMEND = 600.0D0", "CALL SLCRNC")
    _, two = _run({}, *steps, *in_two)
    ends = [[r[3:5] for r in records if r[0] == "V2"] for records in (one, two)]
    assert ends[1] == ends[0] == [(100.0 * k, 100.0 * (k + 1)) for k in range(6)]


def test_a_dampt_outside_its_range_is_refused() -> None:
    with pytest.raises(OpsUnsupportedError) as caught:
        _damped_run("DAMPT = 3.0D0", strict=True)
    assert caught.value.construct == "SLCRNC with DAMPT outside (0, 2]"


def test_several_solver_runs_with_pid_heaters_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each run of the solver starts the PID terms again; ESATAN's SLCRNC keeps
    # them. Steps of 75 s for an output every 150 s take several runs.
    from pycanha.io.esatan.ops import run  # noqa: PLC0415 - patched below

    monkeypatch.setattr(run, "_has_pid_heaters", lambda _model: True)
    steps = ("TIMEO = 0.0D0", "TIMEND = 600.0D0", "DTIMEI = 100.0D0", "RELXCA = 1.0D-6")
    with pytest.raises(OpsUnsupportedError) as caught:
        _run({}, *steps, "OUTINT = 150.0D0", "CALL SLCRNC")
    assert caught.value.construct == "SLCRNC in several runs of the solver with PID heaters"
    switch = ("CALL STATST('N1', 'B')",)  # A run up to the change, and one after.
    with pytest.raises(OpsUnsupportedError) as caught:
        _run({}, *steps, "OUTINT = 200.0D0", "CALL SLCRNC", VARIABLES2=switch)
    assert caught.value.construct == "network changed between time steps with PID heaters"
    _, records = _run({}, *steps, "OUTINT = 200.0D0", "CALL SLCRNC")  # one run
    assert sum(r[0] == "V2" for r in records) == 6


def test_pid_heaters_are_told_from_thermostats() -> None:
    from pycanha.io.esatan.ops.run import _has_pid_heaters  # noqa: PLC0415 - the private test

    class Heaters:
        names = ("HTR", "PID")

        def pid(self, name: str) -> object | None:
            return object() if name == "PID" else None

    class Model:
        def __init__(self, heaters: object | None) -> None:
            self.heaters = heaters

    assert _has_pid_heaters(Model(Heaters()))
    assert not _has_pid_heaters(Model(None))


@pytest.mark.parametrize(
    ("statement", "construct"),
    [
        ("DTPMAX = 1.0D0", "SLCRNC with DTPMAX set"),
        ("DTMAX = 50.0D0", "SLCRNC with a time step that changes"),
        ("METHOD = 1", "SLCRNC with METHOD other than 0 or 2"),
    ],
)
def test_time_step_controls_not_run_are_refused(statement: str, construct: str) -> None:
    with pytest.raises(OpsUnsupportedError) as caught:
        _run({}, *TRANSIENT, statement, "CALL SLCRNC")
    assert caught.value.construct == construct


def test_a_missing_time_step_is_an_error() -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _run({}, "TIMEND = 600.0D0", "OUTINT = 200.0D0", "CALL SLCRNC")
    assert caught.value.code == "OPS_CONTROL"


def test_a_node_set_to_a_boundary_between_steps_keeps_its_temperature() -> None:
    switch = ("IF (TIMEN .GE. 300.0D0 .AND. LOOPCT .EQ. 0) CALL STATST('N1', 'B')",)
    tm, _ = _run({}, VARIABLES1=switch)
    held = tm.tmm.nodes.get_T(1)
    tm, _ = _run({}, VARIABLES1=switch, OUTPUTS=("MODE = STATRP('N1')",))
    assert tm.tmm.parameters.get_parameter("MODE") == "B     "
    assert tm.tmm.nodes.get_T(1) == held


def test_a_node_status_changed_inside_a_step_is_refused() -> None:
    switch = ("IF (LOOPCT .EQ. 1) CALL STATST('N1', 'B')",)
    with pytest.raises(OpsUnsupportedError) as caught:
        _run({}, VARIABLES1=switch)
    assert caught.value.construct == "node status changed during the iterations of a time step"
