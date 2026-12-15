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

import pytest

from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import OpsRuntimeError, OpsUnsupportedError, ir, parse_block
from pycanha.io.esatan.ops.library import Routine
from pycanha.io.esatan.ops.routines import default_library
from pycanha.io.esatan.ops.run import OpsRun

from .blocks import fixed_form
from .test_ops_run import CODATA_STEFAN, _model

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pycanha import ThermalModel
    from pycanha.io.esatan.ops import ThermalModelView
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


@pytest.mark.parametrize(
    ("statement", "construct"),
    [
        ("DTPMAX = 1.0D0", "SLCRNC with DTPMAX set"),
        ("OUTINT = 150.0D0", "SLCRNC with a time step that changes"),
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
