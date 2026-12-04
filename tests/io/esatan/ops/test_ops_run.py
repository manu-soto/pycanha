"""The steady schedule: SOLVFM around pycanha's steady solver.

The order ESATAN runs the blocks in: $INITIAL, then in $EXECUTION's CALL
SOLVFM a $VARIABLES1 before the first iteration (LOOPCT 0), one after each
iteration, one more after convergence, $VARIABLES2 once (STEPCT 0 -> 1) and
$OUTPUTS once.  The temperatures the blocks see are checked against the
start and against the steady solution worked out in the test.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import OpsUnsupportedError, ThermalModelView, default_library, ir
from pycanha.io.esatan.ops import parse_block as _parse_block
from pycanha.io.esatan.ops.library import Routine
from pycanha.io.esatan.ops.run import OpsRun
from pycanha.io.esatan.ops.storage import Ref

from .blocks import fixed_form

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pycanha.io.esatan.ops.ftypes import Value
    from pycanha.io.esatan.ops.library import CallContext, Library
    from pycanha.io.esatan.ops.storage import CName, FArray

TABS = 273.15
CODATA_STEFAN = 5.670374419e-8
START = (20.0, 0.0)


def _steady_solution(stefan: float = CODATA_STEFAN) -> tuple[float, float]:
    """The steady temperatures of the model below, worked out by bisection.

    Node 2 has no capacitance: T2 = (1.0 T1 + 0.5 T9) / 1.5 with the sink at 0.
    Node 1 balances its 10 W with GL(1, 2) = 1 and GR(1, 9) = 0.05.
    """

    def balance(t1: float) -> float:
        t2 = t1 / 1.5
        return 10.0 + (t2 - t1) + 0.05 * stefan * (TABS**4 - (t1 + TABS) ** 4)

    low, high = 0.0, 30.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if balance(middle) > 0.0 else (low, middle)
    t1 = 0.5 * (low + high)
    return t1, t1 / 1.5


STEADY = _steady_solution()


def _model(control: dict[str, Value]) -> tuple[ThermalModel, ThermalModelView]:
    tm = ThermalModel("steady")
    for number, celsius, capacity, flux, boundary in (
        (1, 20.0, 100.0, 10.0, False),
        (2, 0.0, 0.0, 0.0, False),
        (9, 0.0, 0.0, 0.0, True),
    ):
        node = pcc.tmm.Node(number)
        node.T, node.C, node.qi = celsius + TABS, capacity, flux
        if boundary:
            node.type = pcc.tmm.NodeType.BOUNDARY
        tm.tmm.add_node(node)
    tm.tmm.add_conductive_coupling(1, 2, 1.0)
    tm.tmm.add_conductive_coupling(2, 9, 0.5)
    tm.tmm.add_radiative_coupling(1, 9, 0.05)
    tm.tmm.parameters.add_parameter("MODE", "      ")
    deck = {1: 20.0, 2: 0.0, 9: 0.0}
    view = ThermalModelView(tm, control=control, temperature_offset=TABS, deck_temperatures=deck)
    return tm, view


def _recording(view: ThermalModelView) -> tuple[Library, list[tuple[str, int, int, float, float]]]:
    """A library whose ``CALL REC`` records the block, the counters and T1, T2."""
    records: list[tuple[str, int, int, float, float]] = []

    def rec(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        control = view.control
        t1, t2 = (view.lookup(f"T{n}") for n in (1, 2))
        assert isinstance(t1, Ref)
        assert isinstance(t2, Ref)
        block = "$" + str(control["OPBLOK"]).strip()
        counters = (int(control["STEPCT"]), int(control["LOOPCT"]))
        records.append((block, *counters, float(t1.get()), float(t2.get())))

    library = default_library()
    library.register(Routine("REC", (), rec))
    return library, records


def _blocks(*solver: str) -> dict[str, ir.Block]:
    names = ("$INITIAL", "$VARIABLES1", "$VARIABLES2", "$OUTPUTS")
    blocks = {name: _parse_block(fixed_form("CALL REC"), name=name) for name in names}
    lines = solver or ("NLOOP = 500", "RELXCA = 1.0D-6", "CALL SOLVFM")
    blocks["$EXECUTION"] = _parse_block(fixed_form(*lines), name="$EXECUTION")
    return blocks


def test_solvfm_calls_the_blocks_in_esatans_order() -> None:
    tm, view = _model({"STEFAN": CODATA_STEFAN})
    library, records = _recording(view)
    OpsRun(tm, view, _blocks(), library=library).run()
    n = records[-1][2]  # the iterations the solver took
    assert n >= 2
    expected = [
        ("$INITIAL", 0, 0),
        *[("$VARIABLES1", 0, k) for k in range(n + 1)],
        ("$VARIABLES1", 0, n),
        ("$VARIABLES2", 1, n),
        ("$OUTPUTS", 1, n),
    ]
    assert [r[:3] for r in records] == expected
    assert records[1][3:] == pytest.approx(START, abs=1e-9)  # before the first iteration
    for got in records[-4:]:  # after the last one
        assert got[3:] == pytest.approx(STEADY, abs=1e-9)


def test_the_counters_start_at_zero_and_solver_names_the_analysis() -> None:
    tm, view = _model({"STEFAN": CODATA_STEFAN})
    blocks = _blocks()
    blocks["$VARIABLES2"] = _parse_block(fixed_form("MODE = SOLVER"), name="$VARIABLES2")
    OpsRun(tm, view, blocks, library=_recording(view)[0]).run()
    control = view.control
    assert (control["TIMEO"], control["TIMEN"], control["TIMEM"]) == (0.0, 0.0, 0.0)
    assert tm.tmm.parameters.get_parameter("MODE") == "SSTH  "
    assert (control["SOLVER"], control["MODULE"]) == (" ", "SOLVFM")


def test_relxca_is_the_convergence_criterion() -> None:
    tm, view = _model({"STEFAN": CODATA_STEFAN})
    library, records = _recording(view)
    OpsRun(tm, view, _blocks("RELXCA = 0.1D0", "CALL SOLVFM"), library=library).run()
    variables1 = [loopct for block, _step, loopct, *_ in records if block == "$VARIABLES1"]
    assert variables1 == [0, 1, 2, 2]


def test_outime_none_skips_the_outputs() -> None:
    tm, view = _model({"STEFAN": CODATA_STEFAN, "OUTIME": "NONE"})
    trace: list[tuple[str, int, int]] = []
    OpsRun(tm, view, _blocks(), library=_recording(view)[0], trace=trace).run()
    assert "$OUTPUTS" not in [name for name, *_ in trace]


def test_another_stefan_boltzmann_constant_is_refused_or_set() -> None:
    tm, view = _model({})  # no STEFAN: the default constant, 5.6686E-8
    strict = DiagnosticCollector(strict=True)
    run = OpsRun(tm, view, _blocks(), library=_recording(view)[0], diagnostics=strict)
    run.stefan = None  # a core without a settable constant
    with pytest.raises(OpsUnsupportedError) as caught:
        run.run()
    assert caught.value.construct == "SOLVFM with another Stefan-Boltzmann constant"
    used: list[float] = []
    OpsRun(tm, view, _blocks(), library=_recording(view)[0], stefan=used.append).run()
    assert used == [5.6686e-8]


def test_the_constant_goes_to_a_core_that_holds_one() -> None:
    tmm = SimpleNamespace(stefan_boltzmann=CODATA_STEFAN)
    _, view = _model({})
    run = OpsRun(SimpleNamespace(tmm=tmm), view, {})
    assert run.stefan is not None
    run.stefan(5.6686e-8)
    assert tmm.stefan_boltzmann == 5.6686e-8


def test_transient_solvers_are_refused_by_name() -> None:
    tm, view = _model({"STEFAN": CODATA_STEFAN})
    blocks = {"$EXECUTION": _parse_block(fixed_form("CALL SLFWBK"))}
    with pytest.raises(OpsUnsupportedError) as caught:
        OpsRun(tm, view, blocks, diagnostics=DiagnosticCollector(strict=True)).run()
    assert caught.value.construct == "SLFWBK solution"
