"""SLCRNC on the core's point iteration, where the core offers it.

The expected iterates come from the iteration written out below for a
network of two capacitive nodes and conductors (no radiation): the forward
step, Gauss-Seidel sweeps of the Crank-Nicolson equations in node order and,
at every fourth sweep, the extrapolation of the nodes still rising (its
factor capped at 11).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import ThermalModelView, parse_block
from pycanha.io.esatan.ops import run as run_module
from pycanha.io.esatan.ops.library import Routine
from pycanha.io.esatan.ops.routines import default_library
from pycanha.io.esatan.ops.run import OpsRun
from pycanha.io.esatan.ops.storage import Ref

from .blocks import fixed_form

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pycanha.io.esatan.ops.library import CallContext
    from pycanha.io.esatan.ops.storage import CName, FArray

TABS = 273.15
HAS_POINT_ITERATION = hasattr(getattr(pcc, "solvers", None), "IterationMethod")
# Node 1: C 300, load 4 W, 60 C; node 2: C 200, 10 C; GL(1, 2) 2.5, GL(2, 9) 0.2 to a 0 C boundary.
C1, C2, Q1, G12, G29, DT, RELXCA = 300.0, 200.0, 4.0, 2.5, 0.2, 100.0, 1.0e-11


def _expected_step(t1: float, t2: float) -> tuple[list[tuple[float, float]], int]:
    """The iterates x_1, x_2, ... of one step and the number of sweeps."""
    a1, a2 = C1 / DT, C2 / DT
    f1 = Q1 + G12 * (t2 - t1)
    f2 = G12 * (t1 - t2) - G29 * t2
    x = [((a1 * t1 + Q1 + G12 * t2) / (a1 + G12), (a2 * t2 + G12 * t1) / (a2 + G12 + G29))]
    while True:
        y1, y2 = x[-1]
        y1 = (a1 * t1 + 0.5 * f1 + 0.5 * (Q1 + G12 * y2)) / (a1 + 0.5 * G12)
        y2 = (a2 * t2 + 0.5 * f2 + 0.5 * (G12 * y1)) / (a2 + 0.5 * (G12 + G29))
        if len(x) % 4 == 0:  # every fourth sweep extrapolates the rising nodes
            out = []
            for new, now, before in zip((y1, y2), x[-1], x[-2], strict=True):
                d1, d0 = new - now, now - before
                if d0 > 0.0 and d1 > 0.0:
                    ratio = d1 / d0
                    factor = 11.0 if ratio >= 10.0 / 11.0 else 1.0 / (1.0 - ratio)
                    out.append(now + d1 * factor)
                else:
                    out.append(new)
            y1, y2 = out
        x.append((y1, y2))
        if max(abs(y1 - x[-2][0]), abs(y2 - x[-2][1])) < RELXCA:
            return x, len(x) - 1


def _model() -> tuple[ThermalModel, ThermalModelView]:
    tm = ThermalModel("point")
    for number, celsius, capacity, load, boundary in (
        (1, 60.0, C1, Q1, False),
        (2, 10.0, C2, 0.0, False),
        (9, 0.0, 0.0, 0.0, True),
    ):
        node = pcc.tmm.Node(number)
        node.T, node.C, node.qi = celsius + TABS, capacity, load
        if boundary:
            node.type = pcc.tmm.NodeType.BOUNDARY
        tm.tmm.add_node(node)
    tm.tmm.add_conductive_coupling(1, 2, G12)
    tm.tmm.add_conductive_coupling(2, 9, G29)
    deck = {1: 60.0, 2: 10.0, 9: 0.0}
    return tm, ThermalModelView(tm, temperature_offset=TABS, deck_temperatures=deck)


@pytest.mark.skipif(not HAS_POINT_ITERATION, reason="the core has no point iteration")
def test_slcrnc_runs_the_core_point_iteration() -> None:
    tm, view = _model()
    seen: list[tuple[str, int, float, float]] = []

    def rec(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        t1, t2 = (view.lookup(f"T{n}") for n in (1, 2))
        assert isinstance(t1, Ref)
        assert isinstance(t2, Ref)
        block = str(view.control["OPBLOK"]).strip()
        seen.append((block, int(view.control["LOOPCT"]), float(t1.get()), float(t2.get())))

    library = default_library()
    library.register(Routine("REC", (), rec))
    lines = (
        "DTIMEI = 100.0D0",
        "TIMEND = 300.0D0",
        "OUTINT = 300.0D0",
        "RELXCA = 1.0D-11",
        "NLOOP = 500",
        "METHOD = 2",
        "CALL SLCRNC",
    )
    blocks = {
        "$VARIABLES1": parse_block(fixed_form("CALL REC"), name="$VARIABLES1"),
        "$VARIABLES2": parse_block(fixed_form("CALL REC"), name="$VARIABLES2"),
        "$EXECUTION": parse_block(fixed_form(*lines), name="$EXECUTION"),
    }
    strict = DiagnosticCollector(strict=True)
    OpsRun(tm, view, blocks, library=library, diagnostics=strict).run()
    start = (60.0, 10.0)
    rows = iter(seen[1:])  # after the first $VARIABLES1
    for _step in range(3):
        iterates, sweeps = _expected_step(*start)
        assert next(rows)[:2] == ("VARIABLES1", 0)
        for k, (t1, t2) in enumerate(iterates[:-1], start=1):
            block, loopct, got1, got2 = next(rows)
            assert (block, loopct) == ("VARIABLES1", k)
            assert (got1, got2) == pytest.approx((t1, t2), abs=1e-10)
        block, loopct, got1, got2 = next(rows)
        assert (block, loopct) == ("VARIABLES2", sweeps)
        assert (got1, got2) == pytest.approx(iterates[-1], abs=1e-10)
        start = iterates[-1]


def test_the_iteration_is_chosen_when_the_core_offers_it(monkeypatch: pytest.MonkeyPatch) -> None:
    solver = SimpleNamespace(iteration_method=None)
    methods = SimpleNamespace(ESATAN="esatan", DIRECT="direct")
    monkeypatch.setattr(
        run_module, "pcc", SimpleNamespace(solvers=SimpleNamespace(IterationMethod=methods))
    )
    assert run_module._choose_iteration(solver, esatan=True)
    assert solver.iteration_method == "esatan"
    assert not run_module._choose_iteration(solver, esatan=False)
    assert solver.iteration_method == "direct"
    monkeypatch.setattr(run_module, "pcc", SimpleNamespace(solvers=SimpleNamespace()))
    assert not run_module._choose_iteration(solver, esatan=True)


def test_the_formulas_follow_the_variables1_schedule() -> None:
    solver = SimpleNamespace(formula_iterations=None)
    run_module._schedule_formulas(solver, every_iteration=False)
    assert solver.formula_iterations == 2  # the step's start and iterations 1 and 2
    run_module._schedule_formulas(solver, every_iteration=True)
    assert solver.formula_iterations == 0  # METHOD = 2: every iteration
    older = SimpleNamespace()
    run_module._schedule_formulas(older, every_iteration=False)
    assert not hasattr(older, "formula_iterations")


HAS_FORMULA_SCHEDULE = hasattr(
    ThermalModel("probe").solvers.transient.crank_nicolson, "formula_iterations"
)


@pytest.mark.skipif(not HAS_FORMULA_SCHEDULE, reason="the core cannot pause the formulas")
@pytest.mark.parametrize(("method", "expected"), [(0, 2), (2, 0)])
def test_slcrnc_sets_the_formula_schedule_from_method(method: int, expected: int) -> None:
    tm, view = _model()
    lines = (
        "DTIMEI = 100.0D0",
        "TIMEND = 100.0D0",
        "OUTINT = 100.0D0",
        f"METHOD = {method}",
        "CALL SLCRNC",
    )
    blocks = {"$EXECUTION": parse_block(fixed_form(*lines), name="$EXECUTION")}
    OpsRun(tm, view, blocks, diagnostics=DiagnosticCollector(strict=True)).run()
    solver: Any = tm.solvers.transient.crank_nicolson  # a core newer than the stubs
    assert solver.formula_iterations == expected


def test_an_unknown_iteration_is_an_error() -> None:
    tm, view = _model()
    with pytest.raises(ValueError, match="iteration"):
        OpsRun(tm, view, {}, iteration="newton")
