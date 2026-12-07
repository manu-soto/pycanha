"""SLCRNC's forward step against its formula, worked out by hand for two networks.

One with two capacitive nodes and conductors only (step 50 s), one with an
arithmetic node and a radiative conductor (step 100 s, the model of
test_ops_run).  A capacitive node takes one point-implicit step from the start
temperatures, the radiation written as a conductance at the start; a node
without capacitance then balances its neighbours.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.ops import parse_block
from pycanha.io.esatan.ops.forward import ForwardStep
from pycanha.io.esatan.ops.library import Routine
from pycanha.io.esatan.ops.routines import default_library
from pycanha.io.esatan.ops.run import OpsRun
from pycanha.io.esatan.ops.storage import Ref

from .blocks import fixed_form
from .test_ops_run import CODATA_STEFAN, TABS, _model

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pycanha.io.esatan.ops.library import CallContext
    from pycanha.io.esatan.ops.storage import CName, FArray


def _conductive_expected() -> tuple[float, float]:
    """C/dt = 1000/50 = 20; node 1 (50 C, no load) and node 2 (20 C, 5 W) joined by
    GL 1, node 2 to a 0 C sink by GL 0.5; each from the other's start value."""
    t1 = (20.0 * 50.0 + 1.0 * 20.0) / (20.0 + 1.0)
    t2 = (20.0 * 20.0 + 5.0 + 1.0 * 50.0 + 0.5 * 0.0) / (20.0 + 1.0 + 0.5)
    return t1, t2


def _radiative_expected() -> tuple[float, float]:
    """C/dt = 100/100 = 1; node 1 (20 C, 10 W) to node 2 (0 C) by GL 1 and to a 0 C
    sink by GR 0.05 as the conductance GR s (T1^2 + T9^2)(T1 + T9) at the start;
    node 2 (no capacitance) then balances GL 1 to node 1 and GL 0.5 to the sink."""
    a, b = 20.0 + TABS, 0.0 + TABS
    g = 0.05 * CODATA_STEFAN * (a * a + b * b) * (a + b)
    t1 = (1.0 * 20.0 + 10.0 + 1.0 * 0.0 + g * 0.0) / (1.0 + 1.0 + g)
    return t1, (1.0 * t1 + 0.5 * 0.0) / 1.5


CONDUCTIVE = _conductive_expected()
RADIATIVE = _radiative_expected()


def _capacitive() -> ThermalModel:
    tm = ThermalModel("capacitive")
    for number, celsius, load, boundary in (
        (1, 50.0, 0.0, False),
        (2, 20.0, 5.0, False),
        (9, 0.0, 0.0, True),
    ):
        node = pcc.tmm.Node(number)
        node.T, node.C, node.qi = celsius + TABS, 0.0 if boundary else 1000.0, load
        if boundary:
            node.type = pcc.tmm.NodeType.BOUNDARY
        tm.tmm.add_node(node)
    tm.tmm.add_conductive_coupling(1, 2, 1.0)
    tm.tmm.add_conductive_coupling(2, 9, 0.5)
    return tm


def test_the_forward_step_of_a_conductive_network() -> None:
    numbers, temps = ForwardStep().predict(_capacitive().tmm, 50.0, offset=TABS)
    assert list(numbers) == [1, 2]
    assert temps - TABS == pytest.approx(CONDUCTIVE, abs=1e-12)


def test_the_forward_step_with_radiation_and_an_arithmetic_node() -> None:
    tm, _ = _model({})
    numbers, temps = ForwardStep().predict(tm.tmm, 100.0, offset=TABS, stefan=CODATA_STEFAN)
    assert list(numbers) == [1, 2]
    assert temps - TABS == pytest.approx(RADIATIVE, abs=1e-12)


def _first_iterates(forward_step: bool) -> list[tuple[int, float, float]]:
    tm, view = _model({"STEFAN": CODATA_STEFAN})
    seen: list[tuple[int, float, float]] = []

    def rec(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        t1, t2 = (view.lookup(f"T{n}") for n in (1, 2))
        assert isinstance(t1, Ref)
        assert isinstance(t2, Ref)
        seen.append((int(view.control["LOOPCT"]), float(t1.get()), float(t2.get())))

    library = default_library()
    library.register(Routine("REC", (), rec))
    lines = ("DTIMEI = 100.0D0", "TIMEND = 100.0D0", "OUTINT = 100.0D0", "CALL SLCRNC")
    blocks = {
        "$VARIABLES1": parse_block(fixed_form("CALL REC"), name="$VARIABLES1"),
        "$EXECUTION": parse_block(fixed_form(*lines), name="$EXECUTION"),
    }
    # The driver's own forward step serves the direct solve; a core point
    # iteration takes the forward step itself.
    run = OpsRun(tm, view, blocks, library=library, forward_step=forward_step, iteration="direct")
    run.run()
    return seen


def test_the_first_iteration_starts_from_the_forward_step() -> None:
    first = next(row for row in _first_iterates(True) if row[0] == 1)
    assert first[1:] == pytest.approx(RADIATIVE, abs=1e-9)
    # Without it, the direct solve starts from the step's start temperatures.
    first = next(row for row in _first_iterates(False) if row[0] == 1)
    assert first[1:] == pytest.approx((20.0, 0.0), abs=1e-9)
