"""SLCRNC's forward step against its formula, worked out by hand for two networks.

One with two capacitive nodes and conductors only (step 50 s), one with an
arithmetic node and a radiative conductor (step 100 s, the model of
test_ops_run).  A capacitive node takes one point-implicit step from the start
temperatures, the radiation written as a conductance at the start; a node
without capacitance then balances its neighbours.  A larger network, with nodes
without capacitance next to each other, is checked against the same sums taken
conductor by conductor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.ops import ThermalModelView, forward, parse_block
from pycanha.io.esatan.ops.forward import ForwardStep
from pycanha.io.esatan.ops.library import Routine
from pycanha.io.esatan.ops.routines import default_library
from pycanha.io.esatan.ops.run import OpsRun
from pycanha.io.esatan.ops.storage import Ref
from pycanha.tmm import keys as node_keys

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


def _mixed(size: int = 40, panel: int | None = None) -> ThermalModel:
    """Nodes 1 to ``size`` in a ring with chords, every third one without capacitance and some
    of those next to each other, and a boundary node 99 that some of them radiate to.
    From ``panel`` on, the nodes of the ring are of a submodel."""
    tm = ThermalModel("mixed")
    submodel = node_keys.ROOT if panel is None else tm.tmm.add_submodel("panel")

    def owner(number: int) -> int:
        return node_keys.ROOT if panel is None or not panel <= number <= size else submodel

    def join(couplings: Any, a: int, b: int, value: float) -> None:
        couplings.add_coupling(a, b, value, submodel_1=owner(a), submodel_2=owner(b))

    for number in (*range(1, size + 1), 99):
        node = pcc.tmm.Node(number)
        arithmetic = number % 3 == 0 or number % 10 == 1
        node.T = TABS + (4.0 if number == 99 else 7.3 * (number % 11))
        node.C = 0.0 if arithmetic or number == 99 else 40.0 + number
        node.qi = 0.25 * (number % 5)
        if number == 99:
            node.type = pcc.tmm.NodeType.BOUNDARY
        tm.tmm.add_node(node, submodel=owner(number))
    for number in range(1, size + 1):
        join(tm.tmm.conductive_couplings, number, number % size + 1, 0.1 + 0.01 * number)
        if number + 7 <= size:
            join(tm.tmm.radiative_couplings, number, number + 7, 0.002 * number)
        if number % 4 == 0:
            join(tm.tmm.radiative_couplings, number, 99, 0.03)
    return tm


def _by_conductor(tm: ThermalModel, step: float) -> dict[int, float]:
    """The forward step of the module's docstring, one conductor at a time."""
    nodes = tm.tmm.nodes
    numbers = [int(n) for n in node_keys.keys(tm.tmm)]
    start = {n: float(nodes.get_T(n)) for n in numbers}
    ends: dict[int, list[tuple[int, float]]] = {n: [] for n in numbers}
    for couplings, radiative in (
        (tm.tmm.conductive_couplings, False),
        (tm.tmm.radiative_couplings, True),
    ):
        for a, b, value in zip(*node_keys.coupling_keys(couplings), strict=True):
            i, j, g = int(a), int(b), float(value)
            if radiative:
                g *= CODATA_STEFAN * (start[i] ** 2 + start[j] ** 2) * (start[i] + start[j])
            ends[i].append((j, g))
            ends[j].append((i, g))
    stepped = dict(start)
    moving = [n for n in numbers if nodes.get_type(n) != pcc.tmm.NodeType.BOUNDARY]
    for with_capacity in (True, False):
        for n in sorted(moving):
            capacity = float(nodes.get_C(n)) / step
            if (capacity > 0.0) != with_capacity:
                continue
            known = start if with_capacity else stepped
            flow = sum(g * known[j] for j, g in ends[n]) + float(nodes.get_qi(n))
            total = sum(g for _, g in ends[n])
            stepped[n] = (capacity * start[n] + flow) / (capacity + total)
    return {n: stepped[n] for n in moving}


def test_nodes_without_capacitance_next_to_each_other() -> None:
    tm = _mixed()
    numbers, temps = ForwardStep().predict(tm.tmm, 30.0, offset=TABS, stefan=CODATA_STEFAN)
    expected = _by_conductor(tm, 30.0)
    assert dict(zip(numbers.tolist(), temps.tolist(), strict=True)) == pytest.approx(
        expected, abs=1e-10
    )


def _dense(size: int = 60, offset: float = TABS) -> ThermalModel:
    """Every node joined to every other by both kinds of conductors, all with capacitance."""
    tm = ThermalModel("dense")
    for number in range(1, size + 1):
        node = pcc.tmm.Node(number)
        node.T, node.C = offset + 1.7 * (number * 7 % 31), 20.0 + number / 3.0
        tm.tmm.add_node(node)
        for other in range(1, number):
            tm.tmm.add_conductive_coupling(other, number, 0.1 / (1.0 + number * other % 13))
            tm.tmm.add_radiative_coupling(other, number, 0.01 / (1.0 + number * other % 17))
    return tm


@pytest.mark.parametrize("together", [1, 7, 1000, forward._TOGETHER])
def test_the_conductors_are_added_one_after_another(
    monkeypatch: pytest.MonkeyPatch, together: int
) -> None:
    """To the last bit, however many go together: a sum taken in another order, or by
    subtotals, gives another temperature."""
    tm = _dense()
    nodes, step = tm.tmm.nodes, 30.0
    start = {n: float(nodes.get_T(n)) for n in range(1, 61)}
    # Of the conductors that have the node first, and of those that have it second.
    total = {(n, side): 0.0 for n in start for side in (0, 1)}
    weighted = dict(total)
    for couplings, radiative in (
        (tm.tmm.conductive_couplings, False),
        (tm.tmm.radiative_couplings, True),
    ):
        for a, b, value in zip(*node_keys.coupling_keys(couplings), strict=True):
            ends, g = (int(a), int(b)), float(value)
            if radiative:
                t_i, t_j = (start[n] - TABS + TABS for n in ends)
                g = g * CODATA_STEFAN * (t_i * t_i + t_j * t_j) * (t_i + t_j)
            for side in (0, 1):
                total[ends[side], side] += g
                weighted[ends[side], side] += g * start[ends[1 - side]]
    expected = []
    for n, temp in start.items():
        capacity = float(nodes.get_C(n)) / step
        flow = capacity * temp + 0.0 + (weighted[n, 0] + weighted[n, 1])
        expected.append(flow / (capacity + (total[n, 0] + total[n, 1])))
    monkeypatch.setattr(forward, "_TOGETHER", together)
    temps = ForwardStep().predict(tm.tmm, step, offset=TABS, stefan=CODATA_STEFAN)[1]
    assert temps.tolist() == expected


def test_the_radiation_is_at_absolute_temperatures() -> None:
    """A model in Celsius (no offset) takes the step of the same one in kelvin."""
    kelvin = ForwardStep().predict(_dense().tmm, 30.0, offset=TABS, stefan=CODATA_STEFAN)[1]
    celsius = ForwardStep().predict(
        _dense(offset=0.0).tmm, 30.0, offset=0.0, tabs=TABS, stefan=CODATA_STEFAN
    )[1]
    assert celsius == pytest.approx(kelvin - TABS, abs=1e-9)


def _three(*ends: tuple[int, int]) -> ThermalModel:
    """Three nodes with capacitance and a conductor between each pair of ``ends``."""
    tm = ThermalModel("three")
    for number in (1, 2, 3):
        node = pcc.tmm.Node(number)
        node.T, node.C = TABS + number, 10.0
        tm.tmm.add_node(node)
    first, second = (np.array(k, dtype=np.int64) for k in zip(*ends, strict=True))
    tm.tmm.conductive_couplings.add_couplings(first, second, np.ones(len(ends)))
    return tm


@pytest.mark.parametrize("fewer_first", [False, True])
def test_a_forward_step_refuses_the_conductors_of_another_model(fewer_first: bool) -> None:
    """Two models built by as many calls have the same structure versions."""
    models = [_three((1, 2), (2, 3), (1, 3)).tmm, _three((1, 2)).tmm]
    if fewer_first:
        models.reverse()
    assert models[0].structure_versions() == models[1].structure_versions()
    step = ForwardStep()
    step.predict(models[0], 30.0, offset=TABS)
    with pytest.raises(ValueError, match="serves one model"):
        step.predict(models[1], 30.0, offset=TABS)


def test_a_temperature_far_away_raises_no_warning_of_its_own() -> None:
    """Only the radiation of a node takes powers of its temperature, and the sums are plain ones."""
    tm = _three((1, 3), (2, 3))
    tm.tmm.nodes.set_T(1, 1e160)
    with np.errstate(all="raise"):
        temps = ForwardStep().predict(tm.tmm, 50.0, offset=TABS)[1]
    assert np.isfinite(temps).all()
    tm.tmm.nodes.set_T(1, np.inf)
    tm.tmm.nodes.set_T(2, -np.inf)
    with np.errstate(all="raise"):
        temps = ForwardStep().predict(tm.tmm, 50.0, offset=TABS)[1]
    assert np.isnan(temps[2])


def test_a_step_reads_the_conductors_and_the_loads_again() -> None:
    tm, step = _mixed(), ForwardStep()
    step.predict(tm.tmm, 30.0, offset=TABS, stefan=CODATA_STEFAN)
    tm.tmm.conductive_couplings.set_coupling_value(3, 4, 5.0)
    tm.tmm.radiative_couplings.set_coupling_value(4, 11, 0.4)
    tm.tmm.nodes.set_qi(6, 20.0)
    numbers, temps = step.predict(tm.tmm, 30.0, offset=TABS, stefan=CODATA_STEFAN)
    assert dict(zip(numbers.tolist(), temps.tolist(), strict=True)) == pytest.approx(
        _by_conductor(tm, 30.0), abs=1e-10
    )


def test_the_forward_step_with_nodes_of_a_submodel() -> None:
    """The nodes of a submodel come after the others, in the order they had: the same step."""
    plain, tm = _mixed(), _mixed(panel=21)
    for model in (plain, tm):
        view = ThermalModelView(model, control={"STEFAN": CODATA_STEFAN}, temperature_offset=TABS)
        ForwardStep().apply(model, view, 30.0)
    panel = tm.tmm.submodel_id("panel")
    assert panel is not None
    for number in range(1, 41):
        key = node_keys.key(number, panel if number > 20 else node_keys.ROOT)
        expected = plain.tmm.nodes.get_T(number)
        assert node_keys.get(tm.tmm, "T", key) == pytest.approx(expected, abs=1e-10)
        assert expected != TABS + 7.3 * (number % 11)
    assert tm.tmm.nodes.get_T(99) == TABS + 4.0


def test_the_conductors_of_the_balanced_nodes_are_looked_up_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step does not go through the whole network again for the nodes without
    capacitance: only a new set of them, or a new conductor, asks for it."""
    groupings: list[int] = []
    group = forward._Balances.of

    def counted(nodes: np.ndarray, *args: object) -> object:
        groupings.append(len(nodes))
        return group(nodes, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(forward._Balances, "of", counted)
    tm, step = _mixed(), ForwardStep()

    def check() -> None:
        numbers, temps = step.predict(tm.tmm, 30.0, offset=TABS, stefan=CODATA_STEFAN)
        got = dict(zip(numbers.tolist(), temps.tolist(), strict=True))
        assert got == pytest.approx(_by_conductor(tm, 30.0), abs=1e-10)

    check()
    tm.tmm.nodes.set_T(5, TABS + 90.0)
    check()
    assert len(groupings) == 1
    tm.tmm.nodes.set_C(5, 0.0)  # as $VARIABLES1 may do
    check()
    assert groupings[1:] == [groupings[0] + 1]
    tm.tmm.add_conductive_coupling(5, 20, 2.0)
    check()
    assert len(groupings) == 3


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
