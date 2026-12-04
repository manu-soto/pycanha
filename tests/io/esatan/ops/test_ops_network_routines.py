"""Node groups, heat flows and node status on a small network, against values worked out by hand.

Four capacitive nodes and a boundary sink joined by conductive and radiative
conductors.  Each expected value is the routine's definition applied to that
network: a sum, a mean, an extreme, or the heat a group receives through its
conductors.
"""

from __future__ import annotations

import math

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import OpsUnsupportedError, ThermalModelView, default_library

from .blocks import run_block

TABS = 273.15
STEFAN = 5.6686e-8  # the constant of a deck that sets no STEFAN
NODES = {1: ("PANEL A", 20.0, 100.0, 1.0), 2: ("PANEL B", 60.0, 300.0, 2.0)}
NODES |= {3: ("RADIATOR", -40.0, 50.0, 0.0), 4: ("BOX", 10.0, 200.0, 4.0)}
SINK = (9, "SINK", -270.0)
GL = [(1, 2, 0.5), (2, 3, 0.25), (3, 4, 0.1), (4, 9, 0.05)]
GR = [(1, 3, 0.1), (3, 9, 0.2)]

T = {n: celsius for n, (_label, celsius, _c, _q) in NODES.items()} | {SINK[0]: SINK[2]}
CAPACITY = {n: capacity for n, (_label, _t, capacity, _q) in NODES.items()}
LOAD = {n: load for n, (_label, _t, _c, load) in NODES.items()}
FOUR = (1, 2, 3, 4)
EVERY = (*FOUR, SINK[0])


def _flow(
    couplings: list[tuple[int, int, float]], into: tuple[int, ...], source: tuple[int, ...]
) -> float:
    """The heat ``into`` receives from ``source``; a node in both adds nothing."""
    radiative = couplings is GR
    total = 0.0
    for a, b, g in couplings:
        for i, j in ((a, b), (b, a)):
            if i in into and j in source and j not in into:
                if radiative:
                    total += g * STEFAN * ((T[j] + TABS) ** 4 - (T[i] + TABS) ** 4)
                else:
                    total += g * (T[j] - T[i])
    return total


GROUPS = {
    "W09": "GRPSUM('#1-4', 'T', CURRENT)",
    "W10": "GRPAVE('#1-4', 'T', CURRENT)",
    "W11": "GRPMIN('#1-4', 'T', CURRENT)",
    "W12": "GRPMAX('#1-4', 'T', CURRENT)",
    "W13": "GRPSUM(' ', 'QI', CURRENT)",
    "W14": "GRPAVE(' ', 'T', CURRENT)",
    "W15": "GRPSUM('PANEL', 'C', CURRENT)",
    "W16": "GRPAVE('#1, 3', 'C', CURRENT)",
}
AFTER_SETNDR = {"W17": "QI1", "W18": "QI2", "W19": "QI3"}
FLOWS = {
    "W20": "FLUXGL('#1', CURRENT, '#2', CURRENT)",
    "W21": "FLUXGL('#2', CURRENT, ' ', CURRENT)",
    "W22": "FLUXGR('#1', CURRENT, '#3', CURRENT)",
    "W23": "FLUXGR('#3', CURRENT, ' ', CURRENT)",
    "W24": "FLUXGT('#1-2', CURRENT, '#3-4', CURRENT)",
    "W25": "FLUXGT('#3', CURRENT, ' ', CURRENT)",
}
EXPECTED: dict[str, float | str] = {
    "W09": sum(T[n] for n in FOUR),
    "W10": sum(T[n] for n in FOUR) / 4,
    "W11": min(T[n] for n in FOUR),
    "W12": max(T[n] for n in FOUR),
    "W13": sum(LOAD.values()),  # every node; the sink has no load
    "W14": sum(T[n] for n in EVERY) / 5,  # every node, the sink included
    "W15": CAPACITY[1] + CAPACITY[2],  # the nodes whose label holds PANEL
    "W16": (CAPACITY[1] + CAPACITY[3]) / 2,
    "W17": 7.5,  # SETNDR on nodes 1 and 2
    "W18": 7.5,
    "W19": LOAD[3],
    "W20": _flow(GL, (1,), (2,)),
    "W21": _flow(GL, (2,), EVERY),
    "W22": _flow(GR, (1,), (3,)),
    "W23": _flow(GR, (3,), EVERY),
    "W24": _flow(GL, (1, 2), (3, 4)) + _flow(GR, (1, 2), (3, 4)),
    "W25": _flow(GL, (3,), EVERY) + _flow(GR, (3,), EVERY),
    "S01": "D",
    "S02": "B",
    "S03": "ON",
    # Node 3 made a boundary keeps its temperature and its conductors.
    "W26": sum(T[n] for n in FOUR),
    "W27": _flow(GL, (3,), EVERY),
}


def _model() -> tuple[ThermalModel, ThermalModelView]:
    tm = ThermalModel("network")
    for number, (_label, celsius, capacity, load) in NODES.items():
        node = pcc.tmm.Node(number)
        node.T, node.C, node.qi = celsius + TABS, capacity, load
        tm.tmm.add_node(node)
    sink = pcc.tmm.Node(SINK[0])
    sink.T = SINK[2] + TABS
    sink.type = pcc.tmm.NodeType.BOUNDARY
    tm.tmm.add_node(sink)
    for a, b, value in GL:
        tm.tmm.add_conductive_coupling(a, b, value)
    for a, b, value in GR:
        tm.tmm.add_radiative_coupling(a, b, value)
    for name, expected in EXPECTED.items():
        tm.tmm.parameters.add_parameter(name, "XXX" if isinstance(expected, str) else -7.0)
    labels = {n: label for n, (label, *_rest) in NODES.items()} | {SINK[0]: SINK[1]}
    view = ThermalModelView(tm, temperature_offset=TABS, labels=labels, deck_temperatures=dict(T))
    return tm, view


def _check(lines: list[str], names: list[str]) -> None:
    """Run ``lines`` on the network; compare ``names`` with the values worked out above."""
    tm, view = _model()
    run_block(view, *lines, library=default_library())
    parameters = tm.tmm.parameters
    for name in names:
        expected, got = EXPECTED[name], parameters.get_parameter(name)
        if isinstance(expected, str):
            assert str(got).strip() == expected, name
        else:
            assert got == pytest.approx(expected, rel=1e-12, abs=1e-12), name


def test_group_routines_on_the_network() -> None:
    lines = [f"{name} = {call}" for name, call in GROUPS.items()]
    lines.append("CALL SETNDR('#1-2', 'QI', 7.5D0, CURRENT)")
    lines += [f"{name} = {entity}" for name, entity in AFTER_SETNDR.items()]
    _check(lines, [*GROUPS, *AFTER_SETNDR])


def test_flow_routines_on_the_network() -> None:
    _check([f"{name} = {call}" for name, call in FLOWS.items()], list(FLOWS))


def test_overlapping_flow_groups_are_refused() -> None:
    _, view = _model()
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(view, "W20 = FLUXGL('#1-2', CURRENT, '#2-3', CURRENT)", library=default_library())
    assert caught.value.construct == "overlapping node groups in a heat flow"


def test_status_routines_on_the_network() -> None:
    lines = [
        "S01 = STATRP('N3')",
        "CALL STATST('N3', 'B')",
        "S02 = STATRP('N3')",
        "S03 = STATRP('GL(1,2)')",
        # A boundary node still counts in a group and in a flow.
        "W26 = GRPSUM('#1-4', 'T', CURRENT)",
        "W27 = FLUXGL('#3', CURRENT, ' ', CURRENT)",
    ]
    _check(lines, ["S01", "S02", "S03", "W26", "W27"])


def test_a_conductor_set_off_is_refused() -> None:
    _, view = _model()
    run_block(view, "CALL STATST('GL(1, 2)', 'ON')", library=default_library())
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(view, "CALL STATST('GL(1, 2)', 'OFF')", library=default_library())
    assert caught.value.construct == "conductor status OFF"


def test_empty_groups_give_nan_and_set_nothing() -> None:
    tm, view = _model()
    for name in ("E01", "E02", "E03", "E05"):
        tm.tmm.parameters.add_parameter(name, -1.0)
    view.refresh()
    diagnostics = DiagnosticCollector()
    run_block(
        view,
        "E01 = GRPSUM('#50', 'T', CURRENT)",
        "E02 = GRPAVE('#50', 'T', CURRENT)",
        "E03 = GRPMIN('#50', 'T', CURRENT)",
        "CALL SETNDR('#50', 'QI', 1.0D0, CURRENT)",
        "E05 = GRPSUM('NOSUCHLABEL', 'T', CURRENT)",
        library=default_library(),
        diagnostics=diagnostics,
    )
    for name in ("E01", "E02", "E03", "E05"):
        value = tm.tmm.parameters.get_parameter(name)
        assert isinstance(value, float), name
        assert math.isnan(value), name
    assert tm.tmm.nodes.get_qi(1) == LOAD[1]
    assert diagnostics.codes() == {"OPS_EMPTY_GROUP"}
