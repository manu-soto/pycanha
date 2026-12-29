"""Node groups: GRPSUM, GRPAVE, GRPMIN, GRPMAX and SETNDR (own numbers)."""

from __future__ import annotations

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import (
    OpsRuntimeError,
    OpsUnsupportedError,
    ThermalModelView,
    default_library,
)
from pycanha.io.esatan.ops.groups import group_nodes

from .blocks import run_block

LABELS = {1: "PANEL TOP", 2: "PANEL SIDE", 5: "MIRROR", 12: "TOP BOX"}


@pytest.fixture
def model() -> ThermalModel:
    tm = ThermalModel("groups")
    for number, temperature, flux in (
        (12, 40.0, 4.0),
        (1, 10.0, 1.0),
        (5, 30.0, 3.0),
        (2, 20.0, 2.0),
    ):
        node = pcc.tmm.Node(number)
        node.T = temperature
        node.qi = flux
        tm.tmm.add_node(node)
    tm.tmm.parameters.add_parameter("QTOT", 0.0)
    tm.tmm.parameters.add_parameter("SIDES", "#1-2, 12")
    return tm


def _run(view: ThermalModelView, *lines: str) -> DiagnosticCollector:
    diagnostics = DiagnosticCollector()
    run_block(view, *lines, library=default_library(), diagnostics=diagnostics)
    return diagnostics


@pytest.mark.parametrize(
    ("zlabel", "nodes"),
    [
        (" ", [1, 2, 5, 12]),
        ("#1-5", [1, 2, 5]),
        ("#12, 2", [2, 12]),
        ("# 5 - 1 ; 40", [1, 2, 5]),
        ("TOP", [1, 12]),
        ("PANEL  ", [1, 2]),
        ("NONE", []),
    ],
)
def test_group_selection(model: ThermalModel, zlabel: str, nodes: list[int]) -> None:
    view = ThermalModelView(model, labels=LABELS)
    assert group_nodes(view, zlabel) == nodes


def test_statistics_over_a_group(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    run = (
        "QTOT = GRPSUM('#1-5', 'QI', CURRENT) + 10 * GRPAVE(SIDES, 'T', CURRENT)",
        "QI1 = GRPMIN(' ', 'T', ONLY)",
        "QI2 = GRPMAX(' ', 't', CURRENT)",
    )
    _run(view, *run)
    nodes = model.tmm.nodes
    assert model.tmm.parameters.get_parameter("QTOT") == 6.0 + 10 * ((10.0 + 20.0 + 40.0) / 3)
    assert (nodes.get_qi(1), nodes.get_qi(2)) == (10.0, 40.0)


def test_temperatures_in_groups_are_in_deck_units(model: ThermalModel) -> None:
    view = ThermalModelView(model, temperature_offset=5.0)
    _run(view, "QTOT = GRPSUM('#1, 2', 'T', CURRENT)")
    assert model.tmm.parameters.get_parameter("QTOT") == 20.0


def test_setndr_sets_an_entity_over_a_group(model: ThermalModel) -> None:
    view = ThermalModelView(model, labels=LABELS)
    _run(view, "CALL SETNDR('PANEL', 'QI', 7.5D0, CURRENT)")
    assert [model.tmm.nodes.get_qi(n) for n in (1, 2, 5, 12)] == [7.5, 7.5, 3.0, 4.0]
    diagnostics = _run(view, "CALL SETNDR('#99', 'QI', 0.0D0, CURRENT)")
    assert diagnostics.codes() == {"OPS_EMPTY_GROUP"}


@pytest.mark.parametrize(
    ("statement", "construct"),
    [
        ("QTOT = GRPSUM('TOP', 'QI', CURRENT)", "node group by label"),
        ("QTOT = GRPSUM('#SUB1:1-5', 'QI', CURRENT)", "submodel reference"),
        ("QTOT = GRPSUM('#1, PUMP', 'QI', CURRENT)", "node alias in a group"),
        ("QTOT = GRPSUM(' ', 'QAI', CURRENT)", "node entity QAI"),
    ],
)
def test_refused_groups(model: ThermalModel, statement: str, construct: str) -> None:
    diagnostics = _run(ThermalModelView(model), statement, "QI1 = 99.0D0")
    (refusal,) = diagnostics.items
    assert refusal.code.startswith("OPS_UNSUPPORTED")
    assert construct in refusal.message
    # The refused statement is skipped; the block goes on.
    assert model.tmm.parameters.get_parameter("QTOT") == 0.0
    assert model.tmm.nodes.get_qi(1) == 99.0
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(ThermalModelView(model), statement, library=default_library())
    assert caught.value.construct == construct


@pytest.mark.parametrize(
    ("statement", "code"),
    [
        ("QTOT = GRPSUM(' ', 'XYZ', CURRENT)", "OPS_UNKNOWN_NAME"),
        ("QTOT = GRPSUM(' ', 'T', 'CURRENT')", "OPS_CALL"),
    ],
)
def test_group_errors(model: ThermalModel, statement: str, code: str) -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _run(ThermalModelView(model), statement)
    assert caught.value.code == code


@pytest.mark.parametrize(
    "statement",
    ["QTOT = GRPSUM('#PANEL', ZENT, CURRENT)", "CALL SETNDR('#PANEL', ZENT, 1.0D0, CURRENT)"],
)
def test_the_arguments_are_read_before_the_group(model: ThermalModel, statement: str) -> None:
    """An entity never given a value stops the run; the group would only be refused."""
    lines = ("CHARACTER*4 ZENT", statement)
    with pytest.raises(OpsRuntimeError, match="ZENT") as error:
        run_block(ThermalModelView(model), *lines, library=default_library())
    assert error.value.code == "OPS_UNDEFINED"


def test_ranges_select_what_a_scan_of_every_node_selects() -> None:
    """Ranges of one node, reversed, overlapping, and with ends that are no nodes."""
    rng = np.random.default_rng(11)
    tm = ThermalModel("ranges")
    numbers = sorted(rng.choice(np.arange(1, 400), 90, replace=False).tolist())
    for number in rng.permutation(numbers).tolist():
        tm.tmm.add_node(pcc.tmm.Node(number))
    view = ThermalModelView(tm)
    for count in (1, 1, 2, 3, 8):
        ranges = [*rng.integers(1, 420, (count, 2)).tolist(), [numbers[4], numbers[4]]]
        zlabel = "#" + ", ".join(f"{low}-{high}" for low, high in ranges)
        scan = [n for n in numbers if any(min(r) <= n <= max(r) for r in ranges)]
        assert group_nodes(view, zlabel) == scan


@pytest.mark.parametrize(
    "statement",
    ["QTOT = GRPSUM('#1-5', 'W', CURRENT)", "CALL SETNDR('#1-5', 'W', 1.0D0, CURRENT)"],
)
def test_an_entity_the_nodes_do_not_have(model: ThermalModel, statement: str) -> None:
    """Looked up at every node before any is read: W1 is a text, and there is no W5."""
    model.tmm.parameters.add_parameter("W1", "ab")
    model.tmm.parameters.add_parameter("W2", 1.0)
    name = "GRPSUM" if "GRPSUM" in statement else "SETNDR"
    with pytest.raises(OpsRuntimeError, match=f"{name}: 'W' is not a node entity") as error:
        run_block(ThermalModelView(model), statement, library=default_library())
    assert error.value.code == "OPS_UNKNOWN_NAME"
