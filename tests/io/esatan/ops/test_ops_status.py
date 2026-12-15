"""Node status: STATST and STATRP."""

from __future__ import annotations

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.ops import (
    OpsRuntimeError,
    OpsUnsupportedError,
    ThermalModelView,
    default_library,
)

from .blocks import Constants, run_block


@pytest.fixture
def model() -> ThermalModel:
    tm = ThermalModel("status")
    for number in (3, 7):
        node = pcc.tmm.Node(number)
        node.T = 250.0 + number
        tm.tmm.add_node(node)
    tm.tmm.parameters.add_parameter("FLAG", "   ")
    return tm


def _run(model: ThermalModel, *lines: str) -> None:
    run_block(ThermalModelView(model), *lines, library=default_library())


def test_statst_makes_a_node_a_boundary_and_back(model: ThermalModel) -> None:
    nodes = model.tmm.nodes
    version = nodes.structure_version
    _run(model, "CALL STATST('N7', 'B')", "FLAG = STATRP('n 7')")
    assert nodes.get_type(7) == pcc.tmm.NodeType.BOUNDARY
    assert nodes.get_T(7) == 257.0
    assert model.tmm.parameters.get_parameter("FLAG") == "B  "
    assert nodes.structure_version != version
    _run(model, "CALL STATST('N7', 'd')", "CALL STATST('N7', 'D')", "FLAG = STATRP('N7')")
    assert nodes.get_type(7) == pcc.tmm.NodeType.DIFFUSIVE
    assert model.tmm.parameters.get_parameter("FLAG") == "D  "


def test_statrp_compares_with_a_short_literal(model: ThermalModel) -> None:
    _run(model, "IF (STATRP('N3') .EQ. 'D') CALL STATST('N3', 'B')")
    assert model.tmm.nodes.get_type(3) == pcc.tmm.NodeType.BOUNDARY


@pytest.mark.parametrize(
    ("statement", "construct"),
    [
        ("CALL STATST('N3', 'X')", "node status X"),
        ("CALL STATST('N3', 'F')", "node status F"),
        ("CALL STATST('M', 'OFF')", "conductor or submodel status"),
        ("CALL STATST('N:SUB:3', 'B')", "submodel reference"),
    ],
)
def test_refused_statuses(model: ThermalModel, statement: str, construct: str) -> None:
    with pytest.raises(OpsUnsupportedError) as caught:
        _run(model, statement)
    assert caught.value.construct == construct


@pytest.mark.parametrize(
    ("statement", "code"),
    [
        ("CALL STATST('N9', 'B')", "OPS_UNKNOWN_NODE"),
        ("CALL STATST('N3', 'Q')", "OPS_CALL"),
        ("CALL STATST('T3', 'B')", "OPS_CALL"),
    ],
)
def test_status_errors(model: ThermalModel, statement: str, code: str) -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _run(model, statement)
    assert caught.value.code == code


def test_a_view_without_status_is_refused() -> None:
    with pytest.raises(OpsUnsupportedError):
        run_block(Constants(), "CALL STATST('N3', 'B')", library=default_library())
