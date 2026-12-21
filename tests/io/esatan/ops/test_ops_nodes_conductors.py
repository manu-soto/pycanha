"""Internal node numbers, conductors by node reference and the small functions:
INTNOD, Dn, GETGL, GETGR, SETGL, SETGR, ADIMVL, SUBMOD, ZDAYDT, ZDAYTM (own numbers)."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import (
    OpsRuntimeError,
    OpsUnsupportedError,
    ThermalModelView,
    default_library,
    utilities,
)
from pycanha.io.esatan.ops.ftypes import FType
from pycanha.io.esatan.ops.nodes import internal_number, user_number
from pycanha.io.esatan.ops.storage import FArray

from .blocks import run_block

# Defined out of order, with the boundary node between diffusive ones: the
# internal numbers follow the ascending user numbers 1, 5, 10, 20.
NODES = ((20, False), (5, True), (10, False), (1, False))


@pytest.fixture
def model() -> ThermalModel:
    tm = ThermalModel("nodes")
    for number, boundary in NODES:
        node = pcc.tmm.Node(number)
        node.T = 300.0 + number
        if boundary:
            node.type = pcc.tmm.NodeType.BOUNDARY
        tm.tmm.add_node(node)
    tm.tmm.add_conductive_coupling(10, 20, 0.5)
    tm.tmm.add_conductive_coupling(1, 5, 0.25)
    tm.tmm.add_radiative_coupling(20, 5, 0.125)
    for name in ("I1", "I2", "I3", "I4", "I5"):
        tm.tmm.parameters.add_parameter(name, -7)
    for name in ("G1", "G2", "G3"):
        tm.tmm.parameters.add_parameter(name, -7.0)
    tm.tmm.parameters.add_parameter("S", "-" * 40)
    return tm


def _run(view: ThermalModelView, *lines: str) -> DiagnosticCollector:
    diagnostics = DiagnosticCollector()
    run_block(view, *lines, library=default_library(), diagnostics=diagnostics)
    return diagnostics


def _get(model: ThermalModel, name: str) -> Any:
    return model.tmm.parameters.get_parameter(name)


def test_internal_numbers_follow_the_ascending_user_numbers(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    diagnostics = _run(
        view,
        "I1 = INTNOD(CURRENT, 1)",
        "I2 = INTNOD(CURRENT, 5)",
        "I3 = INTNOD(ONLY, 20)",
        "I4 = D10",
        "I5 = INTNOD(CURRENT, 77)",
    )
    assert [_get(model, f"I{i}") for i in range(1, 6)] == [1, 2, 4, 3, 0]
    assert not diagnostics.codes()  # a number that is no node gives 0 silently


def test_internal_number_helpers() -> None:
    numbers = [1, 5, 10, 20]
    assert [internal_number(numbers, n) for n in (1, 5, 10, 20, 7, 0, 21)] == [1, 2, 3, 4, 0, 0, 0]
    assert [user_number(numbers, i) for i in (1, 4, 0, 5)] == [1, 20, None, None]


def test_a_node_identifier_may_be_written_with_any_type_letter(model: ThermalModel) -> None:
    # As in ESATAN-TMS, whatever the node's own type: B5 and D5 are the
    # boundary node 5, B10 and X10 the diffusion node 10.
    view = ThermalModelView(model)
    diagnostics = _run(
        view, "I1 = B5", "I2 = D5", "I3 = B10", "I4 = X10", "G1 = GETGR(CURRENT, D20, B5)"
    )
    assert [_get(model, f"I{i}") for i in range(1, 5)] == [2, 2, 3, 3]
    assert _get(model, "G1") == 0.125
    assert not diagnostics.codes()  # not a local variable by the implicit rule


def test_a_user_entity_called_x_is_not_a_node_identifier(model: ThermalModel) -> None:
    view = ThermalModelView(model, user_node_entities={"X": FType.DOUBLE})
    _run(view, "X10 = 2.5D0", "G1 = X10", "I1 = B10")
    assert (_get(model, "G1"), _get(model, "I1")) == (2.5, 3)


@pytest.mark.parametrize("name", ["D7", "B7", "X7"])
def test_a_node_identifier_of_no_node_is_an_error(model: ThermalModel, name: str) -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _run(ThermalModelView(model), f"I1 = {name}")
    assert caught.value.code == "OPS_UNKNOWN_NODE"


def test_get_conductors_by_identifier_and_by_internal_number(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    _run(
        view,
        "G1 = GETGL(CURRENT, D10, D20)",
        "G2 = GETGL(CURRENT, D20, D10)",
        "G3 = GETGR(CURRENT, INTNOD(CURRENT, 5), 4)",
    )
    assert [_get(model, g) for g in ("G1", "G2", "G3")] == [0.5, 0.5, 0.125]


def test_set_conductors_in_either_node_order(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    _run(
        view,
        "CALL SETGL(CURRENT, D20, D10, 2.5D0)",
        "CALL SETGR(CURRENT, 2, 4, 0.75D0)",
        "G1 = GL(10, 20)",
        "G2 = GETGR(CURRENT, D20, D5)",
    )
    assert (_get(model, "G1"), _get(model, "G2")) == (2.5, 0.75)
    assert model.tmm.conductive_couplings.get_coupling_value(10, 20) == 2.5
    assert model.tmm.radiative_couplings.get_coupling_value(5, 20) == 0.75


def test_a_missing_conductor_reads_nan_and_is_not_set(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    diagnostics = _run(
        view,
        "G1 = GETGR(CURRENT, D10, D20)",
        "CALL SETGR(CURRENT, D10, D20, 1.0D0)",
        "G2 = GETGR(CURRENT, D10, D20)",
        "G3 = GETGL(CURRENT, 0, 1)",
    )
    assert all(math.isnan(float(_get(model, g))) for g in ("G1", "G2", "G3"))
    assert diagnostics.codes() == {"OPS_NO_CONDUCTOR", "OPS_UNKNOWN_NODE"}
    _, second, _ = model.tmm.radiative_couplings.to_arrays()
    assert len(second) == 1  # SETGR added nothing


def test_a_parallel_pair_is_refused(model: ThermalModel) -> None:
    view = ThermalModelView(model, parallel=[("GL", 20, 10)])
    with pytest.raises(OpsUnsupportedError):  # the strict collector raises on a refusal
        run_block(view, "G1 = GETGL(CURRENT, D10, D20)", library=default_library())


def test_adimvl_gives_the_extent_of_a_dimension(model: ThermalModel) -> None:
    arrays = {"A2D": FArray("A2D", FType.DOUBLE, [(1, 3), (1, 2)], [0.0] * 6)}
    view = ThermalModelView(model, arrays=arrays)
    diagnostics = _run(
        view,
        "I1 = ADIMVL(A2D, 1)",
        "I2 = ADIMVL(A2D, 2)",
        "I3 = ADIMVL(A2D, 0)",
        "I4 = ADIMVL(A2D, 3)",
    )
    assert [_get(model, f"I{i}") for i in range(1, 5)] == [3, 2, 0, 0]
    assert diagnostics.codes() == {"OPS_ARRAY_DIMENSION"}


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        ("'ALL'", "NODES"),
        ("'ROOT'", "NODES"),
        ("'SUBMODEL'", "NODES"),
        ("' '", "NODES"),
        ("'ALL '", "NODES"),
        ("'all'", "SUBMOD: Invalid argument ATTRIB"),
        ("' ALL'", "SUBMOD: Invalid argument ATTRIB"),
    ],
)
def test_submod_names_the_model(model: ThermalModel, flag: str, expected: str) -> None:
    _run(ThermalModelView(model, name="NODES"), f"S = SUBMOD({flag})")
    assert str(_get(model, "S")).rstrip() == expected


def test_submod_takes_the_pycanha_model_name(model: ThermalModel) -> None:
    _run(ThermalModelView(model), "S = SUBMOD('ALL')")
    assert str(_get(model, "S")).rstrip() == "nodes"


@pytest.mark.parametrize(
    ("moment", "date", "time"),
    [
        (datetime(2026, 12, 15, 3, 32, 22), "15 December 2026", "03:32:22"),
        (datetime(2027, 9, 5, 17, 4, 9), " 5 September 2027", "17:04:09"),
    ],
)
def test_zdaydt_and_zdaytm(
    model: ThermalModel,
    monkeypatch: pytest.MonkeyPatch,
    moment: datetime,
    date: str,
    time: str,
) -> None:
    monkeypatch.setattr(utilities, "now", lambda: moment)
    _run(ThermalModelView(model), "S = ZDAYDT()")
    assert _get(model, "S") == date.ljust(40)
    _run(ThermalModelView(model), "S = ZDAYTM()")
    assert _get(model, "S") == time.ljust(40)


def test_the_routines_are_in_the_default_library() -> None:
    names = set(default_library().names())
    expected = {"INTNOD", "GETGL", "GETGR", "SETGL", "SETGR"}
    assert expected | {"ADIMVL", "SUBMOD", "ZDAYDT", "ZDAYTM"} <= names
