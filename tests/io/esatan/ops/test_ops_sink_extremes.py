"""Sink temperatures (TSINK), user nodal entities and nodal extremes (STORMM) (own numbers)."""

from __future__ import annotations

import math
from typing import Any

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import OpsRuntimeError, ThermalModelView, default_library
from pycanha.io.esatan.ops.ftypes import FType

from .blocks import run_block

TABS = 273.15
SIGMA = 5.6686e-8
#: number: (deck temperature, A, EPS, QS, QA, QE, boundary)
NODES = {
    30: (40.0, 0.5, 0.8, 2.0, 1.0, 0.5, False),
    10: (20.0, 1.0, 0.5, 10.0, 3.0, 1.0, False),
    20: (60.0, 2.0, 0.9, 0.0, 0.0, 4.0, False),
    50: (-20.0, 3.0, 0.05, 0.0, 0.0, 0.0, False),
    99: (-270.0, 0.0, 0.0, 0.0, 0.0, 0.0, True),
}
GL = {(10, 20): 0.5, (20, 30): 0.25, (10, 50): 0.3}
GR = {(10, 30): 0.1, (30, 99): 0.2, (20, 99): 0.4, (10, 50): 0.15}
LABELS = {30: "PLATE C", 10: "PLATE A", 20: "PLATE B", 50: "SHIELD", 99: "SPACE"}


@pytest.fixture
def model() -> ThermalModel:
    tm = ThermalModel("sink")
    for number, (t, a, eps, qs, qa, qe, boundary) in NODES.items():
        node = pcc.tmm.Node(number)
        node.T = t + TABS
        node.a, node.eps, node.qs, node.qa, node.qe = a, eps, qs, qa, qe
        if boundary:
            node.type = pcc.tmm.NodeType.BOUNDARY
        tm.tmm.add_node(node)
    for (a, b), value in GL.items():
        tm.tmm.add_conductive_coupling(a, b, value)
    for (a, b), value in GR.items():
        tm.tmm.add_radiative_coupling(a, b, value)
    tm.tmm.parameters.add_parameter("TS", -7.0)
    tm.tmm.parameters.add_parameter("IERR", -7)
    return tm


def _view(model: ThermalModel, **options: Any) -> ThermalModelView:
    return ThermalModelView(model, temperature_offset=TABS, labels=LABELS, **options)


def _tsink(model: ThermalModel, groups: str, kind: int) -> tuple[float, int, set[str]]:
    diagnostics = DiagnosticCollector()
    item, environment = groups.split("|", maxsplit=1)
    run_block(
        _view(model),
        f"TS = TSINK({item}, CURRENT, {environment}, CURRENT, {kind}, IERR)",
        library=default_library(),
        diagnostics=diagnostics,
    )
    parameters = model.tmm.parameters
    value, error = parameters.get_parameter("TS"), parameters.get_parameter("IERR")
    assert isinstance(value, float)
    assert isinstance(error, int)
    return value, error, diagnostics.codes()


def _k(number: int) -> float:
    return NODES[number][0] + TABS


def _pairs(
    table: dict[tuple[int, int], float], item: set[int], env: set[int]
) -> list[tuple[int, int, float]]:
    out = []
    for (a, b), value in table.items():
        for i, j in ((a, b), (b, a)):
            if i in item and j in env:
                out.append((i, j, value))
    return out


def _expected(item: set[int], env: set[int], kind: int) -> float:
    if kind == 4:
        pairs = _pairs(GL, item, env)
        return sum(g * _k(j) for _, j, g in pairs) / sum(g for _, _, g in pairs) - TABS
    pairs = _pairs(GR, item, env)
    load = sum(NODES[i][3] + NODES[i][4] + NODES[i][5] for i in item)
    if kind == 1:
        area = sum(NODES[i][1] * NODES[i][2] for i in item)
        emitted = sum(NODES[i][1] * NODES[i][2] * _k(i) ** 4 for i in item)
        net = sum(g * (_k(i) ** 4 - _k(j) ** 4) for i, j, g in pairs)
        fourth = (emitted - net + load / SIGMA) / area
    else:
        exchange = sum(g * _k(j) ** 4 for _, j, g in pairs)
        fourth = (exchange + (load / SIGMA if kind == 2 else 0.0)) / sum(g for _, _, g in pairs)
    return fourth**0.25 - TABS


@pytest.mark.parametrize("kind", [1, 2, 3, 4])
def test_the_four_sink_temperatures(model: ThermalModel, kind: int) -> None:
    value, error, codes = _tsink(model, "'#10-20'|'#30,50,99'", kind)
    assert value == pytest.approx(_expected({10, 20}, {30, 50, 99}, kind), rel=1e-13)
    assert (error, codes) == (0, set())


def test_a_blank_environment_is_the_rest_of_the_model(model: ThermalModel) -> None:
    value, error, _ = _tsink(model, "'PLATE'|' '", 3)
    assert value == pytest.approx(_expected({10, 20, 30}, {50, 99}, 3), rel=1e-13)
    assert error == 0


@pytest.mark.parametrize(
    ("groups", "kind", "error"),
    [
        ("'#10'|'#30'", 7, 1),
        ("'#10'|'#30'", 0, 1),
        ("'#99'|'#10'", 3, 2),
        ("'#10'|'#10,30'", 3, 3),
        ("'#20'|'#50'", 3, 5),
        ("'#77'|'#50'", 3, 5),
        ("'#20'|'#99'", 4, 6),
    ],
)
def test_an_undefined_sink_temperature_gives_nan_and_its_code(
    model: ThermalModel, groups: str, kind: int, error: int
) -> None:
    value, code, codes = _tsink(model, groups, kind)
    assert math.isnan(value)
    assert (code, codes) == (error, {"OPS_SINK_UNDEFINED"})


def test_no_emissivity_area_and_a_negative_fourth_power(model: ThermalModel) -> None:
    model.tmm.nodes.set_eps(20, 0.0)
    _, code, _ = _tsink(model, "'#20'|'#99'", 1)
    assert code == 5
    model.tmm.nodes.set_qs(20, -1.0e6)
    for kind in (1, 2):
        model.tmm.nodes.set_eps(20, 0.9)
        value, code, _ = _tsink(model, "'#20'|'#99'", kind)
        assert math.isnan(value)
        assert code == 4


USER = {"TLO": FType.DOUBLE, "TLOT": FType.DOUBLE, "THI": FType.DOUBLE, "THIT": FType.DOUBLE}


def test_user_node_entities_start_at_zero_and_keep_their_values(model: ThermalModel) -> None:
    view = _view(model, user_node_entities={**USER, "NHIT": FType.INTEGER, "TAG": FType.CHARACTER})
    run_block(
        view,
        "TS = TLO10",
        "CALL SETNDR('#10-20', 'TLO', 5.5D0, CURRENT)",
        "NHIT20 = 3",
        "TAG30 = 'HOT'",
        library=default_library(),
    )
    assert model.tmm.parameters.get_parameter("TS") == 0.0
    assert [float(view.lookup(f"TLO{n}").get()) for n in (10, 20, 30)] == [5.5, 5.5, 0.0]  # type: ignore[union-attr]
    assert view.lookup("NHIT20").get() == 3  # type: ignore[union-attr]
    assert view.lookup("TAG30").get() == "HOT".ljust(24)  # type: ignore[union-attr]
    assert view.user_entity("tlo") == "TLO"
    assert view.user_entity("TMAX") is None


def test_user_entity_names_of_one_letter_and_with_digits(model: ThermalModel) -> None:
    view = _view(model, user_node_entities={"X": FType.DOUBLE, "A1B": FType.INTEGER})
    run_block(view, "X10 = 2.5D0", "A1B20 = 7", "TS = X10 + A1B20", library=default_library())
    assert model.tmm.parameters.get_parameter("TS") == 9.5


def test_a_user_entity_of_no_node_is_an_error(model: ThermalModel) -> None:
    with pytest.raises(OpsRuntimeError):
        run_block(_view(model, user_node_entities=USER), "TS = TLO7", library=default_library())


def test_stormm_keeps_the_first_time_of_each_extreme(model: ThermalModel) -> None:
    view = _view(model, user_node_entities=USER, control={})
    run_block(
        view,
        "CALL SETNDR(' ', 'TLO', 1.0D10, CURRENT)",
        "CALL SETNDR(' ', 'THI', -1.0D10, CURRENT)",
        "TIMEN = 5.0D0",
        "CALL STORMM('T', 'TLO', 'TLOT', 'THI', 'THIT')",
        "T10 = 25.0D0",
        "T20 = 70.0D0",
        "TIMEN = 7.0D0",
        "CALL STORMM('T', 'TLO', 'TLOT', 'THI', 'THIT')",
        library=default_library(),
    )

    def read(name: str) -> float:
        return float(view.lookup(name).get())  # type: ignore[union-attr]

    assert [read(n) for n in ("TLO10", "TLOT10", "THI10", "THIT10")] == [20.0, 5.0, 25.0, 7.0]
    assert [read(n) for n in ("TLO20", "TLOT20", "THI20", "THIT20")] == [60.0, 5.0, 70.0, 7.0]
    assert [read(n) for n in ("TLO30", "TLOT30", "THI30", "THIT30")] == [40.0, 5.0, 40.0, 5.0]
    assert [read(n) for n in ("TLO99", "THI99")] == [-270.0, -270.0]


def test_stormm_needs_user_entities_to_store_into(model: ThermalModel) -> None:
    diagnostics = DiagnosticCollector()
    run_block(
        _view(model, user_node_entities=USER),
        "CALL STORMM('T', 'TLO', 'TLOT', 'C', 'THIT')",
        "CALL STORMM('TAG', 'TLO', 'TLOT', 'THI', 'THIT')",
        library=default_library(),
        diagnostics=diagnostics,
    )
    assert diagnostics.codes() == {"OPS_INVALID_ENTITY"}


def test_the_routines_are_in_the_default_library() -> None:
    assert {"TSINK", "STORMM"} <= set(default_library().names())
