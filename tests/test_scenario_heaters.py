"""Scenarios: the heaters, with a thermostat of their own in each mode."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha import scenario as sc

from .submodels import repeated_numbers

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    not hasattr(pcc.tmm, "ThermostatHeater"), reason="this pycanha-core has no native heaters"
)

BATTERY = sc.Heater("Battery", sensors=[1], loads=[1])
WARM = sc.Thermostat(60.0, on=293.0, off=296.0)
COLD = sc.Thermostat(50.0, on=273.0, off=276.0)


def scenario(*by_mode: dict[str, sc.Thermostat], **changes: Any) -> sc.Scenario:
    """Modes a, b... with these thermostats, each on for 5000 s, over and over."""
    names = "abcd"[: len(by_mode)]
    given: dict[str, Any] = {
        "heaters": [BATTERY],
        "modes": [sc.OperatingMode(n, heaters=t) for n, t in zip(names, by_mode, strict=True)],
        "start": "a",
        "changes": [sc.ModeChange(n, time=5000.0 * i) for i, n in enumerate(names)],
        "period": 5000.0 * len(names),
    }
    return sc.Scenario(**given | changes)


def a_mode(heaters: Any) -> sc.OperatingMode:
    return sc.OperatingMode("a", heaters=heaters)


def a_model(battery: float = 295.0) -> pc.ThermalModel:
    """A battery, which loses heat to a sink at 230 K through a panel."""
    model = pc.ThermalModel("battery")
    tmm = model.tmm
    for number, start, capacity in ((1, battery, 500.0), (2, 260.0, 200.0), (9, 230.0, 0.0)):
        node = pc.tmm.Node(number)
        node.type = pc.tmm.NodeType.BOUNDARY if number == 9 else pc.tmm.NodeType.DIFFUSIVE
        node.T, node.capacity = start, capacity
        tmm.add_node(node)
    tmm.add_conductive_coupling(1, 2, 1.0)
    tmm.add_conductive_coupling(2, 9, 1.0)
    return model


def solve(model: pc.ThermalModel, end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The times, and the temperature and the QR of node 1 at the end of each step of 5 s."""
    solver = model.solvers.transient.crank_nicolson
    attribute = pcc.tmm.DataModelAttribute
    solver.output_attributes = {attribute.T, attribute.QR}
    solver.set_simulation_time(0.0, end, 5.0, 5.0)
    solver.initialize()
    solver.solve()
    solver.deinitialize()
    output = solver.output_model
    return np.asarray(output.T.times), output.T.values[:, 0], output.QR.values[:, 0]


def test_each_mode_keeps_its_own_temperatures() -> None:
    model = a_model()
    written = scenario({"Battery": WARM}, {"Battery": COLD}, {}).write(model)
    names = ("heater_battery_a", "heater_battery_b")
    assert written.thermostats == {"Battery": names}
    assert tuple(model.tmm.heaters.names) == names
    times, temperature, load = solve(model, 30000.0)
    mode = (times // 5000.0).astype(int) % 3
    settled = (times % 5000.0) > 2500.0
    for number, (low, high) in enumerate(((293.0, 296.0), (273.0, 276.0))):
        there = temperature[settled & (mode == number)]
        assert low - 1.0 < there.min() < low + 0.5
        assert high - 0.5 < there.max() < high + 1.0
    assert set(load[mode == 0]) <= {0.0, 60.0}
    assert set(load[mode == 1]) == {0.0, 50.0}
    assert set(load[mode == 2]) == {0.0}
    assert temperature[mode == 2].min() < 260.0


def test_modes_with_the_same_temperatures_share_a_thermostat() -> None:
    model = a_model()
    stronger = replace(WARM, power=80.0)
    written = scenario({"Battery": WARM}, {"Battery": stronger}).write(model)
    assert written.thermostats == {"Battery": ("heater_battery",)}
    times, temperature, load = solve(model, 20000.0)
    first = times % 10000.0 < 5000.0
    assert set(load[first]) == {0.0, 60.0}
    assert set(load[~first]) == {0.0, 80.0}
    assert temperature.min() > 292.0
    # Its totals are those of the heater in all the modes.
    status = model.tmm.heaters.status("heater_battery")
    assert status.duty_cycle == pytest.approx((load[1:] > 0.0).mean())


def test_the_heater_goes_into_the_model_as_it_was_given() -> None:
    model = a_model(battery=295.0)
    heater = sc.Heater(
        "h",
        sensors=[1, "2"],
        loads={"1": 3.0, 2: 1.0},
        measure="minimum",
        steady_damping=0.2,
    )
    scenario({"h": WARM}, heaters=[heater]).write(model.tmm)
    given = model.tmm.heaters.thermostat("heater_h")
    assert given is not None
    assert given.nodes.sensors == [1, 2]
    assert given.nodes.loads == [1, 2]
    assert given.nodes.factors == [0.75, 0.25]
    assert given.nodes.measure == pcc.tmm.MeasureMethod.MINIMUM
    assert (given.on_temperature, given.off_temperature) == (293.0, 296.0)
    assert given.steady_damping == 0.2
    # Node 2 is at 260 K.
    model.tmm.heaters.begin_solve(model.tmm, steady=False)
    model.tmm.heaters.update(model.tmm)
    assert model.tmm.nodes.get_qr(1) == 45.0
    assert model.tmm.nodes.get_qr(2) == 15.0


@pytest.mark.parametrize("what", ["sensors", "loads"])
def test_a_node_of_a_submodel_is_refused(what: str) -> None:
    # Until pycanha-core has heaters that reach them.
    model = repeated_numbers(("panel",))
    heater = replace(BATTERY, **{what: ["panel:2"]})
    with pytest.raises(ValueError, match="panel:2, and the heaters of pycanha-core"):
        scenario({"Battery": WARM}, heaters=[heater]).write(model)
    assert model.tmm.heaters.names == []


@pytest.mark.parametrize(("time", "low", "high"), [(0.0, 293.0, 296.0), (6000.0, 273.0, 276.0)])
def test_a_steady_state_takes_the_mode_of_its_time(time: float, low: float, high: float) -> None:
    model = a_model()
    heater = replace(BATTERY, steady_damping=0.02)
    scenario({"Battery": WARM}, {"Battery": COLD}, heaters=[heater]).write(model)
    model.tmm.time = time
    solver = model.solvers.steady.steady_state
    solver.max_iterations = 500
    solver.initialize()
    solver.solve()
    assert solver.converged
    temperature = model.tmm.nodes.get_T(1)
    assert low < temperature < high
    # The heater gives what the battery loses.
    assert model.tmm.nodes.get_qr(1) == pytest.approx(0.5 * (temperature - 230.0), rel=1e-3)


def test_writing_again_replaces_the_heaters_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warned: list[str] = []
    monkeypatch.setattr(pc.log, "warning", warned.append)
    model = a_model()
    heaters, nodes = model.tmm.heaters, model.tmm.nodes
    nodes.set_qr(1, 7.0)
    first = scenario({"Battery": WARM}, {"Battery": COLD})
    assert first.write(model).replaced == (("QR1", 7.0),)
    own = heaters.thermostat("heater_battery_a")
    assert own is not None
    panel = own.nodes
    panel.sensors, panel.loads = [2], [2]
    own.nodes = panel
    heaters.define("heater_of_the_user", own)
    nodes.set_qr(1, 60.0)
    second = scenario({"Battery": COLD}, {}).write(model)
    assert second.removed == ("heater_battery_a", "heater_battery_b")
    assert second.replaced == ()
    assert set(heaters.names) == {"heater_of_the_user", "heater_battery"}
    nodes.set_qr(1, 50.0)
    assert sc.remove_modes(model) == 2
    assert heaters.names == ["heater_of_the_user"]
    assert nodes.get_qr(1) == 0.0
    assert model.tmm.parameters.table_names() == []
    assert len(warned) == 1


@pytest.mark.parametrize(
    ("heater", "message"),
    [
        ({"sensors": [77]}, "no node 77, which heater Battery reads"),
        ({"loads": ["box:1"]}, "no node box:1, which heater Battery heats"),
        ({"loads": ["1", " 1"]}, "heats a node that is given in two ways"),
        ({"loads": [2]}, "QR2 already has a formula, and heater Battery"),
        ({"name": "mine"}, "already has heater_mine"),
        ({"name": "table"}, "already has heater_table"),
    ],
)
def test_a_heater_refused_leaves_the_model_as_it_was(heater: Any, message: str) -> None:
    model = a_model()
    tmm = model.tmm
    scenario({"Battery": WARM}).write(model)
    own = tmm.heaters.thermostat("heater_battery")
    assert own is not None
    tmm.heaters.define("heater_mine", own)
    tmm.parameters.add_parameter("heater_table", 1.0)
    tmm.formulas.add_formula("QR2", "2 * heater_table")
    refused = replace(BATTERY, **heater)
    with pytest.raises(ValueError, match=message):
        scenario({refused.name: COLD}, heaters=[refused]).write(model)
    left = tmm.heaters.thermostat("heater_battery")
    assert left is not None
    assert left.on_temperature == 293.0
    assert set(tmm.parameters.table_names()) == {"mode_a", "heater_battery"}


def test_a_heater_of_the_user_on_the_same_node_is_not_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warned: list[str] = []
    monkeypatch.setattr(pc.log, "warning", warned.append)
    model = a_model()
    controller = pc.tmm.PidHeater()
    nodes = pc.tmm.HeaterNodes()
    nodes.sensors, nodes.loads, nodes.load = [1], [1], pc.tmm.HeaterLoad.QR
    controller.nodes, controller.set_point = nodes, 296.0
    controller.proportional_gain = 5.0
    model.tmm.heaters.define("own", controller)
    model.tmm.heaters.begin_solve(model.tmm, steady=False)
    model.tmm.heaters.update(model.tmm)
    assert model.tmm.nodes.get_qr(1) == 5.0
    assert scenario({"Battery": replace(WARM, on=295.0)}).write(model).replaced == ()
    assert warned == []
    model.tmm.heaters.begin_solve(model.tmm, steady=False)
    model.tmm.heaters.update(model.tmm)
    assert model.tmm.nodes.get_qr(1) == 65.0

    # But a load by the side of a heater that writes the QI is.
    model = a_model()
    nodes.load = pc.tmm.HeaterLoad.QI
    controller.nodes = nodes
    model.tmm.heaters.define("own", controller)
    model.tmm.nodes.set_qr(1, 7.0)
    assert scenario({"Battery": WARM}).write(model).replaced == (("QR1", 7.0),)


def test_a_heater_that_no_mode_uses_writes_nothing() -> None:
    model = a_model()
    model.tmm.formulas.add_formula("QR1", "3")
    written = scenario({}, {}).write(model)
    assert written.thermostats == {"Battery": ()}
    assert model.tmm.heaters.names == []
    assert model.tmm.parameters.table_names() == ["mode_a", "mode_b"]
    # No dissipation to scale either.
    assert not model.tmm.parameters.contains(sc.POWER_FACTOR)


def test_what_the_user_makes_of_the_table_of_a_heater() -> None:
    model = a_model()
    tmm = model.tmm
    first = scenario({"Battery": WARM})
    first.write(model)
    tmm.parameters.add_parameter(sc.POWER_FACTOR, 1.0)
    # Of the user: it reads the factor, but the table of no mode.
    tmm.formulas.add_formula("QI2", f"{sc.POWER_FACTOR} * heater_battery(time)")
    first.write(model)
    assert tmm.formulas.contains("QI2")
    calls = sc.OperatingMode("a", {1: "heater_battery(time)"})
    with pytest.raises(ValueError, match="it calls heater_battery"):
        replace(first, modes=[calls]).write(model)


def test_two_thermostats_of_one_name() -> None:
    model = a_model()
    heaters = [BATTERY, sc.Heater("battery_a", sensors=[2], loads=[2])]
    both = {"Battery": WARM, "battery_a": WARM}
    with pytest.raises(ValueError, match="same name"):
        scenario(both, {"Battery": COLD}, heaters=heaters).write(model)
    assert model.tmm.heaters.names == []


def test_a_core_without_heaters(monkeypatch: pytest.MonkeyPatch) -> None:
    model = a_model()
    monkeypatch.delattr(pcc.tmm, "HeaterNodes")
    with pytest.raises(NotImplementedError, match="heater Battery needs a pycanha-core"):
        scenario({"Battery": WARM}).write(model)
    assert model.tmm.parameters.table_names() == []


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (lambda: replace(BATTERY, name="a b"), "letters, digits"),
        (lambda: replace(BATTERY, sensors=[]), "its sensors are none"),
        (lambda: replace(BATTERY, loads=[1, "1"]), "its loads are none, or one"),
        (lambda: replace(BATTERY, loads={1: 1.0, 2: -1.0}), "not negative"),
        (lambda: replace(BATTERY, loads={1: 0.0}), "not negative"),
        (lambda: replace(BATTERY, loads={1: math.nan}), "not negative"),
        (lambda: replace(BATTERY, loads={1: math.inf}), "not negative"),
        (lambda: replace(BATTERY, sensors="12"), "lists of nodes"),
        (lambda: replace(BATTERY, loads="12"), "lists of nodes"),
        (lambda: replace(BATTERY, loads=((1, 3.0), (2, 1.0))), "lists of nodes"),
        (lambda: replace(BATTERY, measure="mean"), "expected average, minimum, maximum"),
        (lambda: replace(BATTERY, steady_damping=0.0), "in \\(0, 1\\]"),
        (lambda: replace(BATTERY, steady_damping=1.5), "in \\(0, 1\\]"),
        (lambda: replace(WARM, power=-1.0), "not negative"),
        (lambda: replace(WARM, power=math.inf), "not negative"),
        (lambda: replace(WARM, on=0.0), "in kelvin"),
        (lambda: replace(WARM, on=297.0), "in kelvin"),
        (lambda: replace(WARM, on=-10.0), "in kelvin"),
        (lambda: replace(WARM, off=math.inf), "in kelvin"),
        (lambda: a_mode({"Battery": 20.0}), "gives a Thermostat by name"),
        (lambda: a_mode({1: WARM}), "gives a Thermostat by name"),
        (lambda: a_mode(None), "gives a Thermostat by name"),
        (lambda: scenario({}, heaters=[WARM]), "each a Heater"),
        (lambda: scenario({"battery": WARM}), "no heater is named battery; they are Battery"),
        (lambda: scenario({}, heaters=[BATTERY, replace(BATTERY, name="BATTERY")]), "two heaters"),
    ],
)
def test_what_is_refused(wrong: Any, message: str) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        wrong()


def test_the_limits_of_what_is_accepted() -> None:
    # A thermostat with no band, one without power and a node without a part of it.
    model = a_model()
    heater = replace(BATTERY, loads={1: 1.0, 2: 0.0})
    step = sc.Thermostat(0.0, on=290.0, off=290.0)
    scenario({"Battery": step}, heaters=[heater]).write(model)
    given = model.tmm.heaters.thermostat("heater_battery")
    assert given is not None
    assert given.nodes.factors == [1.0, 0.0]


def test_a_file_gives_the_same_heaters(tmp_path: Path) -> None:
    path = tmp_path / "scenario.json"
    # A name that the file also uses for its own.
    other = sc.Heater("type", sensors=["panel:1"], loads={1: 0.1, 2: 0.7}, measure="maximum")
    saved = scenario({"Battery": WARM, "type": COLD}, {"type": WARM}, heaters=[BATTERY, other])
    saved.save(path)
    read = sc.Scenario.load(path)
    assert read.heaters == saved.heaters
    assert read.modes == saved.modes
    text = path.read_text(encoding="utf-8")
    for was, now, message in (
        ('"off": 296.0', '"of": 296.0', "a Thermostat has no of"),
        ('"power": 60.0', '"power": true', "power of a Thermostat is a float, got True"),
        ('"type": "Heater",', "", "each a Heater"),
    ):
        assert was in text
        path.write_text(text.replace(was, now), encoding="utf-8")
        with pytest.raises((ValueError, TypeError), match=message):
            sc.Scenario.load(path)
