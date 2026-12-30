"""The calculations of a scenario: they solve what its solvers, set by hand, would."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha import orbit as orb
from pycanha import scenario as sc
from pycanha.tmm import keys

from .submodels import repeated_numbers

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    not hasattr(pcc.tmm, "ThermostatHeater"), reason="this pycanha-core has no native heaters"
)

Attribute = pcc.tmm.DataModelAttribute
PERIOD = 6000.0
STEP = {"time_step": 20.0}
MISSION = orb.Mission(
    planet=orb.Planet.earth(),
    sun=orb.Sun(right_ascension=40.0, infinitely_far=True),
    orbit=orb.Keplerian(perigee_altitude=6.0e5, inclination=20.0),
    attitude=orb.LocalFrame(),
)


def scenario(*calculations: sc.Calculation, **changes: Any) -> sc.Scenario:
    """A heater that keeps the battery warmer in the second half of each period."""
    given: dict[str, Any] = {
        "heaters": [sc.Heater("battery", sensors=[1], loads=[1])],
        "modes": [
            sc.OperatingMode(
                "low", {2: 10.0}, heaters={"battery": sc.Thermostat(60.0, on=273.0, off=276.0)}
            ),
            sc.OperatingMode(
                "high", {2: 25.0}, heaters={"battery": sc.Thermostat(80.0, on=293.0, off=296.0)}
            ),
        ],
        "start": "low",
        "changes": [sc.ModeChange("high", time=3000.0), sc.ModeChange("low", time=PERIOD)],
        "period": PERIOD,
    }
    return sc.Scenario(calculations=calculations, **given | changes)


def a_model(written: sc.Scenario | None = None) -> pc.ThermalModel:
    model = pc.ThermalModel("battery")
    tmm = model.tmm
    for number, start, capacity in ((1, 285.0, 500.0), (2, 260.0, 200.0), (9, 230.0, 0.0)):
        node = pc.tmm.Node(number)
        node.type = pc.tmm.NodeType.BOUNDARY if number == 9 else pc.tmm.NodeType.DIFFUSIVE
        node.T, node.capacity = start, capacity
        tmm.add_node(node)
    tmm.add_conductive_coupling(1, 2, 1.0)
    tmm.add_radiative_coupling(2, 9, 0.3)
    (scenario() if written is None else written).write(model)
    return model


def temperatures(model: pc.ThermalModel) -> list[float]:
    return [model.tmm.nodes.get_T(number) for number in (1, 2)]


def an_orbit(**changes: Any) -> sc.Scenario:
    """A whole orbit that does not start at 0 of the clock."""
    times = 7000.0 + MISSION.period * np.linspace(0.0, 1.0, 37)
    return sc.Scenario(mission=MISSION, times=times, **changes)


def results(solver: object) -> pcc.tmm.DataModel:
    assert isinstance(solver, pc.solvers.transient.CrankNicolson)
    return solver.output_model


def lasts(case: sc.Scenario) -> tuple[float, float]:
    """When the only calculation of ``case`` starts and ends."""
    given = case.solver(pc.ThermalModel("empty"), case.calculations[0].name).settings()
    assert given.start_time is not None
    assert given.end_time is not None
    return given.start_time, given.end_time


# ------------------------------------------------------------------------- the same as by hand


def test_a_transient_is_that_of_the_solver() -> None:
    case = scenario(
        sc.Calculation(
            "one_period",
            "transient",
            STEP | {"output_interval": 100.0, "output_attributes": ["T", "QR"], "tolerance": 1e-5},
        )
    )
    model, by_hand = a_model(), a_model()
    output = results(case.solve(model.tmm)["one_period"])

    solver = by_hand.solvers.transient.crank_nicolson
    solver.set_simulation_time(0.0, PERIOD, 20.0, 100.0)
    solver.output_attributes = {Attribute.T, Attribute.QR}
    solver.tolerance = 1e-5
    solver.initialize()
    solver.solve()
    expected = solver.output_model

    np.testing.assert_array_equal(output.T.times, np.arange(0.0, PERIOD + 1.0, 100.0))
    np.testing.assert_array_equal(output.T.values, expected.T.values)
    np.testing.assert_array_equal(output.QR.values, expected.QR.values)
    assert set(np.unique(output.QR.values[:, 0])) == {0.0, 60.0, 80.0}
    assert model.tmm.thermal_data.models.model_names == ["one_period"]
    # The solver of the model is not the one that was used.
    assert model.solvers.transient.crank_nicolson.settings().to_dict() == {
        "solver_type": "CRANK_NICOLSON"
    }


def test_a_periodic_state_is_that_of_the_solver() -> None:
    settings = STEP | {"output_interval": 500.0}
    options = {"method": "ANDERSON", "tolerance": 1e-2, "max_periods": 200}
    case = scenario(
        sc.Calculation("cycle", "periodic", settings, periodic=options),
        heaters=(),
        modes=[sc.OperatingMode("low", {2: 10.0}), sc.OperatingMode("high", {2: 25.0})],
    )
    model, by_hand = a_model(case), a_model(case)
    found = case.solve(model)["cycle"]

    solver = by_hand.solvers.transient.periodic_state
    solver.set_simulation_time(0.0, PERIOD, 20.0, 500.0)
    given = pcc.solvers.transient.PeriodicSettings()
    given.method = pcc.solvers.transient.PeriodicMethod.ANDERSON
    given.tolerance, given.max_periods = 1e-2, 200
    solver.periodic = given
    solver.initialize()
    solver.solve()

    assert found.converged
    assert isinstance(found, pc.solvers.transient.PeriodicState)
    assert found.periodic == given
    np.testing.assert_array_equal(results(found).T.values, solver.output_model.T.values)


def test_a_periodic_state_takes_equal_steps_over_a_real_orbit() -> None:
    settings = {"time_step": 10.0, "output_interval": 60.0, "tolerance": 1e-9}
    options = {"tolerance": 1e-6, "settling_time_step": 100.0}
    case = an_orbit(
        modes=[sc.OperatingMode("on", {2: 25.0}), sc.OperatingMode("off")],
        start="on",
        changes=[
            sc.ModeChange("off", event="eclipse_entry"),
            sc.ModeChange("on", event="eclipse_exit"),
        ],
        calculations=[
            sc.Calculation("cycle", "periodic", settings, periodic=options),
            # The step that the periodic state takes, from its temperatures.
            sc.Calculation("orbit", "transient", settings | {"time_step": MISSION.period / 581}),
        ],
    )
    model = a_model(case)
    solvers = case.solve(model)
    cycle, orbit = solvers["cycle"], solvers["orbit"]
    assert isinstance(cycle, pc.solvers.transient.PeriodicState)
    assert cycle.converged
    period = MISSION.period
    assert cycle.time_step == pytest.approx(period / 581, rel=1e-12)
    for step, longest in ((cycle.time_step, 10.0), (cycle.periodic.settling_time_step, 100.0)):
        assert step is not None
        assert 0.98 * longest < step <= longest
        assert period / step == pytest.approx(round(period / step), abs=1e-6)
    # Another orbit from there comes back to the same temperatures.
    after = results(orbit).T.values
    np.testing.assert_allclose(after[-1], after[0], rtol=0.0, atol=1e-3)
    np.testing.assert_allclose(after[0], results(cycle).T.values[0], rtol=0.0, atol=1e-4)
    assert np.ptp(after[:, 1]) > 10.0


@pytest.mark.parametrize("step", [20.0, 0.1, 60.0, PERIOD / 57])
def test_a_step_that_divides_the_period_stays(step: float) -> None:
    case = scenario(sc.Calculation("cycle", "periodic", {"time_step": step}))
    assert case.solver(a_model(), "cycle").settings().time_step == pytest.approx(step, rel=1e-15)
    longer = scenario(sc.Calculation("cycle", "periodic", {"time_step": 1e9}))
    assert longer.solver(a_model(), "cycle").settings().time_step == PERIOD


@pytest.mark.parametrize(("time", "at"), [(None, 0.0), (4000.0, 4000.0)])
def test_a_steady_state_is_that_of_the_solver_at_its_time(time: float | None, at: float) -> None:
    settings = {"max_iterations": 2000, "tolerance": 1e-8}
    battery = sc.Heater("battery", sensors=[1], loads=[1], steady_damping=0.02)
    case = scenario(sc.Calculation("steady", "steady", settings, time=time), heaters=[battery])
    model, by_hand = a_model(case), a_model(case)
    model.tmm.time = 123.0
    assert case.solve(model)["steady"].converged

    model.tmm.time = 123.0
    case.solver(model, "steady")
    assert model.tmm.time == at

    by_hand.tmm.time = at
    solver = by_hand.solvers.steady.steady_state
    solver.max_iterations, solver.tolerance = 2000, 1e-8
    solver.initialize()
    solver.solve()
    assert temperatures(model) == temperatures(by_hand)
    assert (293.0 if time else 273.0) < temperatures(model)[0] < (296.0 if time else 276.0)


def test_the_results_of_each_steady_state_are_kept() -> None:
    settings = {"max_iterations": 2000, "output_attributes": ["T", "QI"]}
    case = scenario(
        sc.Calculation("low", "steady", settings, time=1000.0),
        sc.Calculation("high", "steady", settings | {"output_name": "hot"}, time=4000.0),
        heaters=[sc.Heater("battery", sensors=[1], loads=[1], steady_damping=0.02)],
    )
    model = a_model(case)
    model.tmm.stefan_boltzmann = 5.67e-8
    models = model.tmm.thermal_data.models
    solved = case.solve(model)["low"]
    assert solved.converged
    # Its memory is free, and what it stores is no setting of the solver.
    assert not solved.is_initialized()
    assert solved.settings().to_dict() == {"solver_type": "STEADY_STATE", "max_iterations": 2000}
    assert sorted(models.model_names) == ["hot", "low"]
    low, high = models.get_model("low"), models.get_model("hot")
    np.testing.assert_array_equal(low.T.times, [1000.0])
    np.testing.assert_array_equal(high.T.times, [4000.0])
    assert high.T.values[0, :2].tolist() == temperatures(model)
    assert high.stefan_boltzmann == model.tmm.stefan_boltzmann == 5.67e-8
    assert high.QI.values.tolist() == [[0.0, 25.0, 0.0]]
    assert low.QI.values.tolist() == [[0.0, 10.0, 0.0]]
    case.solve(model)
    assert sorted(models.model_names) == ["hot", "low"]
    assert low.T.values[0, 0] < high.T.values[0, 0] - 15.0
    assert (
        low.node_numbers
        == results(
            scenario(sc.Calculation("a", "transient", STEP)).solve(a_model())["a"]
        ).node_numbers
    )


def test_a_steady_state_keeps_the_nodes_of_the_submodels(tmp_path: Path) -> None:
    model = repeated_numbers(("panel",))
    case = sc.Scenario(calculations=[sc.Calculation("steady", "steady")])
    case.solve(model)
    model.save_results(tmp_path / "results.h5")
    kept = model.tmm.thermal_data.models.get_model("steady")
    assert set(kept.submodel_names) >= {"root", "panel"}
    assert kept.T.values[0].tolist() == [keys.get(model, "T", k) for k in keys.keys(model)]


def test_each_calculation_starts_where_the_one_before_ended() -> None:
    first = sc.Calculation("first", "transient", STEP | {"end_time": 1000.0})
    second = sc.Calculation(
        "second", "transient", STEP | {"start_time": 1000.0, "end_time": 2000.0}
    )
    solvers = scenario(first, second).solve(a_model())
    assert list(solvers) == ["first", "second"]
    before, after = (results(solver).T for solver in solvers.values())
    np.testing.assert_array_equal(before.times, [0.0, 1000.0])
    np.testing.assert_array_equal(after.times, [1000.0, 2000.0])
    np.testing.assert_array_equal(before.values[-1], after.values[0])


# --------------------------------------------------------------------------------- its times


@pytest.mark.parametrize("kind", ["transient", "periodic"])
def test_a_calculation_lasts_the_period_of_the_scenario(kind: str) -> None:
    case = an_orbit(calculations=[sc.Calculation("orbit", kind, STEP)])
    period = MISSION.period
    assert lasts(case) == pytest.approx((7000.0, 7000.0 + period))
    longer = an_orbit(calculations=[sc.Calculation("orbit", kind, STEP)], period=2.0 * period)
    assert lasts(longer) == pytest.approx((7000.0, 7000.0 + 2.0 * period))
    later = STEP | {"start_time": 9000.0}
    case = an_orbit(calculations=[sc.Calculation("orbit", kind, later)])
    assert lasts(case) == pytest.approx((9000.0, 9000.0 + period))
    longer = an_orbit(
        calculations=[sc.Calculation("orbit", kind, STEP | {"end_time": 7000.0 + 3.0 * period})]
    )
    assert lasts(longer) == pytest.approx((7000.0, 7000.0 + 3.0 * period))


def test_a_sequence_lasts_until_its_last_position() -> None:
    calculation = sc.Calculation("once", "transient", STEP | {"start_time": 8000.0})
    case = an_orbit(calculations=[calculation], periodic=False)
    assert lasts(case) == (8000.0, case.timeline().time[-1])


def test_a_model_alone_is_solved_without_a_mission_or_modes() -> None:
    hour = sc.Calculation("hour", "transient", STEP | {"end_time": 3600.0})
    steady = sc.Calculation("steady", "steady")
    solvers = sc.Scenario(calculations=[hour, steady]).solve(a_model(sc.Scenario()))
    np.testing.assert_array_equal(results(solvers["hour"]).T.times, [0.0, 3600.0])


@pytest.mark.parametrize("periods", [0.4, 0.9999, 1.5])
def test_a_periodic_state_is_of_whole_periods(periods: float) -> None:
    case = scenario(sc.Calculation("cycle", "periodic", STEP | {"end_time": periods * PERIOD}))
    with pytest.raises(ValueError, match=f"cycle lasts {periods} periods"):
        case.solver(a_model(), "cycle")


# ---------------------------------------------------------------------------------- the file


def test_the_file_keeps_the_calculations(tmp_path: Path) -> None:
    solver = a_model().solvers.transient.crank_nicolson
    solver.set_simulation_time(0.1 + 0.2, 1.0 / 3.0 * 1e4, 0.7, 7.0)
    solver.output_attributes = {Attribute.QR, Attribute.T}
    solver.time_step_mode = pcc.solvers.TimeStepMode.ADAPTIVE
    solver.pardiso.iparm = {23: 1, 7: 2}
    solver.reuse_factors = False
    by_hand = solver.settings().to_dict()
    case = scenario(
        sc.Calculation("steady", "steady", {"max_iterations": np.int64(50)}, time=10.0),
        sc.Calculation("by_hand", "transient", by_hand),
        sc.Calculation("cycle", "periodic", STEP, periodic={"max_periods": 7}),
    )
    from_solver = pcc.solvers.transient.PeriodicSettings()
    from_solver.max_periods = 7
    assert case.calculations[2] == sc.Calculation("cycle", "periodic", STEP, periodic=from_solver)
    assert case.save(tmp_path / "case.json") == ()
    read = sc.Scenario.load(tmp_path / "case.json")
    assert read.calculations == case.calculations
    kept = dict(by_hand)
    del kept["solver_type"]
    assert read.calculations[1].settings == kept
    # The options of a periodic state are all in it, so that they stay if a default changes.
    options: Any = read.calculations[2].periodic
    assert options["max_periods"] == 7
    assert options["method"] == "NEWTON_PICARD"
    assert read.solver(a_model(), "by_hand").settings().to_dict() == by_hand | {
        "output_name": "by_hand"
    }


def test_a_case_read_gives_the_same_results(tmp_path: Path) -> None:
    case = scenario(
        sc.Calculation("orbit", "transient", STEP | {"output_interval": 100.0}),
        sc.Calculation("cycle", "periodic", STEP | {"output_interval": 100.0}),
    )
    model = a_model()
    case.save(tmp_path / "case.json", model)
    expected = case.solve(model)
    found = sc.Scenario.load(tmp_path / "case.json").solve(sc.load_model(tmp_path / "case.json"))
    for name, solver in expected.items():
        np.testing.assert_array_equal(results(found[name]).T.values, results(solver).T.values)


def test_a_file_from_before_the_calculations_is_read(tmp_path: Path) -> None:
    scenario().save(tmp_path / "case.json")
    saved = json.loads((tmp_path / "case.json").read_text(encoding="utf-8"))
    assert saved.pop("calculations") == []
    (tmp_path / "case.json").write_text(json.dumps(saved), encoding="utf-8")
    assert sc.Scenario.load(tmp_path / "case.json").calculations == ()


def test_a_time_of_the_file_is_a_number(tmp_path: Path) -> None:
    scenario(sc.Calculation("steady", "steady", time=10.0)).save(tmp_path / "case.json")
    text = (tmp_path / "case.json").read_text(encoding="utf-8")
    for wrong in ('"10"', "true"):
        assert text.count('"time": 10.0') == 1
        edited = text.replace('"time": 10.0', f'"time": {wrong}')
        (tmp_path / "case.json").write_text(edited, encoding="utf-8")
        with pytest.raises(ValueError, match="the time of a Calculation is a float"):
            sc.Scenario.load(tmp_path / "case.json")


# ----------------------------------------------------------------------------- what is refused


@pytest.mark.parametrize(
    ("given", "why"),
    [
        ({"name": "two words"}, "letters, digits and underscores"),
        ({"kind": "static"}, "unknown kind 'static'; expected one of steady, transient, periodic"),
        ({"settings": {"tolerence": 1.0}}, "unknown setting 'tolerence'"),
        ({"settings": {"tolerance": -1.0}}, "'tolerance' must be positive"),
        ({"settings": {"tolerance": None}}, "the setting tolerance cannot be None"),
        ({"settings": {"pardiso.iparm": {1: "a"}}}, "the setting pardiso.iparm cannot be"),
        ({"settings": {"output_attributes": ["TT"]}}, "unknown output attribute 'TT'"),
        ({"periodic": {"max_periods": 3}}, "only a periodic state has periodic options"),
        (
            {"kind": "periodic", "periodic": {"periods": 3}},
            "unknown periodic option 'periods'; they",
        ),
        ({"kind": "periodic", "periodic": {"max_periods": 2.5}}, "max_periods cannot be 2.5"),
        ({"kind": "periodic", "periodic": {"method": "BEST"}}, "method cannot be 'BEST'"),
        ({"kind": "periodic", "periodic": {"tolerance": -1.0}}, "tolerance must be positive"),
        ({"kind": "periodic", "periodic": {"tolerance": float("inf")}}, "tolerance cannot be inf"),
        ({"kind": "periodic", "periodic": {"max_periods": True}}, "max_periods cannot be True"),
        ({"kind": "periodic", "periodic": {"method": 1}}, "method cannot be 1"),
        ({"settings": {"pardiso": {"level": "ONE_LEVEL"}}}, "the setting pardiso cannot be {"),
        ({"settings": {"solver_type": "STEADY_STATE"}}, "are of STEADY_STATE, and the calculation"),
        ({"kind": "periodic", "settings": {"time_step_mode": "ADAPTIVE"}}, "takes equal steps"),
        ({"kind": "steady", "settings": {"output_attributes": ["T", "KL"]}}, "got ['T', 'KL']"),
        ({"time": 3.0}, "a time is finite and of a steady state"),
        ({"kind": "steady", "time": float("nan")}, "a time is finite and of a steady state"),
    ],
)
def test_what_a_calculation_cannot_be(given: dict[str, Any], why: str) -> None:
    given = {"name": "a", "kind": "transient"} | given
    with pytest.raises(ValueError, match=re.escape(why)) as refused:
        sc.Calculation(**given)
    assert "calculation" in str(refused.value)


@pytest.mark.parametrize("name", ["settings", "periodic"])
def test_the_settings_are_by_name(name: str) -> None:
    given: dict[str, Any] = {name: [1.0]}
    with pytest.raises(TypeError, match=r"settings are values by name, got \[1.0\]"):
        sc.Calculation("a", "periodic", **given)


def in_modes(
    low: float = 10.0,
    name: str = "high",
    heat: float = 60.0,
    on: float = 273.0,
    off: float = 276.0,
) -> list[sc.OperatingMode]:
    """The modes of :func:`scenario`, with a change."""
    warm = {"battery": sc.Thermostat(heat, on=on, off=off)}
    hot = {"battery": sc.Thermostat(80.0, on=293.0, off=296.0)}
    return [
        sc.OperatingMode("low", {2: low}, heaters=warm),
        sc.OperatingMode(name, {2: 25.0}, heaters=hot),
    ]


@pytest.mark.parametrize(
    "changed",
    [
        {"modes": in_modes(low=11.0)},
        {"modes": in_modes(heat=61.0)},
        {"modes": in_modes(on=272.0)},
        {"modes": in_modes(off=277.0)},
        {"modes": in_modes(name="other"), "changes": [sc.ModeChange("other", time=3000.0)]},
        {"modes": [replace(mode, heaters={}) for mode in in_modes()]},
        {"heaters": [sc.Heater("battery", sensors=[2], loads={1: 3.0, 2: 1.0})]},
        {"heaters": [sc.Heater("battery", sensors=[1, 2], loads={1: 1.0, 2: 1.0})]},
        {
            "heaters": [
                sc.Heater("battery", sensors=[1, 2], loads={1: 3.0, 2: 1.0}, measure="maximum")
            ]
        },
        {"changes": [sc.ModeChange("high", time=3001.0), sc.ModeChange("low", time=PERIOD)]},
        {"changes": [sc.ModeChange("high", time=3000.0)]},
        {"period": PERIOD + 1.0},
    ],
)
def test_the_modes_of_another_scenario_are_not_solved(changed: dict[str, Any]) -> None:
    orbit = sc.Calculation("orbit", "transient", STEP)
    both = [sc.Heater("battery", sensors=[1, 2], loads={1: 3.0, 2: 1.0})]
    model = a_model(scenario(heaters=both, modes=in_modes()))
    scenario(orbit, heaters=both).solver(model, "orbit")
    case = scenario(orbit, **{"heaters": both} | changed)
    before = temperatures(model)
    with pytest.raises(ValueError, match="are not those of this scenario"):
        case.solver(model, "orbit")
    with pytest.raises(ValueError, match="are not those of this scenario"):
        case.solve(model)
    assert temperatures(model) == before
    case.write(model)
    case.solver(model, "orbit")


def test_a_sequence_is_not_solved_with_the_modes_of_a_period() -> None:
    # Their tables are the same, and only one repeats them.
    changes = [sc.ModeChange("high", time=2000.0), sc.ModeChange("low", time=4000.0)]
    orbit = sc.Calculation("orbit", "transient", STEP)
    given: dict[str, Any] = {"mission": MISSION, "times": [0.0, PERIOD], "changes": changes}
    model = a_model(scenario(**given))
    scenario(orbit, **given).solver(model, "orbit")
    with pytest.raises(ValueError, match="are not those of this scenario"):
        scenario(orbit, **given | {"period": None, "periodic": False}).solver(model, "orbit")


def test_a_model_that_lost_the_modes_is_not_solved() -> None:
    orbit = sc.Calculation("orbit", "transient", STEP)
    model = a_model()
    model.tmm.heaters.remove("heater_battery_low")
    with pytest.raises(ValueError, match="are not those of this scenario"):
        scenario(orbit).solve(model)
    model = a_model()
    model.tmm.formulas.remove_formula(model.tmm.entity("QI2"))
    model.tmm.parameters.remove_table("mode_low")
    with pytest.raises(ValueError, match="are not those of this scenario"):
        scenario(orbit).solve(model)
    model = a_model()
    assert sc.remove_modes(model) == 2
    with pytest.raises(ValueError, match="are not those of this scenario"):
        scenario(orbit).solve(model)


def test_a_scenario_without_modes_is_not_solved_with_those_of_another() -> None:
    orbit = sc.Calculation("orbit", "transient", STEP | {"output_attributes": ["T", "QI", "QR"]})
    model = a_model()
    bare = scenario(orbit, heaters=(), modes=(), start=None, changes=())
    alone = sc.Scenario(calculations=[sc.Calculation("steady", "steady")])
    for case, name in ((bare, "orbit"), (alone, "steady")):
        with pytest.raises(ValueError, match="are not those of this scenario"):
            case.solve(model)
        with pytest.raises(ValueError, match="are not those of this scenario"):
            case.solver(model, name)
    # Without modes, it takes those out, and needs no period for it.
    assert alone.write(model).removed == (
        "mode_low",
        "mode_high",
        "heater_battery_low",
        "heater_battery_high",
    )
    output = results(bare.solve(model)["orbit"])
    assert not output.QI.values.any()
    assert not output.QR.values.any()


@pytest.mark.parametrize(
    "change",
    [
        {"initially_on": True},
        {"power": 5.0},
        {"power_dependence": "CONSTANT", "power": 60.0},
        {"power_table": "heater_battery_high"},
        {"multiplier": 0.5},
        {"on_temperature": 270.0},
        {"steady_fraction": 0.5},
    ],
)
def test_a_thermostat_changed_by_hand_is_not_solved(change: dict[str, Any]) -> None:
    orbit = sc.Calculation("orbit", "transient", STEP)
    model = a_model()
    heaters: Any = model.tmm.heaters
    thermostat = heaters.thermostat("heater_battery_low")
    for name, value in change.items():
        kind = type(getattr(thermostat, name))
        setattr(thermostat, name, getattr(kind, value) if name == "power_dependence" else value)
    heaters.define("heater_battery_low", thermostat)
    with pytest.raises(ValueError, match="are not those of this scenario"):
        scenario(orbit).solver(model, "orbit")
    scenario().write(model)
    scenario(orbit).solver(model, "orbit")


def test_nothing_is_solved_if_a_calculation_is_wrong() -> None:
    orbit = sc.Calculation("orbit", "transient", STEP)
    model = a_model()
    before = temperatures(model)
    with pytest.raises(ValueError, match=r"calculation later: .* needs time_step"):
        scenario(orbit, sc.Calculation("later", "transient")).solve(model)
    assert temperatures(model) == before
    assert not model.tmm.thermal_data.models.model_names


def test_what_a_scenario_does_not_calculate() -> None:
    orbit = sc.Calculation("orbit", "transient", STEP)
    not_one: Any = ["orbit"]
    with pytest.raises(ValueError, match="two calculations have the same name"):
        scenario(orbit, sc.Calculation("Orbit", "steady"))
    with pytest.raises(ValueError, match="two outputs have the same name"):
        scenario(orbit, sc.Calculation("other", "transient", {"output_name": "orbit"}))
    with pytest.raises(ValueError, match="a periodic state needs a periodic scenario"):
        an_orbit(calculations=[sc.Calculation("a", "periodic")], periodic=False)
    with pytest.raises(TypeError, match="the calculations of a scenario are each a Calculation"):
        sc.Scenario(calculations=not_one)
    with pytest.raises(ValueError, match="no calculation is named cycle; they are orbit"):
        scenario(orbit).solver(a_model(), "cycle")
    settling = sc.Calculation("orbit_settling", "transient", STEP)
    with pytest.raises(ValueError, match="two outputs have the same name"):
        scenario(sc.Calculation("orbit", "periodic", STEP), settling)
    with pytest.raises(ValueError, match="orbit needs an end_time"):
        sc.Scenario(calculations=[orbit], periodic=False).solve(a_model(sc.Scenario()))
