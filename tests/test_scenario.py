"""Scenarios: when each operating mode is on, what it puts in a model, and its file."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha import orbit as orb
from pycanha import scenario as sc
from pycanha.tmm import keys

from .submodels import key, repeated_numbers

if TYPE_CHECKING:
    from pathlib import Path

SCIENCE = sc.OperatingMode("science", {1: 30.0, "panel:1": "p_radio / 2"})
SAFE = sc.OperatingMode("Safe", {1: 4.0, 2: 1.5})


def mission(**changes: Any) -> orb.Mission:
    given: dict[str, Any] = {
        "planet": orb.Planet.earth(),
        "sun": orb.Sun(right_ascension=40.0, infinitely_far=True),
        "orbit": orb.Keplerian(perigee_altitude=6.0e5, inclination=20.0),
        "attitude": orb.LocalFrame(),
    }
    return orb.Mission(**given | changes)


def eclipses(**changes: Any) -> sc.Scenario:
    """Safe in the shadow of one orbit, science in the sunlight."""
    given: dict[str, Any] = {
        "mission": mission(),
        "anomalies": orb.grid(0.0, 360.0, step=10.0),
        "modes": [SCIENCE, SAFE],
        "start": "science",
        "changes": [
            sc.ModeChange("Safe", event="eclipse_entry"),
            sc.ModeChange("science", event="eclipse_exit"),
        ],
    }
    return sc.Scenario(**given | changes)


def by_time(*changes: tuple[float, str], **settings: Any) -> sc.Scenario:
    """Science from the start, and changes at times of the clock."""
    return sc.Scenario(
        modes=[SCIENCE, SAFE],
        start="science",
        changes=[sc.ModeChange(mode, time=time) for time, mode in changes],
        **settings,
    )


def a_model() -> pc.ThermalModel:
    model = repeated_numbers(("panel",))
    for owner in ("", "panel"):
        keys.set_value(model, "qi", key(model, owner, 1), 0.0)
    model.tmm.parameters.add_parameter("p_radio", 50.0)
    return model


def loads_at(model: pc.ThermalModel, time: float) -> dict[str, float]:
    """The QI other than zero that a solver would see at ``time``."""
    model.tmm.time = time
    model.tmm.callback_solver_loop()
    found = {keys.label(model, k): keys.get(model, "qi", k) for k in keys.keys(model)}
    return {node: load for node, load in found.items() if load}


# ---------------------------------------------------------------------- when each mode is on


def test_the_modes_change_at_the_eclipses() -> None:
    scenario = eclipses()
    entry, leave = scenario.timeline().events
    assert (entry.kind, leave.kind) == ("eclipse_entry", "eclipse_exit")
    assert scenario.schedule() == (
        (0.0, "science"),
        (entry.time, "Safe"),
        (leave.time, "science"),
    )


def test_a_period_that_starts_in_the_shadow_starts_in_the_mode_of_the_last_change() -> None:
    dark = orb.Keplerian(perigee_altitude=6.0e5, inclination=20.0, raan=220.0)
    scenario = eclipses(mission=mission(orbit=dark))
    leave, entry = scenario.timeline().events
    expected = ((0.0, "Safe"), (leave.time, "science"), (entry.time, "Safe"))
    assert scenario.schedule() == expected
    # A sequence has no orbit before it, so it starts as told.
    once = replace(scenario, periodic=False)
    assert once.schedule() == ((0.0, "science"), (entry.time, "Safe"))


@pytest.mark.parametrize("raan", [10.0, 155.0, 290.0])
@pytest.mark.parametrize("drifts", [True, False])
@pytest.mark.parametrize("closed", [True, False])
def test_the_modes_are_those_of_the_shadow_wherever_the_orbit_starts(
    raan: float, drifts: bool, closed: bool
) -> None:
    # The clock is far from 0, some orbits start on the edge of the shadow itself, and with the
    # drift that edge is not where the period closes.
    orbit = orb.Keplerian(
        perigee_altitude=6.0e5, inclination=20.0, raan=raan, epoch_time=1.7e9, secular_j2=drifts
    )
    flight = mission(orbit=orbit)
    edges = [e.anomaly for e in flight.timeline(anomalies=[0.0, 360.0]).events]
    assert len(edges) == 2
    for start in (0.0, *edges, *(edge + 0.1 for edge in edges), *(edge - 0.1 for edge in edges)):
        positions = start + np.arange(0.0, 361.0 if closed else 360.0, 10.0)
        scenario = eclipses(
            mission=flight, anomalies=positions, period=None if closed else flight.period
        )
        times, modes = zip(*scenario.schedule(), strict=True)
        assert times[0] == scenario.timeline().time[0]
        sampled = times[0] + np.linspace(1.0, flight.period - 1.0, 400)
        sampled = sampled[np.min(np.abs(sampled[:, None] - np.array(times)), axis=1) > 1e-3]
        lit = flight.timeline(times=sampled).sunlit_fraction == 1.0
        on = [modes[k] for k in np.searchsorted(times, sampled, side="right") - 1]
        assert on == ["science" if sun else "Safe" for sun in lit]


def test_an_eclipse_in_the_part_of_the_period_without_positions() -> None:
    path = mission().timeline(anomalies=orb.grid(0.0, 200.0, step=5.0))
    assert len(path.events) == 1
    ephemeris = orb.Ephemeris(time=path.time, position=path.position, velocity=path.velocity)
    with pytest.raises(ValueError, match="add positions up to it"):
        eclipses(
            mission=mission(orbit=ephemeris), anomalies=None, period=mission().period
        ).schedule()


def test_the_settings_of_the_time_line_are_those_of_the_scenario() -> None:
    plain, offset = eclipses(), eclipses(eclipse_offset=1.0)
    assert len(offset.timeline()) == len(plain.timeline()) + 4
    with pytest.raises(ValueError, match="event_step"):
        eclipses(event_step=2.0).timeline()


def test_a_delay_past_the_end_goes_on_in_the_next_period() -> None:
    scenario = eclipses()
    entry, leave = scenario.timeline().events
    period = scenario.timeline().time[-1]
    late = period - leave.time + 100.0
    delayed = replace(
        scenario, changes=[scenario.changes[0], replace(scenario.changes[1], delay=late)]
    )
    start, back, safe = delayed.schedule()
    assert start == (0.0, "Safe")
    assert back == (pytest.approx(100.0), "science")
    assert safe == (entry.time, "Safe")
    early = replace(scenario, changes=[replace(c, delay=-60.0) for c in scenario.changes])
    assert [time for time, _ in early.schedule()] == [0.0, entry.time - 60.0, leave.time - 60.0]


def test_without_eclipses_the_mode_is_the_first_one() -> None:
    polar = orb.Keplerian(perigee_altitude=6.0e5, inclination=90.0, raan=130.0)
    scenario = eclipses(mission=mission(orbit=polar))
    assert scenario.timeline().events == ()
    assert scenario.schedule() == ((0.0, "science"),)


def test_changes_at_times_of_the_clock_of_a_mission() -> None:
    late = mission(orbit=orb.Keplerian(perigee_altitude=6.0e5, epoch_time=5000.0))
    changes = [sc.ModeChange("Safe", time=5100.0), sc.ModeChange("science", time=9000.0)]
    expected = ((5000.0, "science"), (5100.0, "Safe"), (9000.0, "science"))
    assert eclipses(mission=late, changes=changes).schedule() == expected
    model = a_model()
    eclipses(mission=late, changes=changes[:1], periodic=False).write(model)
    after = late.period + 6000.0
    assert [loads_at(model, t).get("1") for t in (0.0, 5099.0, 5100.0, after)] == [30, 30, 4, 4]


def test_changes_at_times() -> None:
    once = by_time((300.0, "science"), (100.0, "Safe"), periodic=False)
    assert once.schedule() == ((0.0, "science"), (100.0, "Safe"), (300.0, "science"))
    # What changed before the clock starts has changed already.
    earlier = by_time((-50.0, "Safe"), (100.0, "science"), periodic=False)
    assert earlier.schedule() == ((0.0, "Safe"), (100.0, "science"))
    repeated = by_time((100.0, "Safe"), period=1000.0)
    assert repeated.schedule() == ((0.0, "Safe"),)
    # The end of a period is the start of the next one.
    seam = by_time((400.0, "Safe"), (1000.0 - 1e-9, "science"), period=1000.0)
    assert seam.schedule() == ((0.0, "science"), (400.0, "Safe"))


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (lambda: sc.OperatingMode("a mode"), "letters, digits"),
        (lambda: sc.OperatingMode("a", {1: 2.0, "1": 3.0}), "given twice"),
        (lambda: sc.OperatingMode("a", {1: math.nan}), "node 1 is nan"),
        (lambda: sc.ModeChange("a"), "one of the two"),
        (lambda: sc.ModeChange("a", time=1.0, event="eclipse_exit"), "one of the two"),
        (lambda: sc.ModeChange("a", event="sunrise"), "unknown event 'sunrise'"),
        (lambda: sc.ModeChange("a", time=1.0, delay=2.0), "not from a time"),
        (lambda: sc.ModeChange("a", time=math.inf), "finite times"),
        (lambda: sc.ModeChange("a", event="eclipse_exit", delay=math.nan), "finite times"),
        (lambda: eclipses(modes=[SCIENCE]), "no mode is named Safe"),
        (lambda: eclipses(modes=[SAFE, replace(SCIENCE, name="SAFE")]), "same name"),
        (lambda: eclipses(start=None), "needs its start"),
        (lambda: eclipses(mission=None, anomalies=None), "need a mission"),
        (lambda: eclipses(mission=mission(eclipse="penumbra")), "has no eclipse_entry"),
        (lambda: eclipses(periodic=False, period=10.0), "of a periodic scenario"),
        (lambda: eclipses(period=10.0).schedule(), "more than the period"),
        (lambda: eclipses(anomalies=orb.grid(0.0, 350.0, step=10.0)).schedule(), "whole orbits"),
        (lambda: by_time((5.0, "Safe")).schedule(), "needs a period"),
        (lambda: by_time((50.0, "Safe"), period=10.0).schedule(), "out of the period"),
        (
            lambda: by_time((5.0, "Safe"), (5.0, "science"), period=10.0).schedule(),
            "both at 5 s",
        ),
    ],
)
def test_what_is_refused(wrong: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        wrong()


# ---------------------------------------------------------------------- in a model


def test_the_loads_follow_the_modes_in_every_period() -> None:
    model = a_model()
    written = by_time((100.0, "Safe"), (400.0, "science"), period=1000.0).write(model)
    assert written.nodes == 3
    assert written.replaced == ()
    for start in (0.0, 1000.0, 7000.0):
        assert loads_at(model, start) == {"1": 30.0, "panel:1": 25.0}
        assert loads_at(model, start + 100.0) == {"1": 4.0, "2": 1.5}
        assert loads_at(model, start + 399.0) == {"1": 4.0, "2": 1.5}
        assert loads_at(model, start + 400.0) == {"1": 30.0, "panel:1": 25.0}
    model.tmm.parameters.set_parameter(sc.POWER_FACTOR, 1.1)
    model.tmm.parameters.set_parameter("p_radio", 20.0)
    assert loads_at(model, 0.0) == pytest.approx({"1": 33.0, "panel:1": 11.0})


def test_writing_again_replaces_the_modes_and_nothing_else() -> None:
    model = a_model()
    tmm = model.tmm
    by_time((100.0, "Safe"), periodic=False).write(model)
    tmm.parameters.set_parameter(sc.POWER_FACTOR, 2.0)
    # What the user does with the modes and the factor, and a table with a name like theirs.
    tmm.formulas.add_formula("GL(1,2)", "5 * mode_safe(time)")
    tmm.formulas.add_formula("QR1", f"3 * {sc.POWER_FACTOR} * mode_safe(time)")
    submodel = keys.submodel(key(model, "panel", 2))
    panel = pc.parameters.Entity.qi(tmm.network, 2, submodel=submodel)
    tmm.formulas.add_formula(panel, f"{sc.POWER_FACTOR} * 7")
    tmm.add_time_variable("mode_shape", [0.0, 1.0], [0.0, 1.0], pc.tmm.InterpolationMethod.STEP)

    other = sc.Scenario(
        modes=[SAFE, sc.OperatingMode("off")],
        start="Safe",
        changes=[sc.ModeChange("off", time=50.0)],
        periodic=False,
    )
    written = other.write(model)
    assert written.removed == ("mode_science",)
    assert written.replaced == ()
    assert loads_at(model, 0.0) == {"1": 8.0, "2": 3.0, "panel:2": 14.0}
    assert tmm.conductive_couplings.get_coupling_value(1, 2) == 5.0
    assert tmm.nodes.get_qr(1) == 6.0
    assert loads_at(model, 1e9) == {"panel:2": 14.0}
    assert tmm.conductive_couplings.get_coupling_value(1, 2) == 0.0

    tmm.formulas.remove_formula("GL(1,2)")
    tmm.formulas.remove_formula("QR1")
    loads_at(model, 0.0)
    assert sc.remove_modes(model) == 2
    assert loads_at(model, 0.0) == {"panel:2": 14.0}
    assert tmm.parameters.table_names() == ["mode_shape"]

    tmm.formulas.remove_formula(panel)
    other.write(model)
    assert sc.remove_modes(model) == 2
    assert not tmm.parameters.contains(sc.POWER_FACTOR)
    assert sc.remove_modes(model) == 0


def test_a_load_that_the_modes_replace_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    model = a_model()
    model.tmm.nodes.set_qi(2, 7.0)
    scenario = by_time(periodic=False)
    warned: list[str] = []
    monkeypatch.setattr(pc.log, "warning", warned.append)
    assert scenario.write(model).replaced == (("QI2", 7.0),)
    assert "QI2 = 7 W" in warned[0]
    assert scenario.write(model).replaced == ()


def test_a_first_mode_that_is_never_on_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    warned: list[str] = []
    monkeypatch.setattr(pc.log, "warning", warned.append)
    by_time((100.0, "Safe"), (400.0, "science"), period=1000.0).write(a_model())
    by_time((-100.0, "Safe"), periodic=False).write(a_model())
    by_time(period=1000.0).write(a_model())
    sc.Scenario(period=1000.0).write(a_model())
    # Not of an eclipse: this start is for an orbit without them.
    eclipses(modes=[SCIENCE, SAFE, sc.OperatingMode("no_eclipse")], start="no_eclipse").write(
        a_model()
    )
    assert warned == []
    by_time((100.0, "Safe"), period=1000.0).write(a_model())
    assert len(warned) == 1
    assert "science is never on" in warned[0]


def test_a_power_goes_into_the_model_as_it_was_given() -> None:
    model = a_model()
    mode = sc.OperatingMode("on", {1: 1.0 / 3.0, 2: "p_radio + 1"})
    off = sc.OperatingMode("off")
    changes = [sc.ModeChange("off", time=5.0)]
    sc.Scenario(modes=[mode, off], start="on", changes=changes, periodic=False).write(model)
    assert loads_at(model, 9.0) == {}
    assert model.tmm.parameters.table_ranges() == []
    assert loads_at(model, 0.0) == {"1": 1.0 / 3.0, "2": 51.0}
    model.tmm.parameters.set_parameter(sc.POWER_FACTOR, 2.0)
    assert loads_at(model, 0.0) == {"1": 2.0 / 3.0, "2": 102.0}


@pytest.mark.parametrize("name", [sc.POWER_FACTOR, "Modes_Power_Factor"])
def test_the_factor_may_be_there_before(name: str) -> None:
    model = a_model()
    model.tmm.parameters.add_parameter(name, 3.0)
    scenario = by_time(periodic=False)
    for _ in range(2):
        scenario.write(model)
        assert loads_at(model, 0.0) == {"1": 90.0, "panel:1": 75.0}
    assert sc.remove_modes(model) == 2
    assert loads_at(model, 0.0) == {}


def test_a_factor_that_no_formula_can_read() -> None:
    model = a_model()
    model.tmm.parameters.add_parameter(sc.POWER_FACTOR, 1)
    with pytest.raises(ValueError, match="number with decimals"):
        by_time(periodic=False).write(model)
    assert model.tmm.parameters.table_names() == []


@pytest.mark.parametrize(
    ("power", "message"),
    [
        ({77: 1.0}, "no node 77"),
        ({"box:1": 1.0}, "no node box:1"),
        ({"one": 1.0}, "no node one"),
        ({1: "p_radoi / 2"}, "mode_new, node 1: .*p_radoi"),
        ({"panel:1": 1.0, "Panel:1": 2.0}, "given twice"),
        ({2: 1.0}, "QI2 already has a formula"),
        ({1: "10 * mode_safe(time)"}, "cannot depend on a mode, and it calls mode_safe"),
    ],
)
def test_a_scenario_refused_leaves_the_model_as_it_was(power: Any, message: str) -> None:
    model = a_model()
    by_time(periodic=False).write(model)
    model.tmm.formulas.remove_formula("QI2")
    model.tmm.formulas.add_formula("QI2", "p_radio * 2")
    before = loads_at(model, 0.0)
    new = sc.Scenario(modes=[sc.OperatingMode("new", power)], start="new", periodic=False)
    with pytest.raises(ValueError, match=message):
        new.write(model)
    assert loads_at(model, 0.0) == before
    assert set(model.tmm.parameters.table_names()) == {"mode_science", "mode_safe"}


def test_a_name_of_the_user_is_not_taken() -> None:
    model = a_model()
    model.tmm.parameters.add_parameter("mode_safe", 3.0)
    with pytest.raises(ValueError, match="already has mode_safe"):
        by_time(periodic=False).write(model)
    assert model.tmm.parameters.table_names() == []


def test_a_transient_takes_the_energy_of_the_modes() -> None:
    # A node alone, heated with 30 W but for 300 s of each 1000 s with 4 W.
    model = pc.ThermalModel("alone")
    node = pc.tmm.Node(1)
    node.T, node.capacity = 300.0, 500.0
    model.tmm.add_node(node)
    scenario = sc.Scenario(
        modes=[sc.OperatingMode("on", {1: 30.0}), sc.OperatingMode("low", {1: 4.0})],
        start="on",
        changes=[sc.ModeChange("low", time=200.0), sc.ModeChange("on", time=500.0)],
        period=1000.0,
    )
    scenario.write(model)
    solver = model.solvers.transient.crank_nicolson
    solver.set_simulation_time(0.0, 2000.0, 10.0, 1000.0)
    solver.initialize()
    solver.solve()
    solver.deinitialize()
    energy = 700.0 * 30.0 + 300.0 * 4.0
    expected = 300.0 + np.arange(3) * energy / 500.0
    np.testing.assert_allclose(solver.output_model.T.values[:, 0], expected, rtol=1e-9)


@pytest.mark.skipif(
    not hasattr(pcc.tmm, "ThermostatHeater"), reason="this pycanha-core has no native heaters"
)
def test_a_heater_follows_a_mode() -> None:
    model = a_model()
    by_time((100.0, "Safe"), periodic=False).write(model)
    nodes = pc.tmm.HeaterNodes()
    nodes.sensors, nodes.loads, nodes.load = [2], [2], pc.tmm.HeaterLoad.QR
    heater = pc.tmm.ThermostatHeater()
    heater.nodes = nodes
    heater.on_temperature, heater.off_temperature = 1000.0, 1001.0
    heater.power_dependence = pc.tmm.PowerDependence.TIME
    heater.power_table, heater.multiplier = "mode_safe", 12.0
    model.tmm.heaters.define("survival", heater)
    solver = model.solvers.transient.crank_nicolson
    for end, power in ((90.0, 0.0), (200.0, 12.0)):
        solver.set_simulation_time(0.0, end, 10.0, end)
        solver.initialize()
        solver.solve()
        assert model.tmm.heaters.status("survival").power == power
        solver.deinitialize()


# ---------------------------------------------------------------------- the file


def every_class() -> list[sc.Scenario]:
    """Scenarios that hold, between them, each class a file may hold."""
    planet = orb.Planet(
        radius=6.4e6,
        mu=4.0e14,
        albedo=orb.SurfaceMap(values=np.array([[0.1, 0.2], [0.3, 1.0 / 3.0]])),
        ir_temperature=255.0,
    )
    spinning = orb.Pointing(
        primary=("+Z", "nadir"),
        secondary=((1.0, 0.1, 0.0), "velocity"),
        euler=orb.Euler(phi=[[0.0, 0.0], [100.0, 45.0]], psi=np.float64(3.0), omega_rate=0.1),
    )
    path = mission().timeline(times=np.linspace(0.0, 5800.0, 60))
    ephemeris = orb.Ephemeris(time=path.time, position=path.position, velocity=path.velocity)
    named = {"name": "caso «frío» [1  2]", "period": 6000.0}
    penumbra = orb.EclipseModel.PENUMBRA
    changes = [sc.ModeChange("Safe", event="umbra_entry", delay=-0.1)]
    return [
        eclipses(mission=mission(planet=planet, attitude=spinning), **named),
        eclipses(
            mission=mission(orbit=ephemeris, eclipse=penumbra), anomalies=None, changes=changes
        ),
        by_time((100.0, "Safe"), periodic=False),
        sc.Scenario(mission=mission(), times=[0.0, 1.0 / 3.0], periodic=False),
    ]


@pytest.mark.parametrize("which", range(4))
def test_a_file_gives_the_same_scenario(tmp_path: Path, which: int) -> None:
    scenario = every_class()[which]
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    scenario.save(first)
    read = sc.Scenario.load(first)
    read.save(second)
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
    assert (read.name, read.modes, read.changes) == (
        scenario.name,
        scenario.modes,
        scenario.changes,
    )
    assert read.schedule() == scenario.schedule()
    if scenario.mission is not None:
        was, now = scenario.timeline(), read.timeline()
        assert [(e.time, e.kind) for e in now.events] == [(e.time, e.kind) for e in was.events]
        for name in ("time", "position", "attitude", "sunlit_fraction", "solar_constant"):
            np.testing.assert_array_equal(getattr(now, name), getattr(was, name))


class NamedAttitude(NamedTuple):
    """An attitude law of the user, which is also a tuple."""

    turn: float

    def body_to_inertial(self, state: orb.OrbitState) -> np.ndarray:
        return orb.LocalFrame().body_to_inertial(state)


def test_a_number_put_among_the_nodes_of_a_mode(tmp_path: Path) -> None:
    """The names of a JSON file are texts, those of a dictionary may be anything."""
    mode = sc.OperatingMode("on", {10: 1.0})
    power: Any = mode.power
    power[20] = 30.0
    sc.Scenario(modes=[mode], start="on").save(tmp_path / "case.json")
    again = sc.Scenario.load(tmp_path / "case.json").modes[0]
    assert again.power == {"10": 1.0, "20": 30.0}


def test_a_file_that_cannot_be_written_or_read(tmp_path: Path) -> None:
    path = tmp_path / "scenario.json"
    by_time(periodic=False).save(path)
    text = path.read_text(encoding="utf-8")
    turning = orb.LocalFrame(euler=orb.Euler(phi=lambda t: 2.0 * t))
    with pytest.raises(TypeError, match="cannot be saved"):
        eclipses(mission=mission(attitude=turning)).save(path)
    assert path.read_text(encoding="utf-8") == text

    with pytest.raises(TypeError, match="cannot be saved"):
        eclipses(mission=mission(attitude=NamedAttitude(1.0))).save(path)
    with pytest.raises(ValueError, match="JSON"):
        eclipses(mission=mission(sun=orb.Sun(temperature=math.inf))).save(path)
    assert path.read_text(encoding="utf-8") == text

    sun = {"type": "Sun"}
    for changed, message in (
        ({"format": "other"}, "not a pycanha scenario"),
        ({"format_version": 3}, "version 3; this pycanha reads 1 and 2"),
        ({"mission": {"type": "Rover"}}, "a Rover"),
        ({"mission": {"type": "Mission", "planet": sun}}, "planet of a Mission is a Planet"),
        ({"mission": sun | {"infinitely_far": "false"}}, "infinitely_far of a Sun is a bool"),
        ({"periodic": "false"}, "periodic of a Scenario is a bool"),
        ({"radiators": []}, "a Scenario has no radiators"),
    ):
        path.write_text(json.dumps(json.loads(text) | changed), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            sc.Scenario.load(path)
    path.write_text(text.replace('"2": 1.5', '"1": 1.5'), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated in 1, 1"):
        sc.Scenario.load(path)
