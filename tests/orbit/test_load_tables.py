"""Orbital loads written into a thermal model as tables against time.

The model reads the loads back through its formulas at the solver's time: at
the positions, between them, past the end of one orbit, and in a transient
solve of one node against its closed-form answer.
"""

from __future__ import annotations

import math
import time as clock
from typing import cast

import numpy as np
import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha import orbit as orb
from pycanha.tmm import keys

from ..submodels import key, repeated_numbers

needs_tables = pytest.mark.skipif(
    not hasattr(pcc.parameters, "Origin"),
    reason="needs pycanha-core 0.25 (generated tables, periodic extrapolation)",
)

ENTRY = {
    "solar": pcc.tmm.NodeAttribute.QS,
    "albedo": pcc.tmm.NodeAttribute.QA,
    "infrared": pcc.tmm.NodeAttribute.QE,
}

PLANET = orb.Planet(radius=6.4e6, mu=4.0e14, ir_temperature=255.0, albedo=0.3)
SUN = orb.Sun(constant=1360.0, infinitely_far=True, declination=20.0)
NADIR = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity"))
#: node -> (normal, area, solar absorptance) of unshaded plates
PLATES = {
    1: (np.array([0.0, 0.0, 1.0]), 1.0, 0.3),
    2: (np.array([1.0, 0.0, 0.0]), 0.5, 0.8),
    3: (np.array([0.0, 0.6, -0.8]), 2.0, 0.5),
}


class PlateTracer:
    """Unshaded plates: alpha A max(0, n . d) at unit irradiance."""

    nodes = np.array(list(PLATES))

    def __call__(self, direction: np.ndarray, /) -> np.ndarray:
        return np.array(
            [a * area * max(0.0, float(n @ direction)) for n, area, a in PLATES.values()]
        )


def mission_timeline(step: float = 10.0) -> orb.Timeline:
    mission = orb.Mission(
        planet=PLANET,
        sun=SUN,
        orbit=orb.Keplerian(perigee_altitude=7.0e5, inclination=30.0),
        attitude=NADIR,
    )
    return mission.timeline(anomalies=orb.grid(0.0, 360.0, step=step))


def orbit_loads(tl: orb.Timeline) -> orb.OrbitalLoads:
    grid = orb.DirectionGrid.lat_long(n_longitude=72, n_latitude=36, samples=2)
    elements = [
        orb.Plate(node=node, normal=(n[0], n[1], n[2]), area=area, absorptance_solar=a)
        for node, (n, area, a) in PLATES.items()
    ]
    maps = orb.AnalyticMapProvider(grid=grid, elements=elements).direction_maps()
    return orb.orbital_loads(tl, maps, sunlight=orb.Sunlight(PlateTracer(), reuse_angle=0.0))


def model_with(nodes: list[int]) -> pc.ThermalModel:
    tm = pc.ThermalModel("loads")
    for number in nodes:
        tm.tmm.add_node(int(number))
    return tm


def random_loads(nodes: list[int], time: np.ndarray, seed: int, *, closed: bool) -> orb.NodeLoads:
    values = np.random.default_rng(seed).uniform(0.0, 50.0, (time.size, len(nodes)))
    if closed:
        values[-1] = values[0]
    return orb.NodeLoads(time=time, nodes=np.array(nodes), values=values)


class Untouchable:
    """A model stand-in that fails the test when the writer reads anything from it."""

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):  # pytest inspects module objects while collecting
            raise AttributeError(name)
        pytest.fail(f"the writer read {name!r} from the model before refusing")


UNTOUCHED = cast("pc.ThermalModel", Untouchable())


def entries_at(
    tm: pc.ThermalModel, times: np.ndarray, kind: str, nodes: np.ndarray | list[int]
) -> np.ndarray:
    """The entry of ``kind`` of each node (columns) after a callback at each time (rows)."""
    tmm = tm.tmm
    tmm.formulas.validate_for_execution()
    tmm.formulas.compile_formulas()
    tmm.formulas.lock_parameters_for_execution()
    rows = []
    try:
        for t in np.atleast_1d(times):
            tmm.time = float(t)
            tmm.callback_solver_loop()
            rows.append(keys.get_values(tmm, ENTRY[kind], nodes))
    finally:
        tmm.formulas.unlock_parameters()
    return np.array(rows)


def orbital_table_names(tm: pc.ThermalModel) -> set[str]:
    params = tm.tmm.parameters
    origin = pcc.parameters.Origin.ORBITAL_LOADS
    return {n.lower() for n in params.table_names() if params.table(n).origin == origin}


# ---------------------------------------------------------------------- no thermal model needed


def test_table_names() -> None:
    assert orb.table_name("solar", 12) == "orbit_qs_12"
    assert orb.table_name("albedo", 0) == "orbit_qa_0"
    assert orb.table_name("infrared", 7) == "orbit_qe_7"
    assert orb.table_name("solar", 12, 1) == "orbit_qs_12_1"
    assert orb.table_name("solar", 12, submodel="Panel") == "orbit_qs_panel__12"
    # Share 2 of node 1 of "p", and node 2 of "p_1" or "p__1": three tables.
    assert orb.table_name("solar", 1, 2, submodel="p") == "orbit_qs_p__1_2"
    assert orb.table_name("solar", 2, submodel="p_1") == "orbit_qs_p_1__2"
    assert orb.table_name("solar", 2, submodel="p__1") == "orbit_qs_p__1__2"
    with pytest.raises(ValueError, match="kind is one of"):
        orb.table_name("ir", 1)


def test_orbital_loads_gathers_planet_and_sunlight() -> None:
    tl = mission_timeline(step=30.0)
    loads = orbit_loads(tl)
    assert loads.solar is not None
    assert loads.albedo is not None
    assert loads.infrared is not None
    assert list(loads.kinds()) == ["solar", "albedo", "infrared"]
    np.testing.assert_array_equal(loads.time, tl.time)
    exact = orb.Sunlight(PlateTracer(), reuse_angle=0.0).loads(tl)
    np.testing.assert_array_equal(loads.solar.values, exact.values)
    assert np.any(loads.solar.values == 0.0)  # the orbit crosses the shadow
    assert np.all(loads.infrared.values[:, 0] > 0.0)  # the nadir plate always sees the planet

    only_sun = orb.orbital_loads(tl, sunlight=orb.Sunlight(PlateTracer()))
    assert list(only_sun.kinds()) == ["solar"]


def test_orbital_loads_must_share_their_times() -> None:
    time = np.array([0.0, 10.0, 20.0])
    with pytest.raises(ValueError, match="at least one"):
        orb.OrbitalLoads()
    with pytest.raises(ValueError, match="same times"):
        orb.OrbitalLoads(
            solar=random_loads([1], time, 0, closed=True),
            albedo=random_loads([1], time + 1.0, 0, closed=True),
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "equal loads at both ends"),
        ({"period": 15.0}, "more than the period"),
        ({"periodic": False, "period": 30.0}, "period is for periodic"),
        ({"end_tolerance": -1.0}, "end_tolerance"),
        ({"period": -5.0}, "period must be positive"),
    ],
)
def test_refused_before_the_model_is_touched(kwargs: dict[str, object], match: str) -> None:
    loads = orb.OrbitalLoads(
        solar=random_loads([1, 2], np.array([0.0, 10.0, 20.0]), 1, closed=False)
    )
    with pytest.raises(ValueError, match=match):
        loads.write(UNTOUCHED, **kwargs)  # type: ignore[arg-type]


def test_loads_a_table_cannot_hold_are_refused() -> None:
    tm = UNTOUCHED
    one = np.array([0.0])
    with pytest.raises(ValueError, match="at least two"):
        orb.OrbitalLoads(solar=random_loads([1], one, 0, closed=False)).write(tm)
    bad = random_loads([1, 2], np.array([0.0, 1.0, 2.0]), 0, closed=True).values.copy()
    bad[1, 0] = math.nan
    nan_loads = orb.NodeLoads(time=np.array([0.0, 1.0, 2.0]), nodes=np.array([1, 2]), values=bad)
    with pytest.raises(ValueError, match="not all finite"):
        orb.OrbitalLoads(albedo=nan_loads).write(tm)
    twice = orb.NodeLoads(time=np.array([0.0, 1.0]), nodes=np.array([1, 1]), values=np.ones((2, 2)))
    with pytest.raises(ValueError, match="distinct"):
        orb.OrbitalLoads(infrared=twice).write(tm)


# ---------------------------------------------------------------------- written into a model


@needs_tables
def test_round_trip_of_a_sequence() -> None:
    time = np.array([0.0, 10.0, 25.0, 60.0, 100.0])
    loads = orb.OrbitalLoads(
        solar=random_loads([3, 1, 7], time, 1, closed=False),
        albedo=random_loads([1, 7], time, 2, closed=False),
        infrared=random_loads([3], time, 3, closed=False),
    )
    tm = model_with([1, 3, 7, 9])
    report = loads.write(tm, periodic=False)
    assert report.tables == 6
    assert report.formulas == 6
    assert report.period is None
    assert not report.failed
    assert not report.kept_user_formulas

    params = tm.tmm.parameters
    table = params.table("orbit_qs_7")
    assert table.origin == pcc.parameters.Origin.ORBITAL_LOADS
    assert table.evaluated_at == ""  # called by its formula, not published as a parameter
    assert table.lookup_table.extrapolation_method == pcc.tmm.ExtrapolationMethod.CONSTANT
    np.testing.assert_array_equal(table.lookup_table.x, time)
    formula = tm.tmm.formulas.find("QS7")
    assert isinstance(formula, pcc.parameters.ExpressionFormula)
    assert formula.origin == pcc.parameters.Origin.ORBITAL_LOADS
    assert formula.expression.replace(" ", "") == "orbit_qs_7(time)"
    assert not params.contains("orbit_qs_7")

    middle = 0.5 * (time[:-1] + time[1:])
    for kind, given in loads.kinds().items():
        at_points = entries_at(tm, time, kind, given.nodes)
        np.testing.assert_allclose(at_points, given.values, rtol=1e-12, atol=0.0)
        between = entries_at(tm, middle, kind, given.nodes)
        expected = np.column_stack([np.interp(middle, time, c) for c in given.values.T])
        np.testing.assert_allclose(between, expected, rtol=1e-12)
        # outside the time line the end values are held, and the queries are recorded
        outside = entries_at(tm, np.array([-5.0, 150.0]), kind, given.nodes)
        np.testing.assert_allclose(outside, given.values[[0, -1]], rtol=1e-12)
    assert {r.table.lower() for r in params.table_ranges()} == orbital_table_names(tm)
    # nodes without a load keep their entries
    assert entries_at(tm, np.array([10.0]), "solar", np.array([9]))[0, 0] == 0.0


@needs_tables
def test_a_periodic_table_wraps_over_the_orbit() -> None:
    time = np.array([100.0, 130.0, 170.0, 250.0, 400.0])  # one period of 300 s
    given = random_loads([4, 5], time, 4, closed=True)
    tm = model_with([4, 5])
    report = orb.OrbitalLoads(infrared=given).write(tm)
    assert report.periodic
    assert report.period == pytest.approx(300.0)
    assert report.end_mismatch == {"infrared": 0.0}
    table = tm.tmm.parameters.table("orbit_qe_4")
    assert table.lookup_table.extrapolation_method == pcc.tmm.ExtrapolationMethod.PERIODIC

    probes = np.array([100.0, 115.0, 200.0, 333.0, 399.0])
    expected = np.column_stack([np.interp(probes, time, c) for c in given.values.T])
    for shift in (-900.0, -300.0, 0.0, 300.0, 3000.0):
        got = entries_at(tm, probes + shift, "infrared", given.nodes)
        np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert tm.tmm.parameters.table_ranges() == []


@needs_tables
def test_a_longer_period_closes_with_a_segment_back_to_the_start() -> None:
    time = np.array([0.0, 100.0, 300.0])
    given = random_loads([1], time, 5, closed=False)
    tm = model_with([1])
    report = orb.OrbitalLoads(solar=given).write(tm, period=400.0)
    assert report.period == 400.0
    first, last = given.values[0, 0], given.values[-1, 0]
    assert report.end_mismatch["solar"] == pytest.approx(abs(last - first))
    table = tm.tmm.parameters.table("orbit_qs_1").lookup_table
    np.testing.assert_array_equal(table.x, [0.0, 100.0, 300.0, 400.0])
    got = entries_at(tm, np.array([350.0, 400.0, 750.0]), "solar", given.nodes)[:, 0]
    np.testing.assert_allclose(got, [0.5 * (first + last), first, 0.5 * (first + last)])


@needs_tables
def test_unequal_ends_are_refused_as_the_core_does() -> None:
    time = np.array([0.0, 10.0, 20.0])
    values = np.array([[10.0, 1.0], [20.0, 2.0], [10.0, 1.0 + 1e-12]])
    loads = orb.OrbitalLoads(albedo=orb.NodeLoads(time=time, nodes=np.array([1, 2]), values=values))
    tm = model_with([1, 2])

    # the core refuses any difference
    with pytest.raises(ValueError, match="must be equal"):
        pcc.tmm.LookupTable1D(
            time,
            values[:, 1].copy(),
            pcc.tmm.InterpolationMethod.LINEAR,
            pcc.tmm.ExtrapolationMethod.PERIODIC,
        )
    with pytest.raises(ValueError, match="node 2"):
        loads.write(tm, end_tolerance=0.0)
    assert tm.tmm.parameters.table_names() == []
    assert len(tm.tmm.formulas) == 0

    # within the tolerance the last loads become the first ones
    report = loads.write(tm)
    assert report.end_mismatch["albedo"] == pytest.approx(1e-12, rel=1e-3)
    y = tm.tmm.parameters.table("orbit_qa_2").lookup_table.y
    assert y[-1] == y[0] == 1.0

    far = values.copy()
    far[-1, 0] = 11.0
    far_loads = orb.NodeLoads(time=time, nodes=np.array([1, 2]), values=far)
    with pytest.raises(ValueError, match="equal loads at both ends"):
        orb.OrbitalLoads(albedo=far_loads).write(tm)
    assert tm.tmm.parameters.table("orbit_qa_1").lookup_table.y[0] == 10.0


@needs_tables
def test_writing_again_replaces_the_last_write() -> None:
    time = np.array([0.0, 50.0, 100.0])
    tm = model_with([1, 2, 3])
    first = orb.OrbitalLoads(
        solar=random_loads([1, 2, 3], time, 6, closed=True),
        albedo=random_loads([1, 2, 3], time, 7, closed=True),
    )
    assert first.write(tm).tables == 6
    again = first.write(tm)
    assert (again.tables, again.formulas, again.removed) == (6, 6, ())
    assert len(tm.tmm.formulas) == 6
    assert np.all(entries_at(tm, np.array([25.0]), "albedo", np.array([1, 2, 3])) > 0.0)

    solar = random_loads([1, 2], time, 8, closed=True)
    report = orb.OrbitalLoads(solar=solar).write(tm)
    assert sorted(report.removed) == ["orbit_qa_1", "orbit_qa_2", "orbit_qa_3", "orbit_qs_3"]
    assert orbital_table_names(tm) == {"orbit_qs_1", "orbit_qs_2"}
    assert len(tm.tmm.formulas) == 2
    np.testing.assert_array_equal(entries_at(tm, np.array([25.0]), "albedo", [1, 2, 3]), 0.0)
    assert entries_at(tm, np.array([25.0]), "solar", [3])[0, 0] == 0.0
    np.testing.assert_allclose(entries_at(tm, np.array([0.0]), "solar", [1, 2])[0], solar.values[0])

    assert orb.remove_orbital_loads(tm) == 2
    assert orbital_table_names(tm) == set()
    assert len(tm.tmm.formulas) == 0
    np.testing.assert_array_equal(tm.tmm.nodes.get_values(ENTRY["solar"], np.array([1, 2])), 0.0)


@needs_tables
def test_user_formulas_and_tables_stay() -> None:
    time = np.array([0.0, 50.0, 100.0])
    tm = model_with([1, 2, 3])
    tm.tmm.formulas.add_formula("QS2", 5.0)
    tm.tmm.parameters.add_table(
        "orbit_qs_3", pcc.tmm.LookupTable1D(np.array([0.0, 1.0]), np.array([7.0, 7.0])), "time"
    )
    report = orb.OrbitalLoads(solar=random_loads([1, 2, 3], time, 9, closed=True)).write(tm)
    assert report.kept_user_formulas == ("QS2",)
    assert report.kept_user_tables == ("orbit_qs_3",)
    assert report.tables == 2
    assert report.formulas == 1
    kept = tm.tmm.formulas.find("QS2")
    assert kept is not None
    assert kept.origin == pcc.parameters.Origin.USER
    assert tm.tmm.parameters.table("orbit_qs_3").origin == pcc.parameters.Origin.USER
    assert entries_at(tm, np.array([40.0]), "solar", [2])[0, 0] == 5.0


@needs_tables
def test_nodes_and_names_the_model_lacks_are_refused() -> None:
    time = np.array([0.0, 50.0, 100.0])
    tm = model_with([1, 2])
    with pytest.raises(ValueError, match="nodes the model lacks: 9"):
        orb.OrbitalLoads(solar=random_loads([1, 9], time, 0, closed=True)).write(tm)
    tm.tmm.parameters.add_parameter("orbit_qa_2", 1.0)
    with pytest.raises(ValueError, match="orbit_qa_2"):
        orb.OrbitalLoads(albedo=random_loads([1, 2], time, 0, closed=True)).write(tm)
    assert tm.tmm.parameters.table_names() == []
    assert len(tm.tmm.formulas) == 0


@needs_tables
def test_round_trip_of_an_orbit() -> None:
    tl = mission_timeline(step=10.0)
    loads = orbit_loads(tl)
    tm = model_with(list(PLATES))
    report = loads.write(tm)
    assert report.tables == report.formulas == 9
    assert max(report.end_mismatch.values()) < 1e-9
    for kind, given in loads.kinds().items():
        got = entries_at(tm, tl.time, kind, given.nodes)
        np.testing.assert_allclose(got, given.values, rtol=1e-12, atol=1e-12)
        # a second orbit repeats the first
        got = entries_at(tm, tl.time + 2.0 * (tl.time[-1] - tl.time[0]), kind, given.nodes)
        np.testing.assert_allclose(got, given.values, rtol=1e-9, atol=1e-9)


@needs_tables
def test_a_transient_follows_a_sinusoidal_load() -> None:
    """C dT/dt = Q0 + Q1 sin(w t) - G (T - Tb): a periodic table of 200 positions, three orbits.

    The table starts at 1000 s on the mission clock and the solve at 0, so
    the load reaches the solver through the wrap. The tolerance covers the
    linear interpolation between positions (about 1e-3 K here). The same
    load written as a sequence, which holds its ends outside one orbit,
    misses the answer: the check can fail.
    """
    period, c, g, q0, q1, tb, t0 = 6000.0, 1000.0, 1.0, 50.0, 20.0, 250.0, 280.0
    w, tau = 2.0 * math.pi / period, c / g

    tm = pc.ThermalModel("sine")
    node = pc.tmm.Node(1)
    node.T = t0
    node.capacity = c
    sink = pc.tmm.Node(2)
    sink.T = tb
    sink.type = pc.tmm.NodeType.BOUNDARY
    tm.tmm.add_node(node)
    tm.tmm.add_node(sink)
    tm.tmm.add_conductive_coupling(1, 2, g)

    x = 1000.0 + np.linspace(0.0, period, 201)
    q = q0 + q1 * np.sin(w * x)
    loads = orb.OrbitalLoads(solar=orb.NodeLoads(time=x, nodes=np.array([1]), values=q[:, None]))
    assert loads.write(tm).period == pytest.approx(period)

    def solve() -> tuple[np.ndarray, np.ndarray]:
        tm.tmm.nodes.set_T(1, t0)
        solver = tm.solvers.transient.crank_nicolson
        solver.max_iterations = 50
        solver.tolerance = 1e-9
        solver.set_simulation_time(0.0, 3.0 * period, period / 400.0, 60.0)
        solver.initialize()
        solver.solve()
        assert solver.converged
        column = list(tm.tmm.nodes.node_numbers()).index(1)
        temperature = np.asarray(solver.output_model.T.values)[:, column]
        return np.asarray(solver.output_model.T.times), temperature

    times, temperature = solve()
    gain = q1 / g / (1.0 + (w * tau) ** 2)
    a = t0 - tb - q0 / g + gain * w * tau
    exact = (
        tb
        + q0 / g
        + gain * (np.sin(w * times) - w * tau * np.cos(w * times))
        + a * np.exp(-times / tau)
    )
    assert np.ptp(temperature[times > 2.0 * period]) > 20.0  # the load does swing it
    assert np.max(np.abs(temperature - exact)) < 5e-3
    assert tm.tmm.parameters.table_ranges() == []

    loads.write(tm, periodic=False)
    times, temperature = solve()
    assert np.max(np.abs(temperature - exact)) > 1.0
    assert tm.tmm.parameters.table_ranges() != []


@needs_tables
def test_timing_of_1000_nodes_and_200_positions() -> None:
    n_nodes, n_positions = 1000, 200
    nodes = list(range(1, n_nodes + 1))
    time = np.linspace(0.0, 6000.0, n_positions + 1)
    loads = orb.OrbitalLoads(
        solar=random_loads(nodes, time, 11, closed=True),
        albedo=random_loads(nodes, time, 12, closed=True),
        infrared=random_loads(nodes, time, 13, closed=True),
    )
    tm = model_with(nodes)
    tmm = tm.tmm
    probes = np.random.default_rng(14).uniform(-6000.0, 12000.0, 200)

    def per_callback_us() -> float:
        tmm.formulas.validate_for_execution()
        tmm.formulas.compile_formulas()
        tmm.formulas.lock_parameters_for_execution()
        try:
            start = clock.perf_counter()
            for t in probes:
                tmm.time = float(t)
                tmm.callback_solver_loop()
            return (clock.perf_counter() - start) / probes.size * 1e6
        finally:
            tmm.formulas.unlock_parameters()

    no_loads_us = per_callback_us()
    start = clock.perf_counter()
    report = loads.write(tm)
    write_s = clock.perf_counter() - start
    start = clock.perf_counter()
    again = loads.write(tm)
    rewrite_s = clock.perf_counter() - start
    assert report.tables == again.tables == report.formulas == 3 * n_nodes

    start = clock.perf_counter()
    tmm.formulas.validate_for_execution()
    tmm.formulas.compile_formulas()
    compile_s = clock.perf_counter() - start
    callback_us = per_callback_us()
    got = tmm.nodes.get_values(ENTRY["albedo"], np.array([1, 500, 1000], dtype=np.int64))
    wrapped = (probes[-1] - time[0]) % (time[-1] - time[0]) + time[0]
    albedo = loads.kinds()["albedo"].values
    expected = [np.interp(wrapped, time, albedo[:, n - 1]) for n in (1, 500, 1000)]
    np.testing.assert_allclose(got, expected, rtol=1e-12)

    print(  # shown with pytest -s
        f"{3 * n_nodes} tables of {n_positions + 1} points: write {write_s:.3g} s, "
        f"again {rewrite_s:.3g} s, compile {compile_s:.3g} s, callback {callback_us:.4g} us "
        f"({no_loads_us:.3g} us without loads)"
    )
    # generous bounds: they catch a cost that grows with the square of the size
    assert write_s < 30.0
    assert rewrite_s < 30.0
    assert callback_us < 50_000.0


# ---------------------------------------------------- nodes of submodels with the same number


@needs_tables
def test_loads_of_nodes_of_no_submodel_beside_submodels() -> None:
    time = np.array([0.0, 50.0, 100.0])
    tm = repeated_numbers()
    solar = random_loads([1, 2], time, 21, closed=True)
    orb.OrbitalLoads(solar=solar).write(tm)
    assert orbital_table_names(tm) == {"orbit_qs_1", "orbit_qs_2"}
    twins = [key(tm, "panel", 1), key(tm, "box", 1)]
    got = entries_at(tm, time[:2], "solar", [1, 2, *twins])
    np.testing.assert_allclose(got[:, :2], solar.values[:2])
    np.testing.assert_array_equal(got[:, 2:], 0.0)


@needs_tables
def test_loads_of_the_same_number_in_two_submodels() -> None:
    time = np.array([0.0, 50.0, 100.0])
    tm = repeated_numbers()
    nodes = [key(tm, "box", 1), 1, key(tm, "panel", 1)]
    solar = random_loads(nodes, time, 22, closed=True)
    report = orb.OrbitalLoads(solar=solar).write(tm)
    assert (report.tables, report.formulas, report.failed) == (3, 3, ())
    names = {"orbit_qs_1", "orbit_qs_panel__1", "orbit_qs_box__1"}
    assert orbital_table_names(tm) == names
    np.testing.assert_allclose(entries_at(tm, time[:2], "solar", nodes), solar.values[:2])

    # The entry a later write no longer drives is set to zero, in its own submodel, also
    # when the submodel has another name by now.
    box = tm.tmm.submodel_id("box")
    assert box is not None
    tm.tmm.rename_submodel(box, "case")
    fewer = random_loads(nodes[1:], time, 23, closed=True)
    report = orb.OrbitalLoads(solar=fewer).write(tm)
    assert report.removed == ("orbit_qs_box__1",)
    got = entries_at(tm, time[:1], "solar", nodes)[0]
    np.testing.assert_allclose(got, [0.0, *fewer.values[0]])

    assert orb.remove_orbital_loads(tm) == 2
    np.testing.assert_array_equal(keys.get_values(tm, ENTRY["solar"], nodes), 0.0)


@needs_tables
def test_a_tabled_load_follows_the_temperature_of_its_own_node() -> None:
    time = np.array([0.0, 50.0, 100.0])
    tm = repeated_numbers()
    panel = key(tm, "panel", 1)
    # absorptance = T / 1000, traced at 0.3
    tm.tmm.parameters.add_table(
        "paint", pcc.tmm.LookupTable1D(np.array([0.0, 1000.0]), np.array([0.0, 1.0]))
    )
    columns = orb.TabledColumns(
        nodes=np.array([panel]), tables=("paint",), reference=np.array([0.3])
    )
    values = np.full((3, 1), 60.0)
    loads = orb.NodeLoads(
        time=time,
        nodes=np.array([panel]),
        values=values,
        tabled=orb.TabledShares(columns=columns, values=values),
    )
    report = orb.OrbitalLoads(solar=loads).write(tm)
    assert report.failed == ()
    assert orbital_table_names(tm) == {"orbit_qs_panel__1", "orbit_qs_panel__1_1"}
    # panel:1 is at 311 K, node 1 at 291 K.
    np.testing.assert_allclose(entries_at(tm, time[:1], "solar", [panel])[0], 60.0 * 0.311 / 0.3)


@needs_tables
def test_a_user_formula_added_since_keeps_its_entry() -> None:
    time = np.array([0.0, 50.0, 100.0])
    tm = model_with([1, 2])
    tm.tmm.formulas.add_formula("QS2", 5.0)
    orb.OrbitalLoads(solar=random_loads([1, 2], time, 24, closed=True)).write(tm)
    tm.tmm.formulas.apply_formulas()
    orb.remove_orbital_loads(tm)
    np.testing.assert_array_equal(keys.get_values(tm, ENTRY["solar"], [1, 2]), [0.0, 5.0])


def test_refused_nodes_of_submodels_are_named() -> None:
    time = np.array([0.0, 50.0, 100.0])
    tm = repeated_numbers()
    absent = [key(tm, "panel", 5), keys.key(1, 7)]
    with pytest.raises(ValueError, match="nodes the model lacks: panel:5, #7:1"):
        orb.OrbitalLoads(solar=random_loads([1, *absent], time, 0, closed=True)).write(tm)
    with pytest.raises(ValueError, match="non-negative node numbers"):
        orb.OrbitalLoads(solar=random_loads([key(tm, "panel", -1)], time, 0, closed=True)).write(tm)
    opened = orb.NodeLoads(
        time=time, nodes=np.array([key(tm, "box", 2)]), values=np.array([[1.0], [2.0], [3.0]])
    )
    with pytest.raises(ValueError, match="load of node box:2 changes"):
        orb.OrbitalLoads(solar=opened).write(tm)
