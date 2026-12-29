"""Orbital loads that follow a temperature-dependent absorptance.

A face absorbs ``a`` times the light that reaches it. The loads keep, per
node and table, the share absorbed by faces whose absorptance is a table, so
the load at another temperature is the traced load plus that share times
``a(T) / a_traced - 1``: exact for light that comes straight from the source,
off by at most the bound for light other faces reflect diffusely.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import pycanha_core as pcc
import pytest
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix

import pycanha as pc
from pycanha import orbit as orb
from pycanha.orbit.loads import traced_absorptance

if TYPE_CHECKING:
    from numpy.typing import NDArray

needs_tables = pytest.mark.skipif(
    not hasattr(pcc.parameters, "Origin"),
    reason="needs pycanha-core 0.25 (generated tables, periodic extrapolation)",
)

PLANET = orb.Planet(radius=6.4e6, mu=4.0e14, ir_temperature=255.0, albedo=0.3)
SUN = orb.Sun(constant=1360.0, infinitely_far=True, declination=20.0)
NADIR = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity"))
#: the paint: solar absorptivity 0.2 at 200 K to 0.9 at 400 K, emissivity 0.8 to 0.4
T_TABLE = np.array([200.0, 400.0])
ALPHA_TABLE = np.array([0.2, 0.9])
EPS_TABLE = np.array([0.8, 0.4])


def alpha(t: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.interp(t, T_TABLE, ALPHA_TABLE), dtype=np.float64)


def eps(t: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.interp(t, T_TABLE, EPS_TABLE), dtype=np.float64)


def timeline(step: float = 10.0) -> orb.Timeline:
    mission = orb.Mission(
        planet=PLANET,
        sun=SUN,
        orbit=orb.Keplerian(perigee_altitude=7.0e5, inclination=30.0),
        attitude=NADIR,
    )
    return mission.timeline(anomalies=orb.grid(0.0, 360.0, step=step))


class Paint(TypedDict, total=False):
    """The tables of a painted plate, as keyword arguments of Plate."""

    solar_table: str
    infrared_table: str


def plates(*, tables: bool, a_solar: float = 0.3, a_ir: float = 0.6) -> list[orb.Plate]:
    """Node 1: a painted nadir plate and an untabled side plate; node 2: a painted wake plate."""
    paint: Paint = {"solar_table": "alpha_paint", "infrared_table": "eps_paint"} if tables else {}
    return [
        orb.Plate(
            node=1,
            normal=(0.0, 0.0, 1.0),
            area=1.0,
            absorptance_solar=a_solar,
            absorptance_infrared=a_ir,
            **paint,
        ),
        orb.Plate(node=1, normal=(0.0, 1.0, 0.0), area=0.5, absorptance_solar=0.8),
        orb.Plate(
            node=2,
            normal=(-0.6, 0.0, 0.8),
            area=2.0,
            absorptance_solar=a_solar,
            absorptance_infrared=a_ir,
            **paint,
        ),
    ]


def maps_of(elements: list[orb.Plate]) -> orb.DirectionMaps:
    grid = orb.DirectionGrid.lat_long(n_longitude=36, n_latitude=18, samples=2)
    return orb.AnalyticMapProvider(grid=grid, elements=elements).direction_maps()


class Tracer:
    """Unshaded plates under the Sun, with the painted ones as tabled columns."""

    nodes = np.array([1, 2])
    tabled = orb.TabledColumns(
        nodes=np.array([1, 2]),
        tables=("alpha_paint", "alpha_paint"),
        reference=np.array([0.3, 0.3]),
    )

    def __call__(self, direction: NDArray[np.float64], /) -> NDArray[np.float64]:
        lit = [max(0.0, float(np.dot(p.normal, direction))) * p.area for p in plates(tables=True)]
        painted = [0.3 * lit[0], 0.3 * lit[2]]
        return np.array([painted[0] + 0.8 * lit[1], painted[1], *painted])


# ---------------------------------------------------------------------- no thermal model needed


def test_traced_absorptance_reads_the_single_precision_value_as_given() -> None:
    assert traced_absorptance(float(np.float32(0.3))) == 0.3
    assert traced_absorptance(0.25) == 0.25
    assert traced_absorptance(float(np.float32(0.123456))) == 0.123456


def test_tabled_columns_are_checked() -> None:
    with pytest.raises(ValueError, match="one node, one table"):
        orb.TabledColumns(nodes=np.array([1]), tables=("a", "b"), reference=np.array([0.3]))
    with pytest.raises(ValueError, match="positive"):
        orb.TabledColumns(nodes=np.array([1]), tables=("a",), reference=np.array([0.0]))
    with pytest.raises(ValueError, match="repeat"):
        orb.TabledColumns(nodes=np.array([1, 1]), tables=("a", "A"), reference=np.array([0.3, 0.3]))
    columns = orb.TabledColumns(nodes=np.array([3]), tables=("a",), reference=np.array([0.3]))
    with pytest.raises(ValueError, match="belong to a node"):
        orb.NodeLoads(
            time=np.array([0.0, 1.0]),
            nodes=np.array([1]),
            values=np.ones((2, 1)),
            tabled=orb.TabledShares(columns=columns, values=np.ones((2, 1))),
        )


def test_maps_keep_the_tabled_part_and_their_nodes_unchanged() -> None:
    plain, tabled = maps_of(plates(tables=False)), maps_of(plates(tables=True))
    for band in ("infrared", "solar"):
        differ = plain.band(band) != tabled.band(band)
        assert isinstance(differ, csr_matrix)
        assert differ.nnz == 0
        part = tabled.tabled(band)
        assert part is not None
        assert part.columns.nodes.tolist() == [1, 2]
        # the painted plate of node 2 is all of node 2
        np.testing.assert_array_equal(part.matrix.toarray()[1], tabled.band(band).toarray()[1])
    assert plain.tabled("solar") is None


def test_planet_loads_follow_the_absorptance_exactly_without_reflections() -> None:
    """Unshaded plates reflect nothing onto each other: the rescaled loads are exact.

    The bound is positive (it does not know the geometry), the error zero.
    """
    tl = timeline()
    traced = orb.planet_loads(tl, maps_of(plates(tables=True)))
    hot = 380.0
    exact = orb.planet_loads(
        tl,
        maps_of(
            plates(
                tables=False,
                a_solar=float(alpha(np.array(hot))),
                a_ir=float(eps(np.array(hot))),
            )
        ),
    )
    funcs = {"alpha_paint": alpha, "eps_paint": eps}
    for name in ("albedo", "infrared"):
        given = getattr(traced, name)
        rescaled = given.rescaled(np.full(given.nodes.size, hot), funcs)
        np.testing.assert_allclose(rescaled.values, getattr(exact, name).values, rtol=1e-12)
        assert np.max(rescaled.bound) > 0.0
        # the plain trace misses by much more: the rescaling acts
        assert np.max(np.abs(given.values - getattr(exact, name).values)) > 0.05 * np.max(
            given.values
        )


def test_a_constant_absorptance_leaves_the_loads_bit_for_bit() -> None:
    tl = timeline()
    traced = orb.planet_loads(tl, maps_of(plates(tables=True)))
    plain = orb.planet_loads(tl, maps_of(plates(tables=False)))
    funcs = {
        "alpha_paint": lambda t: np.full_like(t, 0.3),
        "eps_paint": lambda t: np.full_like(t, 0.6),
    }
    for name in ("albedo", "infrared"):
        given = getattr(traced, name)
        np.testing.assert_array_equal(given.values, getattr(plain, name).values)
        rescaled = given.rescaled(np.full((tl.time.size, 2), 350.0), funcs)
        np.testing.assert_array_equal(rescaled.values, given.values)
        assert np.all(rescaled.bound == 0.0)


def test_sunlight_carries_the_tabled_columns() -> None:
    tl = timeline()
    sunlight = orb.Sunlight(Tracer(), reuse_angle=0.0)
    loads = sunlight.loads(tl)
    assert loads.tabled is not None
    assert sunlight.tabled is Tracer.tabled
    shares = loads.tabled.values
    np.testing.assert_array_equal(shares[:, 1], loads.node(2))
    assert np.all(shares[:, 0] <= loads.node(1))
    rescaled = loads.rescaled(np.array([200.0, 400.0]), {"alpha_paint": alpha})
    np.testing.assert_allclose(rescaled.values[:, 1], loads.node(2) * 3.0, rtol=1e-12)
    np.testing.assert_allclose(
        rescaled.bound, np.abs(0.2 / 0.3 - 1.0) * shares[:, 0] + 2.0 * shares[:, 1], rtol=1e-12
    )
    with pytest.raises(KeyError, match="alpha_paint"):
        loads.rescaled(np.array([200.0, 400.0]), {})


# ---------------------------------------------------------------------- written into a model


def model_with_tables(alpha_y: NDArray[np.float64] = ALPHA_TABLE) -> pc.ThermalModel:
    tm = pc.ThermalModel("loads")
    for number in (1, 2):
        tm.tmm.add_node(number)
    tm.tmm.parameters.add_table("alpha_paint", pcc.tmm.LookupTable1D(T_TABLE, alpha_y))
    tm.tmm.parameters.add_table("eps_paint", pcc.tmm.LookupTable1D(T_TABLE, EPS_TABLE))
    return tm


def entries(
    tm: pc.ThermalModel, kind: str, times: NDArray[np.float64], temperature: float
) -> NDArray[np.float64]:
    attribute = {"solar": "QS", "albedo": "QA", "infrared": "QE"}[kind]
    tmm = tm.tmm
    for node in (1, 2):
        tmm.nodes.set_T(node, temperature)
    tmm.formulas.validate_for_execution()
    tmm.formulas.compile_formulas()
    tmm.formulas.lock_parameters_for_execution()
    rows = []
    try:
        for t in times:
            tmm.time = float(t)
            tmm.callback_solver_loop()
            rows.append(
                tmm.nodes.get_values(
                    getattr(pcc.tmm.NodeAttribute, attribute), np.array([1, 2], dtype=np.int64)
                )
            )
    finally:
        tmm.formulas.unlock_parameters()
    return np.array(rows)


def all_loads(tl: orb.Timeline) -> orb.OrbitalLoads:
    return orb.orbital_loads(
        tl, maps_of(plates(tables=True)), sunlight=orb.Sunlight(Tracer(), reuse_angle=0.0)
    )


@needs_tables
def test_the_formulas_follow_the_node_temperature() -> None:
    tl = timeline()
    loads = all_loads(tl)
    tm = model_with_tables()
    report = loads.write(tm)
    assert report.failed == ()
    assert report.tables == 3 * 4  # per kind: two nodes, two tabled columns
    formula = tm.tmm.formulas.find(pcc.parameters.Entity.qs(tm.tmm.network, 1))
    assert isinstance(formula, pcc.parameters.ExpressionFormula)
    expression = formula.expression.replace(" ", "")
    assert "orbit_qs_1_1(time)*(alpha_paint(T1)-0.3)" in expression
    funcs = {"alpha_paint": alpha, "eps_paint": eps}
    for kind, given in loads.kinds().items():
        got = entries(tm, kind, tl.time, 330.0)
        want = given.rescaled(np.full(2, 330.0), funcs).values
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
        assert np.max(np.abs(got - given.values)) > 1e-3  # the temperature acts


@needs_tables
def test_a_constant_table_writes_the_same_loads_bit_for_bit() -> None:
    """Against the same loads written without their tabled shares (the path before tables)."""
    tl = timeline()
    loads = all_loads(tl)
    tm = model_with_tables(alpha_y=np.array([0.3, 0.3]))
    tm.tmm.parameters.remove_table("eps_paint")
    tm.tmm.parameters.add_table("eps_paint", pcc.tmm.LookupTable1D(T_TABLE, np.array([0.6, 0.6])))
    loads.write(tm)
    plain = model_with_tables()
    orb.OrbitalLoads(
        **{
            kind: orb.NodeLoads(time=given.time, nodes=given.nodes, values=given.values)
            for kind, given in loads.kinds().items()
        }
    ).write(plain)
    probe = np.concatenate([tl.time, 0.5 * (tl.time[1:] + tl.time[:-1])])
    for kind in loads.kinds():
        np.testing.assert_array_equal(
            entries(tm, kind, probe, 380.0), entries(plain, kind, probe, 380.0)
        )


@needs_tables
def test_a_constant_table_is_bit_for_bit_for_every_absorptance() -> None:
    """Every 3-digit absorptance in (0, 1), each on its own node and constant table.

    Written as a ratio, a / r - 1, about 15 % of these values give a last-bit
    difference (the compiled division multiplies by 1 / r); the difference
    a - r is exactly zero for all of them.
    """
    reference = np.round(np.arange(1, 1000) / 1000.0, 3)
    nodes = np.arange(1, reference.size + 1)
    x = np.linspace(0.0, 600.0, 7)
    rng = np.random.default_rng(3)
    values = rng.uniform(1.0, 400.0, (x.size, nodes.size))
    values[-1] = values[0]
    shares = values * rng.uniform(0.2, 1.0, nodes.size)
    columns = orb.TabledColumns(
        nodes=nodes, tables=tuple(f"a_{k}" for k in nodes), reference=reference
    )
    tabled = orb.NodeLoads(
        time=x, nodes=nodes, values=values, tabled=orb.TabledShares(columns=columns, values=shares)
    )
    plain = orb.NodeLoads(time=x, nodes=nodes, values=values)

    def model() -> pc.ThermalModel:
        tm = pc.ThermalModel("sweep")
        for number, r in zip(nodes.tolist(), reference.tolist(), strict=True):
            tm.tmm.add_node(number)
            tm.tmm.nodes.set_T(number, 333.0)
            tm.tmm.parameters.add_table(
                f"a_{number}", pcc.tmm.LookupTable1D(T_TABLE, np.array([r, r]))
            )
        return tm

    with_tables, without = model(), model()
    orb.OrbitalLoads(solar=tabled).write(with_tables)
    orb.OrbitalLoads(solar=plain).write(without)
    probe = np.concatenate([x, x[:-1] + 37.0])

    def read(tm: pc.ThermalModel) -> NDArray[np.float64]:
        tmm = tm.tmm
        tmm.formulas.validate_for_execution()
        tmm.formulas.compile_formulas()
        tmm.formulas.lock_parameters_for_execution()
        rows = []
        try:
            for t in probe:
                tmm.time = float(t)
                tmm.callback_solver_loop()
                rows.append(tmm.nodes.get_values(pcc.tmm.NodeAttribute.QS, nodes))
        finally:
            tmm.formulas.unlock_parameters()
        return np.array(rows)

    np.testing.assert_array_equal(read(with_tables), read(without))


class _MaterialsScene:
    """A scene stand-in: two faces of node 1 painted with a tabled absorptivity."""

    def __init__(self, alpha: float) -> None:
        self.table = SimpleNamespace(
            properties=np.array([[0.8, 0.0, 0.0, alpha, 0.0, 0.0]], dtype=np.float32),
            face_material=np.array([0, 0], dtype=np.int32),
            face_active=np.array([True, True]),
            absorptivity_solar_tables=["alpha_paint"],
        )

    def num_faces(self) -> int:
        return 2

    def materials(self) -> SimpleNamespace:
        return self.table


def test_a_tracer_refuses_a_scene_whose_absorptivities_changed() -> None:
    scene = _MaterialsScene(0.3)
    tracer = orb.SceneTracer(scene=scene, settings=None, face_nodes=np.array([1, 1]))  # type: ignore[arg-type]
    assert tracer.tabled is not None
    assert tracer.tabled.reference.tolist() == [0.3]
    scene.table.properties[0, 3] = 0.45  # what update_materials does for a re-reference
    with pytest.raises(ValueError, match="new SceneTracer"):
        tracer(np.array([0.0, 0.0, 1.0]))
    fresh = orb.SceneTracer(scene=scene, settings=None, face_nodes=np.array([1, 1]))  # type: ignore[arg-type]
    assert fresh.tabled is not None
    assert fresh.tabled.reference.tolist() == [0.45]


def test_the_state_of_a_tracer_is_its_scene_s_solar_properties() -> None:
    scene = _MaterialsScene(0.3)
    tracer = orb.SceneTracer(scene=scene, settings=None, face_nodes=np.array([1, 1]))  # type: ignore[arg-type]
    first = tracer.state()
    scene.table.properties[0, 0] = 0.5  # the infrared does not count for sunlight
    assert tracer.state() == first
    for column in (3, 4, 5):
        before = tracer.state()
        scene.table.properties[0, column] += 0.1
        assert tracer.state() != before


@needs_tables
def test_rescaled_reads_the_tables_of_a_model() -> None:
    tl = timeline()
    loads = orb.planet_loads(tl, maps_of(plates(tables=True)))
    assert loads.albedo is not None
    tm = model_with_tables()
    by_model = loads.albedo.rescaled(np.array([330.0, 250.0]), tm)
    by_function = loads.albedo.rescaled(np.array([330.0, 250.0]), {"alpha_paint": alpha})
    np.testing.assert_allclose(by_model.values, by_function.values, rtol=1e-12)
    np.testing.assert_allclose(by_model.bound, by_function.bound, rtol=1e-12)
    with pytest.raises(KeyError, match="alpha_paint"):
        loads.albedo.rescaled(np.array([330.0, 250.0]), pc.ThermalModel("bare"))


@needs_tables
def test_missing_absorptance_tables_are_refused_before_any_change() -> None:
    tl = timeline()
    tm = pc.ThermalModel("bare")
    for number in (1, 2):
        tm.tmm.add_node(number)
    with pytest.raises(ValueError, match="alpha_paint"):
        all_loads(tl).write(tm)
    assert tm.tmm.parameters.table_names() == []


@needs_tables
def test_a_rewrite_without_tables_removes_the_shares() -> None:
    tl = timeline()
    tm = model_with_tables()
    all_loads(tl).write(tm)
    plain = orb.orbital_loads(tl, maps_of(plates(tables=False)))
    report = plain.write(tm)
    assert "orbit_qa_1_1" in [name.lower() for name in report.removed]
    params = tm.tmm.parameters
    origin = pcc.parameters.Origin.ORBITAL_LOADS
    left = {n.lower() for n in params.table_names() if params.table(n).origin == origin}
    assert left == {"orbit_qa_1", "orbit_qa_2", "orbit_qe_1", "orbit_qe_2"}


@needs_tables
def test_a_transient_with_a_temperature_dependent_absorptivity() -> None:
    """C dT/dt = a(T) I(t) - G (T - Tb) on one unshaded plate, against an ODE solve.

    The absorptance rises with temperature, so the plate runs hotter than at
    the traced 0.3. With one plate there is no reflection: the rescaled load
    is exact and the transient follows the ODE to its time step. The same
    loads written without the table miss by kelvins.
    """
    period, c, g, tb, t0 = 6000.0, 2000.0, 1.5, 250.0, 300.0
    x = np.linspace(0.0, period, 201)
    incident = 200.0 * np.clip(np.sin(2.0 * math.pi * x / period), 0.0, None) + 50.0
    q = 0.3 * incident
    columns = orb.TabledColumns(
        nodes=np.array([1]), tables=("alpha_paint",), reference=np.array([0.3])
    )
    solar = orb.NodeLoads(
        time=x,
        nodes=np.array([1]),
        values=q[:, None],
        tabled=orb.TabledShares(columns=columns, values=q[:, None]),
    )

    tm = pc.ThermalModel("plate")
    node = pc.tmm.Node(1)
    node.T = t0
    node.capacity = c
    sink = pc.tmm.Node(2)
    sink.T = tb
    sink.type = pc.tmm.NodeType.BOUNDARY
    tm.tmm.add_node(node)
    tm.tmm.add_node(sink)
    tm.tmm.add_conductive_coupling(1, 2, g)
    tm.tmm.parameters.add_table("alpha_paint", pcc.tmm.LookupTable1D(T_TABLE, ALPHA_TABLE))

    def solve() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        tm.tmm.nodes.set_T(1, t0)
        solver = tm.solvers.transient.crank_nicolson
        solver.max_iterations = 50
        solver.tolerance = 1e-9
        solver.set_simulation_time(0.0, 2.0 * period, period / 800.0, 60.0)
        solver.initialize()
        solver.solve()
        assert solver.converged
        column = list(tm.tmm.nodes.node_numbers()).index(1)
        return (
            np.asarray(solver.output_model.T.times),
            np.asarray(solver.output_model.T.values)[:, column],
        )

    def rhs(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        i = np.interp(t % period, x, incident)
        return np.array([(float(alpha(y[0])) * i - g * (y[0] - tb)) / c])

    orb.OrbitalLoads(solar=solar).write(tm)
    times, temperature = solve()
    ode = solve_ivp(
        rhs, (0.0, 2.0 * period), [t0], t_eval=times, rtol=1e-10, atol=1e-10, max_step=10.0
    )
    assert np.max(np.abs(temperature - ode.y[0])) < 0.05
    assert np.ptp(temperature) > 20.0

    orb.OrbitalLoads(solar=orb.NodeLoads(time=x, nodes=np.array([1]), values=q[:, None])).write(tm)
    times, temperature = solve()
    assert np.max(np.abs(temperature - ode.y[0])) > 1.0
