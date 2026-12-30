"""Sunlight scheduling: one trace per distinct body direction, scaled by shadow and irradiance."""

from __future__ import annotations

import math

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha import orbit as orb

PLANET = orb.Planet(radius=6.4e6, mu=4.0e14)
ORBIT = orb.Keplerian(perigee_altitude=7.0e5, inclination=30.0)
ANOMALIES = orb.grid(0.0, 360.0, step=5.0)
#: node -> (normal, area, solar absorptance)
PLATES = {
    10: (np.array([0.0, 0.0, 1.0]), 2.0, 0.3),
    20: (np.array([1.0, 0.0, 0.0]), 1.0, 0.9),
    30: (np.array([0.0, -0.6, 0.8]), 0.5, 0.5),
}
SUN_POINTED = orb.Pointing(primary=("+Z", "sun"), secondary=("+X", "orbit_normal"))
INERTIAL = orb.Pointing(primary=("+Z", (0.0, 0.0, 1.0)), secondary=("+X", (1.0, 0.0, 0.0)))
NADIR = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity"))


class PlateTracer:
    """Unshaded plates: alpha A max(0, n . d) at unit irradiance. Counts its calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.nodes = np.array(list(PLATES))

    def __call__(self, direction: np.ndarray, /) -> np.ndarray:
        self.calls += 1
        return np.array(
            [a * area * max(0.0, float(n @ direction)) for n, area, a in PLATES.values()]
        )


def exact(tl: orb.Timeline) -> np.ndarray:
    s = tl.sun_direction_body
    q = np.column_stack([a * area * np.clip(s @ n, 0.0, None) for n, area, a in PLATES.values()])
    return (tl.sunlit_fraction * tl.solar_constant)[:, None] * q


def bound(tl: orb.Timeline, angle_deg: float) -> np.ndarray:
    """The reuse error bound: angle times the irradiance on each plate."""
    per_plate = np.array([a * area for _, area, a in PLATES.values()])
    return math.radians(angle_deg) * tl.solar_constant.max() * per_plate * (1.0 + 1e-9)


def timeline(attitude: orb.AttitudeLaw, sun: orb.Sun | None = None, **kw: object) -> orb.Timeline:
    mission = orb.Mission(
        planet=PLANET,
        sun=sun or orb.Sun(declination=15.0),
        orbit=ORBIT,
        attitude=attitude,
        **kw,  # type: ignore[arg-type]
    )
    return mission.timeline(anomalies=ANOMALIES)


def test_sun_pointed_needs_one_trace_per_orbit() -> None:
    tl = timeline(SUN_POINTED)
    tracer = PlateTracer()
    sun = orb.Sunlight(tracer)
    loads = sun.loads(tl)
    assert tracer.calls == 1
    np.testing.assert_allclose(sun.directions[0], tl.sun_direction_body[0])
    # the planet-to-Sun pointing leaves the orbit's parallax in the body: within the reuse bound
    assert np.all(np.abs(loads.values - exact(tl)) <= bound(tl, sun.reuse_angle))
    assert np.any(tl.sunlit_fraction == 0.0)
    np.testing.assert_array_equal(loads.values[tl.sunlit_fraction == 0.0], 0.0)
    # without reuse every lit position is traced (the last closes the turn on the first)
    tracer = PlateTracer()
    exact_loads = orb.Sunlight(tracer, reuse_angle=0.0).loads(tl)
    lit = tl.sunlit_fraction > 0.0
    assert tracer.calls == int(np.count_nonzero(lit)) - int(lit[0] and lit[-1])
    np.testing.assert_allclose(exact_loads.values, exact(tl), rtol=1e-12, atol=1e-12)


def test_directions_equal_to_round_off_share_a_trace() -> None:
    craft_line = orb.Sun(declination=15.0, pointing_line="craft")
    tracer = PlateTracer()
    loads = orb.Sunlight(tracer, reuse_angle=0.0).loads(timeline(SUN_POINTED, craft_line))
    assert tracer.calls == 1
    lit = loads.values[:, 0] > 0.0
    tl = timeline(SUN_POINTED, craft_line)
    np.testing.assert_allclose(loads.values[lit, 0], 0.3 * 2.0 * tl.solar_constant[lit], rtol=1e-12)


def test_a_second_orbit_reuses_every_trace() -> None:
    tracer = PlateTracer()
    sun = orb.Sunlight(tracer, reuse_angle=0.0)
    first = sun.loads(timeline(NADIR))
    calls = tracer.calls
    mission = orb.Mission(planet=PLANET, sun=orb.Sun(declination=15.0), orbit=ORBIT, attitude=NADIR)
    tl2 = mission.timeline(anomalies=ANOMALIES + 360.0)
    plan = sun.schedule(tl2)
    assert plan.new_traces == 0
    assert tracer.calls == calls
    np.testing.assert_allclose(sun.loads(tl2).values, first.values, rtol=1e-12)


def test_inertial_attitude_and_the_parallax() -> None:
    tl = timeline(INERTIAL)
    tracer = PlateTracer()
    orb.Sunlight(tracer, reuse_angle=0.0).loads(tl)
    lit = tl.sunlit_fraction > 0.0
    assert tracer.calls == int(np.count_nonzero(lit)) - int(lit[0] and lit[-1])
    tracer = PlateTracer()
    approx = orb.Sunlight(tracer).loads(tl)
    assert tracer.calls == 1
    assert np.all(np.abs(approx.values - exact(tl)) <= bound(tl, 0.01))
    far = timeline(INERTIAL, orb.Sun(declination=15.0, infinitely_far=True))
    tracer = PlateTracer()
    orb.Sunlight(tracer, reuse_angle=0.0).loads(far)
    assert tracer.calls == 1


def test_a_rotating_body_and_the_reuse_bound() -> None:
    tl = timeline(NADIR)
    tracer = PlateTracer()
    sun = orb.Sunlight(tracer, reuse_angle=0.0)
    loads = sun.loads(tl)
    np.testing.assert_allclose(loads.values, exact(tl), rtol=1e-12, atol=1e-12)
    plan = sun.schedule(tl)
    assert plan.new_traces == 0
    np.testing.assert_array_equal(plan.index < 0, tl.sunlit_fraction == 0.0)
    np.testing.assert_allclose(plan.irradiance, tl.sunlit_fraction * tl.solar_constant)
    coarse = orb.Sunlight(PlateTracer(), reuse_angle=6.0)
    approx = coarse.loads(tl)
    assert coarse.traces < sun.traces
    assert np.all(np.abs(approx.values - exact(tl)) <= bound(tl, 6.0))


def test_many_positions_stay_linear() -> None:
    """A spinning body over many positions, directions reused within 1 degree."""
    spin = orb.Pointing(
        primary=("+Z", "nadir"),
        secondary=("+X", "velocity"),
        euler=orb.Euler(omega_rate=0.5, phi_rate=0.13),
    )
    mission = orb.Mission(planet=PLANET, sun=orb.Sun(declination=15.0), orbit=ORBIT, attitude=spin)
    tl = mission.timeline(times=np.linspace(0.0, 2.0e4, 5000))
    sun = orb.Sunlight(PlateTracer(), reuse_angle=1.0)
    loads = sun.loads(tl, chunk=512)
    assert sun.traces < np.count_nonzero(tl.sunlit_fraction > 0.0)
    assert np.all(np.abs(loads.values - exact(tl)) <= bound(tl, 1.0))
    # a trace is made only where none lies within the angle, so the traces are that far apart
    d = sun.directions
    cos = np.clip(d @ d.T, -1.0, 1.0)
    np.fill_diagonal(cos, -1.0)
    assert np.degrees(np.arccos(cos.max())) > 1.0


def test_penumbra_scales_the_load() -> None:
    mission = orb.Mission(
        planet=PLANET,
        sun=orb.Sun(declination=15.0),
        orbit=ORBIT,
        attitude=SUN_POINTED,
        eclipse=orb.EclipseModel.PENUMBRA,
    )
    entry = mission.timeline(anomalies=ANOMALIES).events[0].anomaly
    fine = mission.timeline(anomalies=np.linspace(entry - 0.05, entry + 0.5, 40))
    loads = orb.Sunlight(PlateTracer()).loads(fine)
    partial = (fine.sunlit_fraction > 0.0) & (fine.sunlit_fraction < 1.0)
    assert np.count_nonzero(partial) > 3
    expected = fine.sunlit_fraction * fine.solar_constant * 0.3 * 2.0
    np.testing.assert_allclose(loads.node(10), expected, rtol=2e-4)


def test_tracer_and_argument_checks() -> None:
    for angle in (-1.0, math.nan, math.inf, 90.0):
        with pytest.raises(ValueError, match="reuse_angle"):
            orb.Sunlight(PlateTracer(), reuse_angle=angle)
    with pytest.raises(ValueError, match="chunk"):
        orb.Sunlight(PlateTracer()).loads(timeline(SUN_POINTED), chunk=0)
    with pytest.raises(ValueError, match="nodes"):
        orb.Sunlight(lambda d: np.zeros(3))
    bad = orb.Sunlight(lambda d: np.zeros(2), nodes=[10, 20, 30])
    with pytest.raises(ValueError, match="2 values for 3 nodes"):
        bad.loads(timeline(SUN_POINTED))
    sun = orb.Sunlight(PlateTracer())
    assert sun.directions.shape == (0, 3)
    with pytest.raises(AttributeError):
        sun.reuse_angle = 1.0  # type: ignore[misc]
    assert not sun.nodes.flags.writeable


class CoatedPlate(PlateTracer):
    """The plate with a coating that may change between two traces."""

    absorptivity = 0.2

    def state(self) -> bytes:
        return np.float64(self.absorptivity).tobytes()

    def __call__(self, direction: np.ndarray, /) -> np.ndarray:
        return self.absorptivity * super().__call__(direction)


def test_other_coatings_are_traced_again() -> None:
    tracer = CoatedPlate()
    sunlight = orb.Sunlight(tracer)
    tl = timeline(orb.Pointing(primary=("+Z", "sun"), secondary=("+X", "orbit_normal")))
    old_plan = sunlight.schedule(tl)
    old = sunlight.loads(tl).values
    assert sunlight.traces == 1
    tracer.absorptivity = 0.4
    new = sunlight.loads(tl).values
    assert old.max() > 0.0
    np.testing.assert_allclose(new, 2.0 * old, rtol=1e-12)
    assert sunlight.traces == 2
    # The same coating again: nothing to trace.
    np.testing.assert_array_equal(sunlight.loads(tl).values, new)
    assert sunlight.traces == 2
    # A schedule given before still points to its own direction.
    assert set(old_plan.index.tolist()) <= {-1, 0}
    np.testing.assert_allclose(sunlight.directions[0], sunlight.directions[1], atol=1e-9)


class _StubScene:
    """Only what SceneTracer reads when it is built: the number of faces."""

    def __init__(self, faces: int) -> None:
        self.faces = faces

    def num_faces(self) -> int:
        return self.faces


def test_scene_tracer_maps_faces_to_nodes() -> None:
    """The faces-to-nodes part runs without a GPU; the trace itself is covered on one."""
    faces = np.array([200, 100, -1, 100, 300, 200])
    tracer = orb.SceneTracer(scene=_StubScene(6), settings=None, face_nodes=faces)  # type: ignore[arg-type]
    np.testing.assert_array_equal(tracer.nodes, [100, 200, 300])
    total = np.array([1.0, 2.0, 40.0, 4.0, 8.0, 16.0])
    per_node = np.bincount(tracer._column, total[tracer._keep], minlength=tracer.nodes.size)
    np.testing.assert_allclose(per_node, [6.0, 17.0, 8.0])
    with pytest.raises(ValueError, match="6 entries for a scene of 5 faces"):
        orb.SceneTracer(scene=_StubScene(5), settings=None, face_nodes=faces)  # type: ignore[arg-type]


def test_scene_tracer_refuses_to_leave_the_reflected_light_out() -> None:
    settings = pcc.radiative.TraceSettings(solar_diffuse=pcc.radiative.SolarDiffuse.TALLY)
    tracer = orb.SceneTracer(scene=_StubScene(1), settings=settings, face_nodes=np.array([1]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="TALLY"):
        tracer(np.array([0.0, 0.0, 1.0]))
