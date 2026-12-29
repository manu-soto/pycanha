"""Sunlight traced on a radiative scene (needs a ray-tracing GPU)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pycanha as pc
from pycanha import gmm
from pycanha import orbit as orb
from pycanha import radiative as rad

pytestmark = pytest.mark.skipif(
    not rad.is_available(), reason="no Vulkan ray-tracing device available"
)

ABSORPTANCE = 0.4


def _plate_model(absorptance: float) -> pc.ThermalModel:
    """A 1 m x 1 m plate in the XY plane, only its +Z side active, node 100."""
    mesh = gmm.ThermalMesh()
    mesh.radiative_active_side = gmm.ActiveSide.SIDE1
    mesh.side1_optical = gmm.OpticalMaterial("grey", 0.8, absorptance)
    mesh.side2_optical = gmm.OpticalMaterial("grey", 0.8, absorptance)
    mesh.node1_start = 100
    mesh.node2_start = 200
    rectangle = gmm.Rectangle((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    tm = pc.ThermalModel("plate")
    tm.gmm.add(gmm.GeometryItem("plate", rectangle, mesh))
    tm.gmm.create_mesh()
    return tm


def _plate_tracer(seed: int) -> orb.SceneTracer:
    model = _plate_model(ABSORPTANCE).gmm
    scene = rad.RadiativeScene(rad.Device.create(), model.mesh_parts(), model.material_table())
    return orb.SceneTracer(
        scene=scene,
        settings=rad.TraceSettings(rays_per_face=20_000, seed=seed),
        face_nodes=np.asarray(model.mesh.node_numbers),
    )


def test_plate_absorbs_alpha_a_cos() -> None:
    tracer = _plate_tracer(seed=3)
    assert 100 in tracer.nodes
    k = int(np.flatnonzero(tracer.nodes == 100)[0])
    for angle in (0.0, 60.0):
        a = math.radians(angle)
        q = tracer(np.array([math.sin(a), 0.0, math.cos(a)]))
        assert q[k] == pytest.approx(ABSORPTANCE * math.cos(a), rel=0.02)
    assert tracer(np.array([0.0, 0.0, -1.0]))[k] == pytest.approx(0.0, abs=1e-9)


def test_sunlight_follows_the_scene_s_new_materials() -> None:
    tracer = _plate_tracer(seed=7)
    tl = orb.Mission(
        planet=orb.Planet(radius=6.4e6, mu=4.0e14),
        sun=orb.Sun(declination=10.0),
        orbit=orb.Keplerian(perigee_altitude=7.0e5),
        attitude=orb.Pointing(primary=("+Z", "sun"), secondary=("+X", "orbit_normal")),
    ).timeline(anomalies=[0.0, 90.0, 180.0])
    sunlight = orb.Sunlight(tracer)
    before = sunlight.loads(tl).node(100)
    tracer.scene.update_materials(_plate_model(2.0 * ABSORPTANCE).gmm.material_table())
    after = sunlight.loads(tl).node(100)
    assert before.max() > 0.0
    np.testing.assert_allclose(after, 2.0 * before, rtol=0.02)


def test_scene_tracer_over_an_orbit() -> None:
    tracer = _plate_tracer(seed=5)
    mission = orb.Mission(
        planet=orb.Planet(radius=6.4e6, mu=4.0e14),
        sun=orb.Sun(declination=10.0),
        orbit=orb.Keplerian(perigee_altitude=7.0e5),
        attitude=orb.Pointing(primary=("+Z", "sun"), secondary=("+X", "orbit_normal")),
    )
    tl = mission.timeline(anomalies=orb.grid(0.0, 360.0, step=10.0))
    sunlight = orb.Sunlight(tracer)
    loads = sunlight.loads(tl)
    assert sunlight.traces == 1
    expected = ABSORPTANCE * tl.solar_constant * tl.sunlit_fraction
    np.testing.assert_allclose(loads.node(100), expected, rtol=0.02)
