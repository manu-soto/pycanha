"""Planet maps traced with the engine's escape tally (needs a ray-tracing GPU and the tally).

The traced maps are checked two ways: against the analytic maps of the same
unshaded plates, and against a planet placed in the scene and traced at each
position (an independent path through the engine: the planet absorbs what
reaches it). Tolerances are five standard deviations of the Monte Carlo noise
plus a small allowance for the binning.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import pycanha as pc
from pycanha import gmm
from pycanha import orbit as orb
from pycanha import radiative as rad

pytestmark = pytest.mark.skipif(
    not rad.is_available() or not hasattr(rad, "EscapeTallyConfig"),
    reason="needs a Vulkan ray-tracing device and an engine with the escape tally",
)

R = 6.4e6
ALT = 7.0e5
EPS = 0.8
ALPHA = 0.6
RAYS = 100_000
RESOLUTION = 64
PLANET_NODE = 9000
#: Sun along +X, an inclined orbit and a body fixed among the stars: the planet
#: crosses many cells of the body frame, lit and unlit
MISSION = orb.Mission(
    planet=orb.Planet(radius=R, mu=4.0e14, ir_temperature=255.0, albedo=0.3),
    sun=orb.Sun(constant=1360.0, infinitely_far=True),
    orbit=orb.Keplerian(perigee_altitude=ALT, inclination=60.0),
    attitude=orb.Pointing(primary=("+Z", (0.2, 0.3, 0.9)), secondary=("+X", (1.0, 0.0, 0.0))),
)


def _face(
    node: int, normal: tuple[float, float, float], along: tuple[float, float, float]
) -> gmm.GeometryItem:
    """A unit square centred at half a unit along ``normal``, only its outer side active."""
    n, a = np.asarray(normal, dtype=float), np.asarray(along, dtype=float)
    b = np.cross(n, a)
    p1 = 0.5 * (n - a - b)
    mesh = gmm.ThermalMesh()
    mesh.radiative_active_side = gmm.ActiveSide.SIDE1
    mesh.side1_optical = gmm.OpticalMaterial("grey", EPS, ALPHA)
    mesh.side2_optical = gmm.OpticalMaterial("grey", EPS, ALPHA)
    mesh.node1_start = node
    mesh.node2_start = node + 1000
    return gmm.GeometryItem(f"face{node}", gmm.Rectangle(p1, p1 + a, p1 + b), mesh)


type Vector = tuple[float, float, float]
#: (node, outward normal, an edge direction) of each face; items are made afresh for each model
PLATE: list[tuple[int, Vector, Vector]] = [(100, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))]
CUBE: list[tuple[int, Vector, Vector]] = [
    (101, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    (102, (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    (103, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    (104, (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
    (105, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    (106, (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
]
NORMALS = {
    100: (0.0, 0.0, 1.0),
    101: (1.0, 0.0, 0.0),
    102: (-1.0, 0.0, 0.0),
    103: (0.0, 1.0, 0.0),
    104: (0.0, -1.0, 0.0),
    105: (0.0, 0.0, 1.0),
    106: (0.0, 0.0, -1.0),
}


def _planet_item() -> gmm.GeometryItem:
    """The planet as a sphere of 2 x 2 degree cells, all in one node."""
    sphere = gmm.Sphere(
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
        R,
        -R,
        R,
        0.0,
        2.0 * math.pi,
    )
    mesh = gmm.ThermalMesh(list(np.linspace(0.0, 1.0, 181)), list(np.linspace(0.0, 1.0, 91)))
    mesh.radiative_active_side = gmm.ActiveSide.BOTH
    mesh.side1_optical = gmm.OpticalMaterial("black", 1.0, 1.0)
    mesh.side2_optical = gmm.OpticalMaterial("black", 1.0, 1.0)
    for start in ("node1_start", "node2_start"):
        setattr(mesh, start, PLANET_NODE)
    for step in ("node1_step", "node2_step"):
        setattr(mesh, step, 0)
    item = gmm.GeometryItem("planet", sphere, mesh)
    # one flat cell per mesh cell: a chord tolerance would cut a planet-sized sphere very finely
    item.mesh_options_override = gmm.MeshOptions(deviation_tolerance=1.0e12)
    return item


def _model(faces: list[tuple[int, Vector, Vector]], *, planet: bool = False) -> pc.ThermalModel:
    tm = pc.ThermalModel("craft")
    for spec in faces:
        tm.gmm.add(_face(*spec))
    if planet:
        tm.gmm.add(_planet_item())
    tm.gmm.create_mesh()
    return tm


def _traced_maps(faces: list[tuple[int, Vector, Vector]], seed: int) -> orb.DirectionMaps:
    model = _model(faces).gmm
    scene = rad.RadiativeScene(rad.Device.create(), model.mesh_parts(), model.material_table())
    provider = orb.SceneMapProvider(
        scene=scene,
        settings=rad.TraceSettings(rays_per_face=RAYS, seed=seed),
        face_nodes=np.asarray(model.mesh.node_numbers),
        resolution=RESOLUTION,
    )
    return provider.direction_maps()


def _analytic_maps(nodes: list[int], grid: orb.DirectionGrid) -> orb.DirectionMaps:
    plates = [
        orb.Plate(
            node=k, normal=NORMALS[k], area=1.0, absorptance_infrared=EPS, absorptance_solar=ALPHA
        )
        for k in nodes
    ]
    return orb.AnalyticMapProvider(grid=grid, elements=plates).direction_maps()


def _noise_bound(q: np.ndarray, absorbing_area: float, peak: float) -> np.ndarray:
    """One standard deviation of a load traced with RAYS rays, at most.

    Each ray escapes into one cell; a load is the absorbing area times the
    mean radiosity met, which lies in [0, peak]: its variance is at most
    peak^2 f (1 - f) / RAYS with f the load over (area x peak).
    """
    f = np.clip(q / (absorbing_area * peak), 0.0, 1.0)
    return absorbing_area * peak * np.sqrt(f * (1.0 - f) / RAYS)


@pytest.mark.parametrize("craft", ["plate", "cube"])
def test_traced_maps_match_the_analytic_maps(craft: str) -> None:
    faces = PLATE if craft == "plate" else CUBE
    nodes = [100] if craft == "plate" else [101, 102, 103, 104, 105, 106]
    traced = _traced_maps(faces, seed=3)
    analytic = _analytic_maps(nodes, traced.grid)
    rows = np.searchsorted(traced.nodes, nodes)
    np.testing.assert_array_equal(traced.nodes[rows], nodes)
    # the whole tally of an unshaded outer face is its absorbing area (the engine's material
    # table holds absorptances in single precision)
    for band, absorptance in (("infrared", EPS), ("solar", ALPHA)):
        whole = np.asarray(traced.band(band)[rows].sum(axis=1)).reshape(-1)
        np.testing.assert_allclose(whole, absorptance, rtol=1e-6)

    tl = MISSION.timeline(anomalies=orb.grid(0.0, 360.0, step=20.0))
    got, want = orb.planet_loads(tl, traced), orb.planet_loads(tl, analytic)
    peak = {"infrared": orb.STEFAN_BOLTZMANN * 255.0**4, "albedo": 0.3 * 1360.0}
    for band, area in (("infrared", EPS), ("albedo", ALPHA)):
        g, w = getattr(got, band), getattr(want, band)
        assert g is not None
        assert w is not None
        q_got, q_want = g.values[:, rows], w.values
        assert q_want.max() > 0.0
        bound = 5.0 * _noise_bound(q_want, area, peak[band]) + 2e-3 * q_want + 1e-9
        assert np.all(np.abs(q_got - q_want) <= bound), f"{craft} {band}"


def test_traced_maps_match_a_planet_traced_at_each_position() -> None:
    """Planet view factors of the cube: one tally against a planet in the scene at each position."""
    nodes = [101, 102, 103, 104, 105, 106]
    tl = MISSION.timeline(anomalies=[0.0, 80.0, 160.0, 250.0])
    traced = _traced_maps(CUBE, seed=7)
    loads = orb.planet_loads(tl, traced)
    assert loads.infrared is not None
    rows = np.searchsorted(traced.nodes, nodes)
    emitted = orb.STEFAN_BOLTZMANN * 255.0**4
    from_tally = loads.infrared.values[:, rows] / (EPS * emitted)

    model = _model(CUBE, planet=True).gmm
    parts = model.mesh_parts(["planet"])
    for part in parts:
        planet = part.kind == rad.PartKind.ARTICULATED
        part.kind = rad.PartKind.CELESTIAL_BODY if planet else rad.PartKind.SPACECRAFT
        part.part_id = 1 if planet else 0
    table = model.material_table()
    scene = rad.RadiativeScene(rad.Device.create(), parts, table)
    node_numbers = np.asarray(model.mesh.node_numbers, dtype=np.int64)
    emitters = np.flatnonzero(np.isin(node_numbers, nodes) & np.asarray(table.face_active))
    settings = rad.TraceSettings(rays_per_face=RAYS, seed=11)
    per_position = np.zeros((len(tl), len(nodes)))
    for k, centre in enumerate(tl.planet_centre_body):
        scene.set_part_transform(1, gmm.CoordinateTransformation.from_translation(centre))
        scene.commit()
        acc = rad.NodeExchangeAccumulator(scene, rad.Band.IR, node_numbers)
        scene.accumulate_exchange(acc, settings, emitters.tolist())
        result = acc.result()
        labels = list(result.nodes)
        factors = result.factors.toarray()
        rows_k = [labels.index(n) for n in nodes]
        col = labels.index(PLANET_NODE)
        # one triangle of the symmetric couplings is stored: a pair is at (m, n) or (n, m)
        per_position[k] = (factors[rows_k, col] + factors[col, rows_k]) / EPS

    assert per_position.max() > 0.5
    mean = 0.5 * (per_position + from_tally)
    sigma = np.sqrt(np.clip(mean * (1.0 - mean), 0.0, None) / RAYS)
    # two independent traces, a few rays' worth for a face that sees a sliver of the planet, and a
    # few parts in 10^4 from the planet's flat cells and the bins
    bound = 5.0 * math.sqrt(2.0) * sigma + 3.0 / RAYS + 1e-3 * per_position
    assert np.all(np.abs(from_tally - per_position) <= bound)
