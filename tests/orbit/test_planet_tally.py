"""The octahedral grid of the engine's escape tally, and maps read from tallies (no GPU)."""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pycanha_core as pcc
import pytest
from scipy.sparse import csr_matrix

import pycanha as pc
from pycanha import orbit as orb
from pycanha.tmm import keys

from .test_planet_maps import RADIUS, SIGMA, T_PLANET, R, albedo, quadrature, timeline, uniform_ir

if TYPE_CHECKING:
    from pycanha.radiative import RadiativeScene, TraceSettings

#: One plate per kind of view of the planet: nadir, tilted, edge-on, grazing, off every axis
NORMALS = {
    "nadir": (0.0, 0.0, 1.0),
    "tilt45": (math.sin(math.radians(45.0)), 0.0, math.cos(math.radians(45.0))),
    "side": (0.0, 1.0, 0.0),
    "tilt120": (math.sin(math.radians(120.0)), 0.0, math.cos(math.radians(120.0))),
    "oblique": (0.3 / math.sqrt(0.7), -0.5 / math.sqrt(0.7), 0.6 / math.sqrt(0.7)),
}


def test_octahedral_grid() -> None:
    grid = orb.DirectionGrid.octahedral(16, samples=3)
    assert grid.n_bins == 256
    assert grid.directions.shape == (256 * 9, 3)
    np.testing.assert_allclose(np.linalg.norm(grid.directions, axis=1), 1.0, atol=1e-15)
    # equal solid angles that close the sphere
    np.testing.assert_allclose(grid.solid_angle, 4.0 * math.pi / 256, rtol=1e-13)
    assert grid.solid_angle.sum() == pytest.approx(4.0 * math.pi, rel=1e-13)
    # every sample lies in its own cell, and the samples are grouped in bin order
    assert grid.binning is not None
    np.testing.assert_array_equal(grid.binning(grid.directions), grid.bins)
    np.testing.assert_array_equal(grid.bins, np.repeat(np.arange(256), 9))
    assert not grid.directions.flags.writeable
    for bad in ((0, 2), (4097, 1), (8, 0)):
        with pytest.raises(ValueError, match="octahedral grid"):
            orb.DirectionGrid.octahedral(bad[0], samples=bad[1])


def test_octahedral_cells_are_equal_and_nest() -> None:
    rng = np.random.default_rng(11)
    d = rng.normal(size=(200_000, 3))
    coarse = orb.DirectionGrid.octahedral(4, samples=1)
    fine = orb.DirectionGrid.octahedral(8, samples=1)
    assert coarse.binning is not None
    assert fine.binning is not None
    # directions uniform on the sphere fill every cell alike (equal areas)
    counts = np.bincount(coarse.binning(d), minlength=16)
    mean = d.shape[0] / 16
    assert np.all(np.abs(counts - mean) < 5.0 * math.sqrt(mean))
    # a cell of resolution n is 2 x 2 cells of resolution 2n
    row, column = np.divmod(fine.binning(d), 8)
    np.testing.assert_array_equal(coarse.binning(d), (row // 2) * 4 + column // 2)
    # the upper hemisphere is the diamond |u| + |v| <= 1: z >= 0 never lands in a corner cell
    up = d[d[:, 2] > 0.0]
    assert not np.isin(coarse.binning(up), [0, 3, 12, 15]).any()


def test_octahedral_grid_bins_as_the_engine() -> None:
    engine = pc.radiative
    if not hasattr(engine, "DirectionGrid"):
        pytest.skip("this pycanha-core has no escape-direction tally grid")
    core = engine.DirectionGrid(32)
    grid = orb.DirectionGrid.octahedral(32, samples=1)
    assert grid.binning is not None
    rng = np.random.default_rng(5)
    d = rng.normal(size=(3000, 3))
    np.testing.assert_array_equal(grid.binning(d), [core.bin(v) for v in d])
    # with one sample per cell the samples are the cell centres
    centres = np.array([np.asarray(core.center(b)) for b in range(core.num_bins())])
    np.testing.assert_allclose(grid.directions, centres, atol=1e-14)


#: Over the sub-solar point and near the terminator, nadir-pointed on a circular orbit
POSITIONS = [0.0, 80.0]


@functools.cache
def _reference(band: str, k: int, name: str) -> float:
    tl = timeline(POSITIONS)
    radiosity = uniform_ir if band == "infrared" else albedo(0.3)
    return quadrature(tl, k, NORMALS[name], radiosity)


#: About twice the largest error measured with two samples per cell (at 64: 1.2e-3, and
#: 4.4e-3 on the plate that sees a sliver of the planet over its horizon; at 128: 3.2e-4
#: and 4.8e-4); the error is the variation of the plate's response across the cells the
#: limb and the terminator cross.
TOLERANCE = {64: (2.5e-3, 9e-3), 128: (7e-4, 1e-3)}


@pytest.mark.parametrize("resolution", [64, 128])
def test_planet_loads_on_the_octahedral_grid(resolution: int) -> None:
    """Analytic maps on the engine's grid against the quadrature, infrared and albedo."""
    tl = timeline(POSITIONS)
    grid = orb.DirectionGrid.octahedral(resolution, samples=2)
    elements = [orb.Plate(node=k, normal=n, area=1.0) for k, n in enumerate(NORMALS.values())]
    loads = orb.planet_loads(
        tl, orb.AnalyticMapProvider(grid=grid, elements=elements).direction_maps()
    )
    assert loads.infrared is not None
    assert loads.albedo is not None
    for j, name in enumerate(NORMALS):
        tol = TOLERANCE[resolution][1 if name == "tilt120" else 0]
        # uniform infrared on a circular nadir orbit: the same view at every position
        q_ir = _reference("infrared", 0, name)
        np.testing.assert_allclose(loads.infrared.values[:, j], q_ir, rtol=tol)
        for k in range(len(tl)):
            q_alb = _reference("albedo", k, name)
            if q_alb > 0.05 * 0.3 * 1360.0:
                assert loads.albedo.values[k, j] == pytest.approx(q_alb, rel=tol), (name, k)


def _fake_result(escape: csr_matrix, band: str, nodes: list[int] | None = None) -> SimpleNamespace:
    """An exchange result as the engine returns it, for the fields a map reads."""
    fields = {"escape": escape, "band": SimpleNamespace(name=band)}
    if nodes is not None:
        fields["nodes"] = np.asarray(nodes, dtype=np.int32)
    return SimpleNamespace(**fields)


def test_maps_from_a_face_tally() -> None:
    """A tally is a map: face rows summed by node give the planet's loads.

    The tally is the exact one of an unshaded plate, the analytic map on the
    same grid, split over two faces of node 7 plus a face in no node.
    """
    grid = orb.DirectionGrid.octahedral(64, samples=2)
    plate = orb.Plate(node=7, normal=(0.0, 0.0, 1.0), area=1.0, absorptance_solar=0.4)
    exact = orb.AnalyticMapProvider(grid=grid, elements=[plate]).direction_maps()
    rows_ir = exact.band("infrared").toarray()[0]
    rows_sol = exact.band("solar").toarray()[0]
    stray = np.full(grid.n_bins, 1.0)
    face_nodes = [7, -1, 7]
    infrared = _fake_result(csr_matrix([0.25 * rows_ir, stray, 0.75 * rows_ir]), "IR")
    solar = _fake_result(csr_matrix([0.5 * rows_sol, stray, 0.5 * rows_sol]), "SOLAR")

    maps = orb.DirectionMaps.from_tallies(infrared=infrared, solar=solar, face_nodes=face_nodes)
    assert maps.grid.n_bins == grid.n_bins
    np.testing.assert_array_equal(maps.nodes, [7])
    np.testing.assert_allclose(maps.band("infrared").toarray()[0], rows_ir, rtol=1e-15)
    np.testing.assert_allclose(maps.band("solar").toarray()[0], rows_sol, rtol=1e-15)
    tl = timeline([0.0, 60.0])
    loads = orb.planet_loads(tl, maps)
    expected = orb.planet_loads(tl, exact)
    assert loads.infrared is not None
    assert expected.infrared is not None
    np.testing.assert_allclose(loads.infrared.values, expected.infrared.values, rtol=1e-12)
    assert loads.infrared.values[0, 0] == pytest.approx(
        SIGMA * T_PLANET**4 * (R / RADIUS) ** 2, rel=1.5e-3
    )


def test_maps_from_node_tallies_and_checks() -> None:
    cells = 16
    ir = _fake_result(csr_matrix(np.ones((2, cells))), "IR", nodes=[3, 9])
    sol = _fake_result(csr_matrix(2.0 * np.ones((2, cells))), "SOLAR", nodes=[9, 12])
    maps = orb.DirectionMaps.from_tallies(infrared=ir, solar=sol, samples=1)
    # the bands' nodes are joined; a band has zero rows for the nodes it lacks
    np.testing.assert_array_equal(maps.nodes, [3, 9, 12])
    np.testing.assert_array_equal(maps.band("infrared").toarray()[:, 0], [1.0, 1.0, 0.0])
    np.testing.assert_array_equal(maps.band("solar").toarray()[:, 0], [0.0, 2.0, 2.0])
    assert maps.grid.n_bins == cells
    assert orb.DirectionMaps.from_tallies(infrared=ir).solar is None

    with pytest.raises(ValueError, match="band SOLAR"):
        orb.DirectionMaps.from_tallies(solar=ir)
    with pytest.raises(ValueError, match="no escape tally"):
        orb.DirectionMaps.from_tallies(infrared=SimpleNamespace(escape=None))
    with pytest.raises(ValueError, match="resolution"):
        orb.DirectionMaps.from_tallies(
            infrared=_fake_result(csr_matrix(np.ones((1, 15))), "IR", [1])
        )
    with pytest.raises(ValueError, match="different grids"):
        orb.DirectionMaps.from_tallies(
            infrared=ir, solar=_fake_result(csr_matrix(np.ones((1, 64))), "SOLAR", [3])
        )
    with pytest.raises(ValueError, match="face_nodes"):
        orb.DirectionMaps.from_tallies(infrared=_fake_result(csr_matrix(np.ones((2, cells))), "IR"))
    with pytest.raises(ValueError, match="face_nodes has"):
        orb.DirectionMaps.from_tallies(
            infrared=_fake_result(csr_matrix(np.ones((2, cells))), "IR"), face_nodes=[1, 2, 3]
        )
    with pytest.raises(ValueError, match="label"):
        orb.DirectionMaps.from_tallies(
            infrared=_fake_result(csr_matrix(np.ones((2, cells))), "IR", [4])
        )
    with pytest.raises(ValueError, match="infrared result"):
        orb.DirectionMaps.from_tallies()


def test_scene_provider_keeps_the_nodes_of_submodels(monkeypatch: pytest.MonkeyPatch) -> None:
    """A submodel's node keeps its loads: its key does not fit in 32 bits.

    Cut to 32 bits a key is the node's number, so the loads of ``panel:12`` went to node 12 of
    no submodel. The engine's accumulator is stood in for by the exact tally of two plates,
    summed by the numbers it is given.
    """
    tm = pc.ThermalModel("craft")
    tmm = tm.tmm
    tmm.add_submodel("panel")
    panel = tmm.submodel_id("panel")
    assert panel is not None
    tmm.add_node(12)
    tmm.add_node(12, submodel=panel)
    faces = np.array([12, keys.key(12, panel)], dtype=np.int64)
    grid = orb.DirectionGrid.octahedral(16, samples=2)
    areas = (1.0, 3.0)
    exact = orb.AnalyticMapProvider(
        grid=grid,
        elements=[orb.Plate(node=k, normal=(0.0, 0.0, 1.0), area=a) for k, a in enumerate(areas)],
    ).direction_maps()

    class Accumulator:
        def __init__(self, *args: object, **_: object) -> None:
            self.nodes = np.asarray(args[2])

        def result(self) -> SimpleNamespace:
            rows, row = np.unique(self.nodes, return_inverse=True)
            total = csr_matrix((np.ones(2), (row, np.arange(2))), shape=(rows.size, 2))
            escape = csr_matrix(total @ exact.band("infrared"))
            return SimpleNamespace(nodes=rows, escape=escape, band=SimpleNamespace(name="IR"))

    monkeypatch.setattr(pc.radiative, "NodeExchangeAccumulator", Accumulator, raising=False)
    monkeypatch.setattr(
        pc.radiative, "EscapeTallyConfig", lambda resolution: resolution, raising=False
    )
    maps = orb.SceneMapProvider(
        scene=cast("RadiativeScene", SimpleNamespace(accumulate_exchange=lambda *_: None)),
        settings=pc.radiative.TraceSettings(rays_per_face=100),
        face_nodes=faces,
        resolution=16,
    ).direction_maps(("infrared",))
    np.testing.assert_array_equal(maps.nodes, faces)

    loads = orb.planet_loads(timeline([0.0, 180.0, 360.0]), maps)
    orb.OrbitalLoads(infrared=loads.infrared).write(tm)
    tmm.formulas.apply_formulas()
    got = keys.get_values(tm, pcc.tmm.NodeAttribute.QE, faces)
    one = SIGMA * T_PLANET**4 * (R / RADIUS) ** 2
    # The coarse map is 1.4 % off the exact view of the planet; the nodes are what is tested.
    np.testing.assert_allclose(got, [areas[0] * one, areas[1] * one], rtol=2e-2)


def test_scene_provider_checks() -> None:
    scene = cast("RadiativeScene", None)
    settings = pc.radiative.TraceSettings(rays_per_face=100)
    two = np.zeros(2, dtype=np.int64)
    with pytest.raises(ValueError, match="resolution"):
        orb.SceneMapProvider(scene=scene, settings=settings, face_nodes=two, resolution=0)
    with pytest.raises(ValueError, match="samples"):
        orb.SceneMapProvider(scene=scene, settings=settings, face_nodes=two, samples=0)
    along_normals = cast("TraceSettings", SimpleNamespace(normal_emission=True))
    with pytest.raises(ValueError, match="diffuse emission"):
        orb.SceneMapProvider(scene=scene, settings=along_normals, face_nodes=two)
    provider = orb.SceneMapProvider(
        scene=scene, settings=settings, face_nodes=np.array([4, -7, 5], dtype=np.int64)
    )
    np.testing.assert_array_equal(provider.face_nodes, [4, -1, 5])
    assert provider.face_nodes.dtype == np.int64
    with pytest.raises(ValueError, match="band is one of"):
        provider.direction_maps(bands=("visible",))
    if not hasattr(pc.radiative, "EscapeTallyConfig"):
        with pytest.raises(RuntimeError, match="escape-direction tally"):
            provider.direction_maps()
