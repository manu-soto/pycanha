"""Tabled absorptances through the planet fold and the escape-tally maps.

The fold of a uniform planet computes both bands with one row count, so each
band's map carries the tabled rows of both; a tally in face rows is grouped
per node and table like the sunlight of a scene.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from pycanha import orbit as orb

PLANET = orb.Planet(radius=6.4e6, mu=4.0e14, ir_temperature=255.0, albedo=0.3)
SUN = orb.Sun(constant=1360.0, infinitely_far=True, declination=20.0)
T_TABLE = np.array([200.0, 400.0])


def timeline() -> orb.Timeline:
    mission = orb.Mission(
        planet=PLANET,
        sun=SUN,
        orbit=orb.Keplerian(perigee_altitude=7.0e5, inclination=30.0),
        attitude=orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity")),
    )
    return mission.timeline(anomalies=orb.grid(0.0, 360.0, step=10.0))


def plates(eps: float, *, ir_table: str = "") -> list[orb.Plate]:
    """Node 1 nadir plate (emissivity maybe tabled), node 2 tilted plate (untabled)."""
    return [
        orb.Plate(
            node=1,
            normal=(0.0, 0.0, 1.0),
            area=1.0,
            absorptance_infrared=eps,
            absorptance_solar=0.4,
            infrared_table=ir_table,
        ),
        orb.Plate(node=2, normal=(-0.6, 0.0, 0.8), area=2.0, absorptance_solar=0.7),
    ]


def maps_of(elements: list[orb.Plate]) -> orb.DirectionMaps:
    grid = orb.DirectionGrid.lat_long(n_longitude=36, n_latitude=18, samples=2)
    return orb.AnalyticMapProvider(grid=grid, elements=elements).direction_maps()


def test_the_fold_carries_one_band_of_tabled_rows() -> None:
    """Only the infrared band has a table: the fold still sees one row count, and splits back."""
    tl = timeline()
    traced = orb.planet_loads(tl, maps_of(plates(0.6, ir_table="eps_paint")))
    plain = orb.planet_loads(tl, maps_of(plates(0.6)))
    assert traced.infrared is not None
    assert traced.albedo is not None
    assert plain.infrared is not None
    assert plain.albedo is not None
    assert traced.infrared.tabled is not None
    assert traced.albedo.tabled is None
    np.testing.assert_allclose(traced.infrared.values, plain.infrared.values, rtol=1e-12)
    np.testing.assert_allclose(traced.albedo.values, plain.albedo.values, rtol=1e-12)
    # the nadir plate is all of node 1
    np.testing.assert_allclose(
        traced.infrared.tabled.values[:, 0], traced.infrared.node(1), rtol=1e-12
    )
    hot = orb.planet_loads(tl, maps_of(plates(0.45)))
    assert hot.infrared is not None
    # the paint's emissivity falls from 0.6 at 200 K to 0.4 at 400 K: 0.45 at 350 K
    rescaled = traced.infrared.rescaled(
        np.array([350.0, 300.0]), {"eps_paint": lambda t: np.interp(t, T_TABLE, [0.6, 0.4])}
    )
    np.testing.assert_allclose(rescaled.values, hot.infrared.values, rtol=1e-12)


def _materials(alpha: float, eps: float) -> SimpleNamespace:
    """Four faces: 0, 1 painted (both bands tabled), 2 untabled, 3 painted but in no node."""
    return SimpleNamespace(
        properties=np.array(
            [[eps, 0.0, 0.0, alpha, 0.0, 0.0], [0.9, 0.0, 0.0, 0.5, 0.0, 0.0]], dtype=np.float32
        ),
        face_material=np.array([0, 0, 1, 0], dtype=np.int32),
        face_active=np.array([True, True, True, True]),
        emissivity_ir_tables=["eps_paint", ""],
        absorptivity_solar_tables=["alpha_paint", ""],
    )


def _result(band: str, escape: csr_matrix, nodes: object = None) -> SimpleNamespace:
    return SimpleNamespace(escape=escape, band=SimpleNamespace(name=band), nodes=nodes)


def test_a_face_tally_is_grouped_per_node_and_table() -> None:
    rng = np.random.default_rng(5)
    face_nodes = np.array([7, 8, 7, -1])
    escape = {b: csr_matrix(rng.uniform(0.0, 1.0, (4, 16))) for b in ("IR", "Solar")}
    plain = orb.DirectionMaps.from_tallies(
        infrared=_result("IR", escape["IR"]),
        solar=_result("Solar", escape["Solar"]),
        face_nodes=face_nodes,
    )
    maps = orb.DirectionMaps.from_tallies(
        infrared=_result("IR", escape["IR"]),
        solar=_result("Solar", escape["Solar"]),
        face_nodes=face_nodes,
        materials=_materials(0.3, 0.8),
    )
    assert maps.nodes.tolist() == [7, 8]
    for band, engine, reference in (("infrared", "IR", 0.8), ("solar", "Solar", 0.3)):
        differ = maps.band(band) != plain.band(band)
        assert isinstance(differ, csr_matrix)
        assert differ.nnz == 0
        tabled = maps.tabled(band)
        assert tabled is not None
        assert tabled.columns.nodes.tolist() == [7, 8]
        assert tabled.columns.reference.tolist() == [reference, reference]
        rows = escape[engine].toarray()
        np.testing.assert_allclose(tabled.matrix.toarray(), rows[[0, 1]], rtol=1e-15)
    assert plain.tabled("infrared") is None


def test_a_node_tally_of_a_tabled_band_is_refused() -> None:
    escape = csr_matrix(np.ones((2, 16)))
    with pytest.raises(ValueError, match="face rows"):
        orb.DirectionMaps.from_tallies(
            infrared=_result("IR", escape, nodes=np.array([7, 8])),
            face_nodes=np.array([7, 8, 7, -1]),
            materials=_materials(0.3, 0.8),
        )
