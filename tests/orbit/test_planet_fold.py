"""The fold of a uniform planet over a whole time line equals the view-by-view fold to round-off."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_array, csr_matrix

from pycanha import orbit as orb
from pycanha.orbit import _fold
from pycanha.orbit import planet as planet_module
from pycanha.orbit._geometry import unit

R = 6.371e6
PLANET = orb.Planet(radius=R, mu=3.986e14, ir_temperature=255.0, albedo=0.3)
SUN = orb.Sun(right_ascension=20.0, declination=15.0, constant=1361.0, infinitely_far=True)
FACES = {
    1: (1.0, 0.0, 0.0),
    2: (-1.0, 0.0, 0.0),
    3: (0.0, 1.0, 0.0),
    4: (0.0, -1.0, 0.0),
    5: (0.0, 0.0, 1.0),
    6: (0.0, 0.0, -1.0),
    7: (0.6, -0.48, 0.64),
}


def _maps(grid: orb.DirectionGrid) -> orb.DirectionMaps:
    plates = [
        orb.Plate(node=k, normal=n, area=1.0, absorptance_infrared=0.8, absorptance_solar=0.6)
        for k, n in FACES.items()
    ]
    return orb.AnalyticMapProvider(grid=grid, elements=plates).direction_maps()


def _by_view(tl: orb.Timeline, maps: orb.DirectionMaps) -> tuple[np.ndarray, np.ndarray]:
    """The view-by-view fold that surface maps use, on the same time line and maps."""
    n = (len(tl), maps.nodes.size)
    q_ir, q_alb = np.zeros(n), np.zeros(n)
    planet_module._fold_by_view(
        tl,
        maps,
        64,
        tl.planet_centre_body,
        tl.to_body(unit(tl.sun_position)),
        tl.stefan_boltzmann * tl.planet.ir_emissivity,
        q_ir,
        q_alb,
    )
    return q_ir, q_alb


def _check(tl: orb.Timeline, maps: orb.DirectionMaps) -> None:
    loads = orb.planet_loads(tl, maps)
    want_ir, want_alb = _by_view(tl, maps)
    assert loads.infrared is not None
    assert loads.albedo is not None
    assert want_ir.max() > 0.0
    assert want_alb.max() > 0.0
    np.testing.assert_allclose(loads.infrared.values, want_ir, rtol=0.0, atol=1e-10 * want_ir.max())
    np.testing.assert_allclose(loads.albedo.values, want_alb, rtol=0.0, atol=1e-10 * want_alb.max())


def _mission(orbit: orb.Keplerian, attitude: orb.Pointing) -> orb.Mission:
    return orb.Mission(planet=PLANET, sun=SUN, orbit=orbit, attitude=attitude)


NADIR = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity"))
INERTIAL = orb.Pointing(primary=("+Z", (0.2, 0.3, 0.9)), secondary=("+X", (1.0, 0.0, 0.0)))
LOW = orb.Keplerian(perigee_altitude=7.0e5, inclination=98.0, raan=60.0)
ELLIPSE = orb.Keplerian(
    perigee_altitude=5.0e5,
    apogee_altitude=4.0e6,
    inclination=28.5,
    raan=40.0,
    argument_of_periapsis=60.0,
)


@pytest.mark.parametrize(
    ("orbit", "attitude", "positions"),
    [
        (LOW, NADIR, 120),  # one view for every position: the cells summed once
        (ELLIPSE, INERTIAL, 60),  # a view per position, eclipse included
        (LOW, INERTIAL, 6),  # a few positions sharing nothing
    ],
)
def test_octahedral_grid(orbit: orb.Keplerian, attitude: orb.Pointing, positions: int) -> None:
    tl = _mission(orbit, attitude).timeline(
        anomalies=np.linspace(0.0, 360.0, positions, endpoint=False)
    )
    _check(tl, _maps(orb.DirectionGrid.octahedral(64, samples=2)))


def test_views_shared_by_a_few_positions() -> None:
    """Places seen again one to four orbits later under a turning Sun: views of a few positions."""
    sun = orb.Sun(
        right_ascension=20.0,
        declination=15.0,
        constant=1361.0,
        infinitely_far=True,
        precession_rate=0.01,
    )
    mission = orb.Mission(planet=PLANET, sun=sun, orbit=LOW, attitude=INERTIAL)
    base = np.linspace(0.0, mission.period, 6, endpoint=False)
    repeats = [2, 3, 5, 1, 4, 2]
    times = np.sort(
        np.concatenate(
            [b + mission.period * np.arange(r) for b, r in zip(base, repeats, strict=True)]
        )
    )
    _check(mission.timeline(times=times), _maps(orb.DirectionGrid.octahedral(32, samples=2)))


def test_other_grids_and_a_small_disc() -> None:
    """Unequal sample counts (padding), a latitude-longitude grid, and a planet far away."""
    tl = _mission(ELLIPSE, INERTIAL).timeline(anomalies=np.linspace(0.0, 360.0, 20, endpoint=False))
    lat_long = orb.DirectionGrid.lat_long(n_longitude=72, n_latitude=36, samples=3)
    _check(tl, _maps(lat_long))
    assert lat_long.binning is not None
    uneven = orb.DirectionGrid.from_binning(lat_long.binning, n_bins=lat_long.n_bins, samples=9000)
    assert np.unique(np.bincount(uneven.bins)).size > 1
    _check(tl, _maps(uneven))
    far = orb.Keplerian(perigee_altitude=3.6e7, inclination=5.0)
    _check(
        _mission(far, INERTIAL).timeline(anomalies=[0.0, 90.0, 200.0]),
        _maps(orb.DirectionGrid.octahedral(16)),
    )


def test_blocks_of_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Many blocks of columns and of shared positions: nothing is lost between two blocks."""
    monkeypatch.setattr(_fold, "_BLOCK", 1 << 12)
    tl = _mission(ELLIPSE, INERTIAL).timeline(anomalies=np.linspace(0.0, 360.0, 40, endpoint=False))
    _check(tl, _maps(orb.DirectionGrid.octahedral(32)))
    tl = _mission(LOW, NADIR).timeline(anomalies=np.linspace(0.0, 360.0, 40, endpoint=False))
    _check(tl, _maps(orb.DirectionGrid.octahedral(32)))


@pytest.mark.parametrize(
    ("orbit", "attitude", "positions"),
    [(LOW, NADIR, 60), (ELLIPSE, INERTIAL, 40), (LOW, INERTIAL, 5)],
)
def test_the_engine_fold_equals_the_numpy_fold(
    orbit: orb.Keplerian, attitude: orb.Pointing, positions: int
) -> None:
    """planet_loads uses the engine's compiled fold when it has one: the same loads to round-off."""
    run = _fold.engine_fold()
    if run is None:
        pytest.skip("this pycanha-core has no compiled fold (fold_distant_sphere)")
    tl = _mission(orbit, attitude).timeline(
        anomalies=np.linspace(0.0, 360.0, positions, endpoint=False)
    )
    maps = _maps(orb.DirectionGrid.octahedral(64, samples=2))
    assert maps.infrared is not None
    assert maps.solar is not None
    arguments = {
        "centre": tl.planet_centre_body,
        "sun_body": tl.to_body(unit(tl.sun_position)),
        "radius": R,
        "infrared": maps.infrared,
        "solar": maps.solar,
        "ir_flux": 240.0,
        "albedo_flux": np.full(len(tl), 400.0),
    }
    samples = planet_module._grid_samples(maps.grid)
    got_ir, got_alb = run(samples, **arguments)
    want_ir, want_alb = _fold.fold(samples, **arguments)
    assert got_ir is not None
    assert want_ir is not None
    assert got_alb is not None
    assert want_alb is not None
    np.testing.assert_allclose(got_ir, want_ir, rtol=0.0, atol=1e-10 * want_ir.max())
    np.testing.assert_allclose(got_alb, want_alb, rtol=0.0, atol=1e-10 * want_alb.max())


@pytest.mark.parametrize("engine", [False, True])
def test_each_band_has_the_rows_of_its_own_map(engine: bool) -> None:
    """The two bands may map to different rows (nodes, or a node per table)."""
    run = _fold.engine_fold() if engine else _fold.fold
    if run is None:
        pytest.skip("this pycanha-core has no compiled fold (fold_distant_sphere)")
    tl = _mission(ELLIPSE, INERTIAL).timeline(anomalies=np.linspace(0.0, 360.0, 12, endpoint=False))
    maps = _maps(orb.DirectionGrid.octahedral(32))
    assert maps.infrared is not None
    assert maps.solar is not None
    rows = [0, 4, 6]
    arguments: dict[str, Any] = {
        "centre": tl.planet_centre_body,
        "sun_body": tl.to_body(unit(tl.sun_position)),
        "radius": R,
        "ir_flux": 240.0,
        "albedo_flux": np.full(len(tl), 400.0),
    }
    samples = planet_module._grid_samples(maps.grid)
    all_ir, all_alb = run(samples, infrared=maps.infrared, solar=maps.solar, **arguments)
    ir, alb = run(samples, infrared=maps.infrared, solar=maps.solar[rows], **arguments)
    assert all_ir is not None
    assert all_alb is not None
    assert ir is not None
    assert alb is not None
    assert ir.shape == (len(tl), len(FACES))
    assert alb.shape == (len(tl), len(rows))
    np.testing.assert_array_equal(ir, all_ir)
    np.testing.assert_allclose(alb, all_alb[:, rows], rtol=1e-14, atol=0.0)


def test_maps_the_engine_reads_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """A csr_matrix of float64 values and 32-bit indices goes to the engine as it is; any
    other map as a copy that leaves it untouched; a map too large for 32-bit indices not at all."""
    maps = _maps(orb.DirectionGrid.octahedral(16))
    m = maps.infrared
    assert m is not None
    assert m.indices.dtype == np.int32
    assert _fold._engine_map(m) is maps.infrared
    assert _fold._engine_map(None) is None
    wide = m.copy()
    wide.indices, wide.indptr = wide.indices.astype(np.int64), wide.indptr.astype(np.int64)
    for other in (csr_array(m), m.astype(np.float32), wide):
        got = _fold._engine_map(other)
        assert isinstance(got, csr_matrix)
        assert type(got) is csr_matrix
        assert got.dtype == np.float64
        assert got.indices.dtype == np.int32
        assert got.indptr.dtype == np.int32
        np.testing.assert_array_equal(got.toarray(), other.toarray().astype(np.float64))
    assert wide.indices.dtype == np.int64
    monkeypatch.setattr(_fold, "_ENGINE_INDEX", m.nnz - 1)
    assert _fold._engine_map(m) is False


def test_a_position_not_outside_the_planet_is_refused() -> None:
    maps = _maps(orb.DirectionGrid.octahedral(16))
    velocity = [[0.0, 7.5e3, 0.0], [0.0, 7.5e3, 0.0]]
    for inside in (0.95 * R, R):  # within the planet, on its surface
        orbit = orb.Ephemeris(
            time=np.array([0.0, 60.0]),
            position=np.array([[R + 7.0e5, 0.0, 0.0], [inside, 0.0, 0.0]]),
            velocity=np.array(velocity),
        )
        tl = orb.Mission(planet=PLANET, sun=SUN, orbit=orbit, attitude=INERTIAL).timeline()
        with pytest.raises(ValueError, match="outside the planet"):
            orb.planet_loads(tl, maps)


def test_one_band_and_no_view() -> None:
    grid = orb.DirectionGrid.octahedral(32)
    maps = _maps(grid)
    tl = _mission(LOW, NADIR).timeline(anomalies=[0.0, 180.0])
    only_ir = orb.DirectionMaps(grid=grid, nodes=maps.nodes, infrared=maps.infrared)
    loads = orb.planet_loads(tl, only_ir)
    assert loads.albedo is None
    assert loads.infrared is not None
    both = orb.planet_loads(tl, maps).infrared
    assert both is not None
    np.testing.assert_allclose(loads.infrared.values, both.values)
    # a face that looks away from the planet gets nothing, at every position
    face_up = orb.AnalyticMapProvider(
        grid=grid, elements=[orb.Plate(node=9, normal=(0.0, 0.0, 1.0), area=1.0)]
    ).direction_maps()
    zenith = orb.Pointing(primary=("+Z", "zenith"), secondary=("+X", "velocity"))
    away = _mission(LOW, zenith).timeline(anomalies=np.linspace(0.0, 360.0, 10, endpoint=False))
    loads = orb.planet_loads(away, face_up)
    assert loads.infrared is not None
    assert math.isclose(float(np.abs(loads.infrared.values).max()), 0.0, abs_tol=0.0)
