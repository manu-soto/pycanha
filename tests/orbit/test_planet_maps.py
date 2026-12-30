"""Planet infrared and albedo from direction maps, against closed forms and quadratures.

Tolerances are about twice the error measured with one-degree bins and four
samples per bin, so that a regression of the method shows.
"""

from __future__ import annotations

import dataclasses
import math
import tracemalloc
from collections.abc import Callable

import numpy as np
import pytest

from pycanha import orbit as orb

R = 6.4e6
ALT = 7.0e5
RADIUS = R + ALT
SIGMA = orb.STEFAN_BOLTZMANN
T_PLANET = 255.0
S = 1360.0
PLANET = orb.Planet(radius=R, mu=4.0e14, ir_temperature=T_PLANET, albedo=0.3)
#: Sun far along +X: at anomaly 0 the craft is over the sub-solar point, at 90 over the terminator
SUN = orb.Sun(constant=S, infinitely_far=True)
NADIR = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity"))
GRID = orb.DirectionGrid.lat_long(n_longitude=360, n_latitude=180, samples=2)

#: Radiosity [W/m^2] of the planet at unit surface normals (m, 3), the Sun direction (3,) given.
type Radiosity = Callable[[np.ndarray, np.ndarray], np.ndarray]


def timeline(
    anomalies: list[float],
    sun: orb.Sun = SUN,
    inclination: float = 0.0,
    planet: orb.Planet = PLANET,
    sigma: float = SIGMA,
) -> orb.Timeline:
    orbit = orb.Keplerian(perigee_altitude=ALT, inclination=inclination)
    mission = orb.Mission(
        planet=planet, sun=sun, orbit=orbit, attitude=NADIR, stefan_boltzmann=sigma
    )
    return mission.timeline(anomalies=anomalies)


def plates(*elements: orb.Plate | orb.Sphere, grid: orb.DirectionGrid = GRID) -> orb.DirectionMaps:
    return orb.AnalyticMapProvider(grid=grid, elements=list(elements)).direction_maps()


def quadrature(
    tl: orb.Timeline, k: int, normal: tuple[float, float, float], radiosity: Radiosity
) -> float:
    """Irradiance [W/m^2] on a plate from the planet: (1/pi) int J max(0, n.d) d omega over the cap.

    Polar coordinates about the nadir: Gauss-Legendre in the angle from it,
    the midpoint rule in azimuth (periodic).
    """
    c = tl.planet_centre_body[k]
    dist = float(np.linalg.norm(c))
    axis = c / dist
    e1 = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    n = np.asarray(normal) / np.linalg.norm(normal)
    alpha = math.asin(R / dist)
    sun = tl.to_body(tl.sun_position / np.linalg.norm(tl.sun_position, axis=1)[:, None])[k]
    x, wx = np.polynomial.legendre.leggauss(600)
    eta = 0.5 * alpha * (x + 1.0)
    w_eta = 0.5 * alpha * wx
    n_psi = 2400
    psi = (np.arange(n_psi) + 0.5) * 2.0 * math.pi / n_psi
    ce, se = np.cos(eta)[:, None, None], np.sin(eta)[:, None, None]
    d = ce * axis + se * (np.cos(psi)[None, :, None] * e1 + np.sin(psi)[None, :, None] * e2)
    t = dist * ce[..., 0] - np.sqrt(np.clip(R * R - (dist * se[..., 0]) ** 2, 0.0, None))
    surface_normal = (t[..., None] * d - c) / R
    cos_plate = np.clip(d @ n, 0.0, None)
    j = radiosity(surface_normal.reshape(-1, 3), sun).reshape(cos_plate.shape)
    weights = (w_eta * np.sin(eta))[:, None] * (2.0 * math.pi / n_psi)
    return float(np.sum(weights * j * cos_plate) / math.pi)


def uniform_ir(n: np.ndarray, _s: np.ndarray) -> np.ndarray:
    return np.full(n.shape[0], SIGMA * T_PLANET**4)


def albedo(a: float) -> Radiosity:
    def j(n: np.ndarray, s: np.ndarray) -> np.ndarray:
        return a * S * np.clip(n @ s, 0.0, None)

    return j


def test_the_quadrature_reproduces_the_closed_form() -> None:
    """The reference used below, checked where the answer is known: (R/r)^2 for a nadir plate."""
    value = quadrature(timeline([0.0]), 0, (0.0, 0.0, 1.0), uniform_ir)
    assert value == pytest.approx(SIGMA * T_PLANET**4 * (R / RADIUS) ** 2, rel=1e-9)


def test_lat_long_grid() -> None:
    assert GRID.solid_angle.sum() == pytest.approx(4.0 * math.pi, rel=1e-13)
    np.testing.assert_allclose(np.linalg.norm(GRID.directions, axis=1), 1.0, atol=1e-15)
    assert GRID.binning is not None
    np.testing.assert_array_equal(GRID.binning(GRID.directions), GRID.bins)
    coarse = orb.DirectionGrid.lat_long(n_longitude=8, n_latitude=4, samples=2)
    assert coarse.n_bins == 32
    np.testing.assert_allclose(coarse.solid_angle[:8], coarse.solid_angle[0])
    assert coarse.solid_angle[:8].sum() == pytest.approx(2 * math.pi * (1 - math.sin(math.pi / 4)))
    assert not GRID.directions.flags.writeable


def test_grid_from_a_binning_function() -> None:
    lat_long = orb.DirectionGrid.lat_long(n_longitude=12, n_latitude=6, samples=3)
    assert lat_long.binning is not None
    fib = orb.DirectionGrid.from_binning(lat_long.binning, n_bins=lat_long.n_bins, samples=200_000)
    assert fib.solid_angle.sum() == pytest.approx(4.0 * math.pi)
    np.testing.assert_allclose(fib.solid_angle, lat_long.solid_angle, rtol=5e-3)
    assert orb.DirectionGrid.from_binning(lat_long.binning, n_bins=72).directions.shape == (288, 3)
    with pytest.raises(ValueError, match="bin numbers"):
        orb.DirectionGrid(
            directions=np.zeros((1, 3)), weights=np.ones(1), bins=np.array([5]), n_bins=2
        )


def test_plate_map_closes() -> None:
    """A plate facing a pole of the grid absorbs exactly its area from a black sky all round."""
    maps = plates(orb.Plate(node=7, normal=(0.0, 0.0, -1.0), area=2.5))
    assert maps.band("infrared").sum() == pytest.approx(2.5, rel=1e-12)
    two = orb.AnalyticMapProvider(
        grid=GRID, elements=[orb.Plate(node=7, normal=(0.0, 0.0, 1.0), area=2.5, two_sided=True)]
    )
    assert two.direction_maps(["infrared"]).band("infrared").sum() == pytest.approx(5.0, rel=1e-12)
    with pytest.raises(ValueError, match="band"):
        orb.Plate(node=1, normal=(0.0, 0.0, 1.0), area=1.0).response(GRID.directions, "ir")


def test_black_plate_facing_nadir() -> None:
    tl = timeline([0.0, 90.0, 180.0], planet=dataclasses.replace(PLANET, albedo=0.0))
    loads = orb.planet_loads(tl, plates(orb.Plate(node=1, normal=(0.0, 0.0, 1.0), area=1.0)))
    expected = SIGMA * T_PLANET**4 * (R / RADIUS) ** 2
    assert loads.infrared is not None
    np.testing.assert_allclose(loads.infrared.node(1), expected, rtol=1e-4)  # measured 4.6e-5
    assert loads.albedo is None  # no albedo, no band


def test_small_black_sphere() -> None:
    rho = 0.5
    loads = orb.planet_loads(timeline([30.0]), plates(orb.Sphere(node=4, radius=rho)))
    factor = 0.5 * (1.0 - math.sqrt(1.0 - (R / RADIUS) ** 2))
    expected = SIGMA * T_PLANET**4 * factor * 4.0 * math.pi * rho**2
    assert loads.infrared is not None
    assert loads.infrared.node(4)[0] == pytest.approx(expected, rel=1e-4)  # measured ~4e-5


@pytest.mark.parametrize(("tilt", "tol"), [(30.0, 6e-5), (75.0, 1e-4), (110.0, 5e-4)])
def test_tilted_plate_infrared(tilt: float, tol: float) -> None:
    planet = dataclasses.replace(PLANET, ir_emissivity=0.9)
    tl = timeline([0.0], planet=planet)
    t = math.radians(tilt)
    normal = (math.sin(t), 0.3 * math.sin(t), math.cos(t))
    loads = orb.planet_loads(
        tl, plates(orb.Plate(node=2, normal=normal, area=1.0, absorptance_infrared=0.8))
    )
    expected = 0.8 * 0.9 * quadrature(tl, 0, normal, uniform_ir)
    assert loads.infrared is not None
    assert loads.infrared.node(2)[0] == pytest.approx(expected, rel=tol)


@pytest.mark.parametrize(
    ("anomaly", "normal", "tol"),
    [
        (0.0, (0.0, 0.0, 1.0), 1.5e-4),  # over the sub-solar point, facing it
        (90.0, (0.0, 0.0, 1.0), 7e-4),  # over the terminator: the Sun on the plate's horizon
        (60.0, (0.5, 0.0, 1.0), 2.5e-4),  # tilted, the terminator in view
        (180.0, (0.0, 0.0, 1.0), 0.0),  # over the night side: nothing
    ],
)
def test_albedo_against_quadrature(
    anomaly: float, normal: tuple[float, float, float], tol: float
) -> None:
    tl = timeline([anomaly])
    maps = plates(orb.Plate(node=3, normal=normal, area=2.0, absorptance_solar=0.6))
    loads = orb.planet_loads(tl, maps)
    expected = 0.6 * 2.0 * quadrature(tl, 0, normal, albedo(0.3))
    assert loads.albedo is not None
    if expected == 0.0:
        assert loads.albedo.node(3)[0] == 0.0
    else:
        assert loads.albedo.node(3)[0] == pytest.approx(expected, rel=tol)


def test_error_falls_with_the_bin_size() -> None:
    """Halving the bins shrinks the error; it comes from bins the limb and terminator cross."""
    tl = timeline([60.0])
    normal = (0.5, 0.0, 1.0)
    exact = quadrature(tl, 0, normal, albedo(0.3))
    errors = []
    for n_lon in (180, 360, 720):
        grid = orb.DirectionGrid.lat_long(n_longitude=n_lon, n_latitude=n_lon // 2)
        maps = orb.AnalyticMapProvider(
            grid=grid, elements=[orb.Plate(node=3, normal=normal, area=1.0)]
        ).direction_maps(["solar"])
        loads = orb.planet_loads(tl, maps)
        assert loads.albedo is not None
        errors.append(abs(loads.albedo.node(3)[0] / exact - 1.0))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-4


def test_limb_coverage_is_not_rounded_to_samples() -> None:
    """One sample per bin still gives the disc's solid angle: limb cells count by the share covered.

    Here the limb runs along a ring of bins; counting each bin as in or out by
    its one sample would miss a 0.3 degree strip all round (about -0.8 %).
    """
    grid = orb.DirectionGrid.lat_long(n_longitude=360, n_latitude=180, samples=1)
    maps = orb.AnalyticMapProvider(
        grid=grid, elements=[orb.Sphere(node=1, radius=1.0)]
    ).direction_maps(["infrared"])
    loads = orb.planet_loads(timeline([0.0]), maps)
    disc = 2.0 * math.pi * (1.0 - math.sqrt(1.0 - (R / RADIUS) ** 2))
    assert loads.infrared is not None
    assert loads.infrared.node(1)[0] == pytest.approx(
        SIGMA * T_PLANET**4 * disc, rel=1e-3
    )  # 7.6e-4


def test_mission_sigma_scales_the_planet_emission() -> None:
    maps = plates(orb.Plate(node=1, normal=(0.0, 0.0, 1.0), area=1.0))
    a = orb.planet_loads(timeline([0.0]), maps).infrared
    b = orb.planet_loads(timeline([0.0], sigma=5.67e-8), maps).infrared
    assert a is not None
    assert b is not None
    assert b.values[0, 0] / a.values[0, 0] == pytest.approx(5.67e-8 / SIGMA, rel=1e-14)


def test_uniform_matrix_equals_uniform() -> None:
    tl = timeline([0.0, 60.0, 150.0])
    maps = plates(
        orb.Plate(node=1, normal=(0.2, 0.1, 1.0), area=1.0),
        grid=orb.DirectionGrid.lat_long(n_longitude=120, n_latitude=60),
    )
    flat = orb.planet_loads(tl, maps)
    mapped_planet = dataclasses.replace(
        PLANET,
        albedo=orb.SurfaceMap(values=np.full((5, 8), 0.3)),
        ir_temperature=orb.SurfaceMap(values=np.full((5, 8), T_PLANET), interpolate=False),
    )
    mapped = orb.planet_loads(timeline([0.0, 60.0, 150.0], planet=mapped_planet), maps)
    assert flat.infrared is not None
    assert flat.albedo is not None
    assert mapped.infrared is not None
    assert mapped.albedo is not None
    np.testing.assert_allclose(mapped.infrared.values, flat.infrared.values, rtol=1e-12)
    np.testing.assert_allclose(mapped.albedo.values, flat.albedo.values, rtol=1e-12)


def test_first_row_is_the_north() -> None:
    """Over each pole of a polar orbit a nadir plate sees only the matrix row of that pole.

    The visible cap (26 degrees about the pole) lies inside the 45 degrees that
    each pole row of a three-row matrix covers when read from the nearest point.
    """
    north, equator, south = 250.0, 240.0, 210.0
    rows = np.array([[north] * 4, [equator] * 4, [south] * 4])
    planet = dataclasses.replace(
        PLANET, albedo=0.0, ir_temperature=orb.SurfaceMap(values=rows, interpolate=False)
    )
    loads = orb.planet_loads(
        timeline([90.0, 270.0], inclination=90.0, planet=planet),
        plates(orb.Plate(node=1, normal=(0.0, 0.0, 1.0), area=1.0)),
    )
    assert loads.infrared is not None
    q = loads.infrared.node(1)
    view = (R / RADIUS) ** 2
    assert q[0] == pytest.approx(SIGMA * north**4 * view, rel=1e-4)
    assert q[1] == pytest.approx(SIGMA * south**4 * view, rel=1e-4)


def test_day_and_night_hemispheres() -> None:
    """Nearest-point reading of a two-column map: the Sun's hemisphere hot, the other cold."""
    hot, cold = 300.0, 200.0
    planet = dataclasses.replace(
        PLANET,
        albedo=0.0,
        ir_temperature=orb.SurfaceMap(values=np.array([[hot, cold]] * 3), interpolate=False),
    )
    loads = orb.planet_loads(
        timeline([0.0, 90.0, 180.0], planet=planet),
        plates(orb.Plate(node=1, normal=(0.0, 0.0, 1.0), area=1.0)),
    )
    assert loads.infrared is not None
    q = loads.infrared.node(1)
    view = (R / RADIUS) ** 2
    assert q[0] == pytest.approx(SIGMA * hot**4 * view, rel=1e-4)
    assert q[1] == pytest.approx(SIGMA * 0.5 * (hot**4 + cold**4) * view, rel=1e-4)
    assert q[2] == pytest.approx(SIGMA * cold**4 * view, rel=1e-4)


def test_latitude_map_interpolates_flux_and_honours_the_offset() -> None:
    """T^4 linear in latitude is read exactly by bilinear interpolation; the offset tilts it."""
    lats = np.linspace(90.0, -90.0, 7)  # the rows, north first
    t4 = 4.0e9 + 2.0e7 * lats
    matrix = np.repeat((t4**0.25)[:, None], 6, axis=1)
    dec = 20.0
    sun = orb.Sun(declination=dec, constant=S, infinitely_far=True)
    plate = (0.3, -0.2, 1.0)
    maps = plates(orb.Plate(node=1, normal=plate, area=1.0))
    for offset in (0.0, -dec):
        surface = orb.SurfaceMap(values=matrix, latitude_offset=offset)
        planet = dataclasses.replace(PLANET, albedo=0.0, ir_temperature=surface)
        tl = timeline([0.0, 70.0], sun=sun, inclination=50.0, planet=planet)
        loads = orb.planet_loads(tl, maps)
        assert loads.infrared is not None
        q = loads.infrared.node(1)
        for k in range(2):
            frame = surface.frame(tl.sun_position)[k]

            def flux(
                n: np.ndarray,
                _s: np.ndarray,
                k: int = k,
                frame: np.ndarray = frame,
                tl: orb.Timeline = tl,
            ) -> np.ndarray:
                ics = n @ tl.attitude[k].T
                lat = np.degrees(np.arcsin(np.clip(ics @ frame[:, 2], -1.0, 1.0)))
                return SIGMA * (4.0e9 + 2.0e7 * lat)

            assert q[k] == pytest.approx(quadrature(tl, k, plate, flux), rel=2e-4)


def test_any_provider_plugs_in() -> None:
    """A provider is anything with direction_maps(); its grid can come from a bin function."""
    lat_long = orb.DirectionGrid.lat_long(n_longitude=90, n_latitude=45)
    assert lat_long.binning is not None
    fib = orb.DirectionGrid.from_binning(lat_long.binning, n_bins=lat_long.n_bins, samples=400_000)

    class Tallied:
        def direction_maps(self, bands: object = ("infrared", "solar")) -> orb.DirectionMaps:
            maps = orb.AnalyticMapProvider(
                grid=lat_long, elements=[orb.Plate(node=9, normal=(0.0, 0.0, 1.0), area=1.0)]
            ).direction_maps()
            return orb.DirectionMaps(
                grid=fib, nodes=maps.nodes, infrared=maps.infrared, solar=maps.solar
            )

    provider: orb.MapProvider = Tallied()
    loads = orb.planet_loads(timeline([0.0]), provider.direction_maps())
    assert loads.infrared is not None
    assert loads.infrared.node(9)[0] == pytest.approx(
        SIGMA * T_PLANET**4 * (R / RADIUS) ** 2, rel=5e-3
    )


def test_no_albedo_from_inside_the_shadow() -> None:
    """From inside the shadow only the night side is in view: zero albedo there, exactly."""
    maps = plates(orb.Plate(node=1, normal=(0.0, 0.0, 1.0), area=1.0))
    for sun in (SUN, orb.Sun(constant=S, distance=5.0e9)):
        tl = timeline(list(np.linspace(100.0, 140.0, 81)), sun=sun)
        loads = orb.planet_loads(tl, maps)
        assert loads.albedo is not None
        dark = tl.sunlit_fraction == 0.0
        assert dark.any()
        assert not dark.all()
        np.testing.assert_array_equal(loads.albedo.node(1)[dark], 0.0)
        assert loads.albedo.node(1)[0] > 0.0


def test_maps_and_loads_checks() -> None:
    maps = orb.AnalyticMapProvider(
        grid=GRID, elements=[orb.Plate(node=1, normal=(0.0, 0.0, 1.0), area=1.0)]
    ).direction_maps(["solar"])
    with pytest.raises(ValueError, match="no infrared"):
        maps.band("infrared")
    with pytest.raises(ValueError, match="band"):
        maps.band("uv")
    with pytest.raises(ValueError, match="expected"):
        orb.DirectionMaps(grid=GRID, nodes=np.array([1, 2]), infrared=maps.solar)
    tl = timeline([0.0, 120.0, 240.0, 360.0])
    loads = orb.planet_loads(tl, maps)
    assert loads.infrared is None  # no infrared map: no infrared load
    assert loads.albedo is not None
    values = loads.albedo.values
    assert loads.albedo.total().shape == (4,)
    expected_mean = np.trapezoid(values[:, 0], tl.time) / (tl.time[-1] - tl.time[0])
    assert loads.albedo.mean()[0] == pytest.approx(expected_mean)
    assert not values.flags.writeable
    with pytest.raises(KeyError):
        loads.albedo.node(99)
    with pytest.raises(ValueError, match="positions, nodes"):
        orb.NodeLoads(time=tl.time, nodes=np.array([1]), values=np.zeros((2, 1)))
    dark = dataclasses.replace(PLANET, albedo=0.0, ir_temperature=0.0)
    nothing = orb.planet_loads(timeline([0.0], planet=dark), maps)
    assert nothing.infrared is None
    assert nothing.albedo is None


@pytest.mark.parametrize("attitude", ["nadir", "inertial"])
def test_repeated_views_and_chunks_do_not_change_the_result(attitude: str) -> None:
    """A nadir-pointed circular orbit shares one view; an inertial body needs one per position.

    Either way, chunks and position-by-position evaluation give the same loads.
    """
    elements = [orb.Plate(node=1, normal=(0.0, 0.3, 1.0), area=1.0), orb.Sphere(node=2, radius=0.2)]
    maps = plates(*elements, grid=orb.DirectionGrid.lat_long(n_longitude=72, n_latitude=36))
    law = NADIR
    if attitude == "inertial":
        law = orb.Pointing(primary=("+Z", (0.0, -1.0, 0.0)), secondary=("+X", (1.0, 0.0, 0.0)))
    mission = orb.Mission(
        planet=PLANET, sun=SUN, orbit=orb.Keplerian(perigee_altitude=ALT), attitude=law
    )
    anomalies = np.linspace(0.0, 350.0, 11)
    tl = mission.timeline(anomalies=anomalies)
    a = orb.planet_loads(tl, maps, chunk=64)
    b = orb.planet_loads(tl, maps, chunk=3)
    for x, y in ((a.infrared, b.infrared), (a.albedo, b.albedo)):
        assert x is not None
        assert y is not None
        np.testing.assert_allclose(x.values, y.values, rtol=1e-13)
    # The positions of a shared view are all seen from the place of the first, equal to theirs to
    # round-off: a nanometre. At 105 degrees what is left of the albedo, 1/1000 of the peak, comes
    # whole from the edge of the disc, where that nanometre changes the part of each sample that is
    # covered: some 1e-11 of the value. The error is measured against each node's peak.
    assert a.albedo is not None
    peak = a.albedo.values.max(axis=0)
    assert np.all(peak > 0.0)  # nor NaN, which the comparison below would accept
    for k, nu in enumerate(anomalies):
        single = orb.planet_loads(mission.timeline(anomalies=[float(nu)]), maps)
        assert single.infrared is not None
        assert single.albedo is not None
        assert a.infrared is not None
        np.testing.assert_allclose(single.infrared.values[0], a.infrared.values[k], rtol=1e-12)
        np.testing.assert_allclose(
            single.albedo.values[0] / peak, a.albedo.values[k] / peak, rtol=0.0, atol=1e-12
        )
    with pytest.raises(ValueError, match="chunk"):
        orb.planet_loads(tl, maps, chunk=0)


def test_memory_stays_bounded_with_two_maps_and_one_band() -> None:
    """Two maps on one frame, infrared only: nothing located for the albedo is kept per position.

    The located points of one position take about 0.2 MB here; 120 positions
    kept would add about 25 MB to the peak.
    """
    surface = orb.SurfaceMap(values=np.full((5, 8), 255.0))
    planet = dataclasses.replace(
        PLANET, ir_temperature=surface, albedo=orb.SurfaceMap(values=np.full((5, 8), 0.3))
    )
    grid = orb.DirectionGrid.lat_long(n_longitude=180, n_latitude=90)
    maps = orb.AnalyticMapProvider(
        grid=grid, elements=[orb.Plate(node=1, normal=(0.0, 0.0, 1.0), area=1.0)]
    ).direction_maps(["infrared"])
    tl = timeline(list(np.linspace(0.0, 357.0, 120)), planet=planet)
    tracemalloc.start()
    loads = orb.planet_loads(tl, maps, chunk=4)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert loads.infrared is not None
    assert peak < 10e6


def test_node_loads_copy_the_values_given() -> None:
    values = np.ones((2, 1))
    loads = orb.NodeLoads(time=np.array([0.0, 1.0]), nodes=np.array([7]), values=values)
    values[0, 0] = 5.0
    assert loads.values[0, 0] == 1.0
    assert values.flags.writeable
    assert not loads.values.flags.writeable
