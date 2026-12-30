"""Keplerian orbits, the epoch clock and ephemerides, against closed forms and a quadrature."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.integrate import quad

from pycanha import orbit as orb
from pycanha.orbit.orbits import (
    _eccentric_from_mean_rad,
    _KeplerTrack,
    _mean_from_true_rad,
    _true_from_mean_rad,
)

PLANET = orb.Planet(radius=6.4e6, mu=4.0e14, j2=1.1e-3)


def test_grid() -> None:
    np.testing.assert_allclose(orb.grid(0.0, 360.0, step=90.0), [0.0, 90.0, 180.0, 270.0, 360.0])
    np.testing.assert_allclose(orb.grid(0.0, 1.0, step=0.1)[-1], 1.0)
    np.testing.assert_allclose(orb.grid(0.0, 10.0, step=4.0), [0.0, 4.0, 8.0, 10.0])
    assert orb.grid(0.0, 0.3, step=0.1).size == 4  # no near-duplicate end from round-off
    for step in (1e-9, 1e-320):  # these ended in an error of memory and of overflow
        with pytest.raises(ValueError, match="gives more than 1000000 values"):
            orb.grid(0.0, 360.0, step=step)
    np.testing.assert_allclose(orb.grid(5.0, 6.0, count=3), [5.0, 5.5, 6.0])
    with pytest.raises(ValueError, match="exactly one"):
        orb.grid(0.0, 1.0)
    with pytest.raises(ValueError, match="step"):
        orb.grid(0.0, 1.0, step=-1.0)


def test_period_of_an_ellipse() -> None:
    orbit = orb.Keplerian(perigee_altitude=4.0e5, apogee_altitude=3.0e6, inclination=50.0)
    a = PLANET.radius + 0.5 * (4.0e5 + 3.0e6)
    expected = 2.0 * math.pi * math.sqrt(a**3 / PLANET.mu)
    assert orbit.period(PLANET) == pytest.approx(expected, rel=1e-14)
    np.testing.assert_allclose(
        orbit.time_at(PLANET, [0.0, 360.0, 1080.0]), [0.0, expected, 3.0 * expected], rtol=1e-12
    )


def _pieces(lo: float, hi: float) -> list[tuple[float, float]]:
    """Split [lo, hi] at multiples of 180 deg so the quadrature never straddles an apsis."""
    cuts = [lo, *[k * 180.0 for k in range(math.ceil(lo / 180.0), math.floor(hi / 180.0) + 1)], hi]
    return [(a, b) for a, b in itertools.pairwise(cuts) if b > a]


@pytest.mark.parametrize("eccentricity", [0.0, 0.3, 0.9])
def test_time_against_quadrature(eccentricity: float) -> None:
    a = 8.0e7  # perigee above the surface for every eccentricity here
    orbit = orb.Keplerian.from_elements(
        PLANET,
        semi_major_axis=a,
        eccentricity=eccentricity,
        anomaly_at_epoch=-40.0,
        epoch_time=50.0,
    )
    nus = np.array([-40.0, 10.0, 170.0, 190.0, 359.0, 400.0, 725.0])
    p = a * (1.0 - eccentricity**2)
    h = math.sqrt(PLANET.mu * p)

    def dt(nu: float) -> float:
        r = p / (1.0 + eccentricity * math.cos(nu))
        return r * r / h

    expected = [
        50.0
        + sum(
            quad(dt, math.radians(lo), math.radians(hi), limit=200)[0]
            for lo, hi in _pieces(-40.0, x)
        )
        for x in nus
    ]
    np.testing.assert_allclose(orbit.time_at(PLANET, nus), expected, rtol=1e-12, atol=1e-6)


def test_anomaly_time_round_trip() -> None:
    orbit = orb.Keplerian(perigee_altitude=5.0e5, apogee_altitude=2.0e7, anomaly_at_epoch=-30.0)
    nus = np.linspace(-30.0, 700.0, 97)
    np.testing.assert_allclose(orbit.anomaly_at(PLANET, orbit.time_at(PLANET, nus)), nus, atol=1e-9)


@pytest.mark.parametrize("e", [0.0, 0.1, 0.7, 0.97])
def test_anomaly_functions_invert_over_revolutions(e: float) -> None:
    nu = np.linspace(-3.0 * math.pi, 5.0 * math.pi, 1001)
    m = _mean_from_true_rad(nu, e)
    assert np.all(np.diff(m) > 0.0)
    np.testing.assert_allclose(_true_from_mean_rad(m, e), nu, atol=1e-10)
    ecc = _eccentric_from_mean_rad(m, e)
    np.testing.assert_allclose(ecc - e * np.sin(ecc), m, atol=1e-12)


def test_state_vectors_match_the_ellipse() -> None:
    orbit = orb.Keplerian(
        perigee_altitude=3.0e5,
        apogee_altitude=4.0e6,
        inclination=63.4,
        raan=40.0,
        argument_of_periapsis=270.0,
    )
    track = _KeplerTrack(orbit, PLANET)
    nus = np.linspace(0.0, 360.0, 73)
    r, v = orbit.state(PLANET, nus)
    e, p, a = track.eccentricity, track.semi_latus_rectum, track.semi_major_axis
    np.testing.assert_allclose(
        np.linalg.norm(r, axis=1), p / (1 + e * np.cos(np.radians(nus))), rtol=1e-13
    )
    energy = 0.5 * np.sum(v * v, axis=1) - PLANET.mu / np.linalg.norm(r, axis=1)
    np.testing.assert_allclose(energy, -PLANET.mu / (2 * a), rtol=1e-12)
    h = np.cross(r, v)
    np.testing.assert_allclose(np.linalg.norm(h, axis=1), math.sqrt(PLANET.mu * p), rtol=1e-12)
    i, node = math.radians(63.4), math.radians(40.0)
    normal = [math.sin(i) * math.sin(node), -math.sin(i) * math.cos(node), math.cos(i)]
    np.testing.assert_allclose(
        h / np.linalg.norm(h, axis=1)[:, None], np.tile(normal, (73, 1)), atol=1e-12
    )
    # the ascending node is where the anomaly is minus the argument of periapsis
    r_node, _ = orbit.state(PLANET, -270.0)
    np.testing.assert_allclose(
        r_node[0] / np.linalg.norm(r_node[0]), [math.cos(node), math.sin(node), 0.0], atol=1e-12
    )


def test_bad_orbits_are_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="perigee"):
        orb.Keplerian(perigee_altitude=-1.0e6)
    with pytest.raises(ValueError, match="perigee"):
        orb.Keplerian(perigee_altitude=1.0e6, apogee_altitude=5.0e5)
    with pytest.raises(ValueError, match="finite"):
        orb.Keplerian(perigee_altitude=1.0e6, inclination=math.nan)


def test_sun_synchronous_node_drift() -> None:
    earth = orb.Planet.earth()
    altitude = 7.0e5
    inc = orb.sun_synchronous_inclination(earth, altitude=altitude)
    assert inc == pytest.approx(98.18, abs=0.01)
    orbit = orb.Keplerian(perigee_altitude=altitude, inclination=inc, raan=10.0, secular_j2=True)
    day = 86400.0
    node = []
    for t in (0.0, day):
        r, _ = _KeplerTrack(orbit, earth).states(np.array([0.0, 90.0]), np.array([t, t]))
        h = np.cross(r[0], r[1])
        node.append(math.degrees(math.atan2(h[0], -h[1])))
    assert node[1] - node[0] == pytest.approx(360.0 / 365.24219, rel=1e-10)
    with pytest.raises(ValueError, match="j2"):
        orb.sun_synchronous_inclination(orb.Planet(radius=6.4e6, mu=4.0e14), altitude=7.0e5)


def test_drift_counts_from_the_epoch() -> None:
    """With J2 the plane at an anomaly depends on its time on the epoch clock, not on a call."""
    earth = orb.Planet.earth()
    orbit = orb.Keplerian(perigee_altitude=7.0e5, inclination=98.0, secular_j2=True)
    r_by_angle, _ = orbit.state(earth, [180.0, 3780.0])
    track = _KeplerTrack(orbit, earth)
    t = orbit.time_at(earth, [180.0, 3780.0])
    r_by_time, _ = track.states(orbit.anomaly_at(earth, t), t)
    np.testing.assert_allclose(r_by_angle, r_by_time, atol=1e-6)
    # ten turns later the node has moved: the same anomaly is elsewhere
    assert np.linalg.norm(r_by_angle[1] - r_by_angle[0]) > 1.0e4


def test_ephemeris_hermite_follows_the_ellipse() -> None:
    orbit = orb.Keplerian(perigee_altitude=6.0e5, apogee_altitude=9.0e5, inclination=30.0)
    times = orb.grid(0.0, 6000.0, step=60.0)
    r, v = orbit.state(PLANET, orbit.anomaly_at(PLANET, times))
    eph = orb.Ephemeris(time=times, position=r, velocity=v)
    mid = times[:-1] + 30.0
    r_mid, v_mid = orbit.state(PLANET, orbit.anomaly_at(PLANET, mid))
    pos, vel = eph.interpolate(mid)
    assert np.max(np.linalg.norm(pos - r_mid, axis=1)) < 1.0  # measured 0.34 m
    assert np.max(np.linalg.norm(vel - v_mid, axis=1)) < 0.05
    table = np.column_stack([times, r, v])
    np.testing.assert_array_equal(orb.Ephemeris.from_table(table).position, r)


def test_ephemeris_checks_and_copies() -> None:
    t = np.array([0.0, 10.0, 20.0])
    r = np.ones((3, 3))
    with pytest.raises(ValueError, match="increase"):
        orb.Ephemeris(time=np.zeros(2), position=np.ones((2, 3)), velocity=np.ones((2, 3)))
    five = np.ones((5, 3))
    for name in ("time", "position", "velocity"):  # a row that was missing in a file
        rows = {"time": np.arange(3.0), "position": np.ones((3, 3)), "velocity": np.ones((3, 3))}
        rows[name][1] = np.nan
        with pytest.raises(ValueError, match=r"row 1 .* not finite"):
            orb.Ephemeris(**rows)
    with pytest.raises(ValueError, match=r"\(n, 3\)"):  # transposed input is refused
        orb.Ephemeris(time=np.arange(5.0), position=five.T, velocity=five)
    with pytest.raises(ValueError, match="7"):
        orb.Ephemeris.from_table(np.ones((3, 6)))
    eph = orb.Ephemeris(time=t, position=r, velocity=r)
    t[1] = 50.0
    np.testing.assert_array_equal(eph.time, [0.0, 10.0, 20.0])
    assert not eph.time.flags.writeable
    with pytest.raises(ValueError, match="outside"):
        eph.interpolate([30.0])
