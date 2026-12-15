"""Eclipses of a circular orbit against closed forms, and the solar-disc overlap."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import root_scalar

from pycanha import orbit as orb
from pycanha.orbit.eclipse import cap_overlap_rad

R = 6.4e6
PLANET = orb.Planet(radius=R, mu=4.0e14)
ALT = 7.0e5
RADIUS = R + ALT
NADIR = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity"))


def mission(sun: orb.Sun, model: str, inclination: float = 0.0, raan: float = 0.0) -> orb.Mission:
    orbit = orb.Keplerian(perigee_altitude=ALT, inclination=inclination, raan=raan)
    return orb.Mission(
        planet=PLANET, sun=sun, orbit=orbit, attitude=NADIR, eclipse=orb.EclipseModel(model)
    )


def events(tl: orb.Timeline) -> list[tuple[str, float]]:
    return [(e.kind, e.anomaly) for e in tl.events]


@pytest.mark.parametrize("beta", [0.0, 20.0, 50.0])
def test_cylindrical_shadow_of_a_circular_orbit(beta: float) -> None:
    # equatorial orbit, Sun on +X at declination beta: beta is the beta angle
    sun = orb.Sun(right_ascension=0.0, declination=beta, infinitely_far=True)
    tl = mission(sun, "cylindrical").timeline(anomalies=orb.grid(0.0, 360.0, step=1.0))
    half = math.degrees(
        math.acos(math.sqrt(1.0 - (R / RADIUS) ** 2) / math.cos(math.radians(beta)))
    )
    assert events(tl) == [
        ("eclipse_entry", pytest.approx(180.0 - half, abs=1e-9)),
        ("eclipse_exit", pytest.approx(180.0 + half, abs=1e-9)),
    ]
    np.testing.assert_allclose(tl.beta_angle, beta, atol=1e-12)
    shadow = (tl.anomaly > 180.0 - half) & (tl.anomaly < 180.0 + half)
    np.testing.assert_array_equal(tl.sunlit_fraction, np.where(shadow, 0.0, 1.0))
    period = 2.0 * math.pi * math.sqrt(RADIUS**3 / PLANET.mu)
    duration = tl.events[1].time - tl.events[0].time
    assert duration == pytest.approx(2.0 * half / 360.0 * period, rel=1e-10)


def test_no_eclipse_above_the_limiting_beta() -> None:
    limit = math.degrees(math.asin(R / RADIUS))
    anomalies = orb.grid(0.0, 360.0, step=2.0)
    parallel = orb.Sun(declination=limit + 0.001, infinitely_far=True)
    assert mission(parallel, "cylindrical").timeline(anomalies=anomalies).events == ()
    just_below = orb.Sun(declination=limit - 0.001, infinitely_far=True)
    assert len(mission(just_below, "cylindrical").timeline(anomalies=anomalies).events) == 2
    # the solar disc (about 0.27 deg in radius) still clips the planet a little above the limit
    sun_radius = math.degrees(math.asin(orb.SUN_RADIUS / orb.ASTRONOMICAL_UNIT))
    grazing = orb.Sun(declination=limit + 0.5 * sun_radius, infinitely_far=True)
    tl = mission(grazing, "penumbra").timeline(anomalies=anomalies)
    assert [e.kind for e in tl.events] == ["penumbra_entry", "penumbra_exit"]
    assert 0.5 < tl.sunlit_fraction.min() < 1.0
    clear = orb.Sun(declination=limit + 1.01 * sun_radius, infinitely_far=True)
    tl = mission(clear, "penumbra").timeline(anomalies=anomalies)
    assert tl.events == ()
    assert np.all(tl.sunlit_fraction == 1.0)


@pytest.mark.parametrize("distance", [1.5e11, 2.0e9])
def test_sun_centre_shadow_against_the_cone(distance: float) -> None:
    sun = orb.Sun(distance=distance)
    tl = mission(sun, "sun_centre").timeline(anomalies=orb.grid(0.0, 360.0, step=1.0))
    # the line from the craft to a point Sun at distance D grazes the planet where
    # cos(theta) = (R^2 - sqrt((r^2 - R^2) (D^2 - R^2))) / (r D)
    c = (R * R - math.sqrt((RADIUS**2 - R * R) * (distance**2 - R * R))) / (RADIUS * distance)
    theta = math.degrees(math.acos(c))
    assert events(tl) == [
        ("eclipse_entry", pytest.approx(theta, abs=1e-9)),
        ("eclipse_exit", pytest.approx(360.0 - theta, abs=1e-9)),
    ]
    # a point Sun at finite distance throws a shadow slightly wider than the cylinder
    cyl = mission(sun, "cylindrical").timeline(anomalies=[0.0, 360.0]).events
    assert tl.events[0].anomaly < cyl[0].anomaly


def _angles(theta_deg: float, distance: float) -> tuple[float, float, float]:
    """gamma, alpha, beta for a craft on the circle, Sun along +X, computed here independently."""
    th = math.radians(theta_deg)
    p = np.array([RADIUS * math.cos(th), RADIUS * math.sin(th), 0.0])
    s = np.array([distance, 0.0, 0.0]) - p
    cos_g = float(np.dot(-p, s) / (np.linalg.norm(p) * np.linalg.norm(s)))
    gamma = math.acos(cos_g)
    return gamma, math.asin(R / RADIUS), math.asin(orb.SUN_RADIUS / float(np.linalg.norm(s)))


def test_penumbra_boundaries_and_fraction() -> None:
    d = orb.ASTRONOMICAL_UNIT
    sun = orb.Sun(distance=d)
    tl = mission(sun, "penumbra").timeline(anomalies=orb.grid(0.0, 360.0, step=0.5))
    kinds = [e.kind for e in tl.events]
    assert kinds == ["penumbra_entry", "umbra_entry", "umbra_exit", "penumbra_exit"]

    def outer(x: float) -> float:
        g, a, b = _angles(x, d)
        return g - (a + b)

    def inner(x: float) -> float:
        g, a, b = _angles(x, d)
        return g - (a - b)

    expected = [root_scalar(f, bracket=(100.0, 120.0), xtol=1e-13).root for f in (outer, inner)]
    expected += [360.0 - expected[1], 360.0 - expected[0]]
    np.testing.assert_allclose([e.anomaly for e in tl.events], expected, atol=1e-8)
    # through the penumbra the visible fraction falls from 1 to 0, monotonically
    nus = np.linspace(expected[0] - 0.01, expected[1] + 0.01, 201)
    nu_tl = mission(sun, "penumbra").timeline(anomalies=nus)
    frac = nu_tl.sunlit_fraction
    assert frac[0] == 1.0
    assert frac[-1] == 0.0
    assert np.all(np.diff(frac) <= 1e-12)
    # the binary sun-centre switch sits inside the penumbra, where about half the disc shows
    centre = mission(sun, "sun_centre").timeline(anomalies=[0.0, 180.0]).events[0].anomaly
    assert expected[0] < centre < expected[1]
    half = mission(sun, "penumbra").timeline(anomalies=[centre]).sunlit_fraction[0]
    assert half == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize(
    ("alpha", "beta", "gamma"),
    [(1.1, 0.0047, 1.1), (1.1, 0.0047, 1.103), (0.6, 0.3, 0.5), (0.2, 0.9, 0.95), (1.0, 1.2, 1.5)],
)
def test_cap_overlap_against_quadrature(alpha: float, beta: float, gamma: float) -> None:
    def ring(rho: float) -> float:
        # arc of the ring at angle rho from the centre of cap b that lies inside cap a
        if rho == 0.0:
            return 2.0 * math.pi if gamma < alpha else 0.0
        c = (math.cos(alpha) - math.cos(rho) * math.cos(gamma)) / (math.sin(rho) * math.sin(gamma))
        return 2.0 * math.acos(min(1.0, max(-1.0, c))) * math.sin(rho)

    expected = quad(ring, 0.0, beta, limit=400, epsabs=1e-14, epsrel=1e-11)[0]
    assert float(cap_overlap_rad(alpha, beta, gamma)) == pytest.approx(
        expected, rel=1e-8, abs=1e-15
    )


def test_cap_overlap_limits() -> None:
    assert float(cap_overlap_rad(0.5, 0.2, 0.8)) == 0.0
    assert float(cap_overlap_rad(0.5, 0.2, 0.1)) == pytest.approx(2 * math.pi * (1 - math.cos(0.2)))
    lune = cap_overlap_rad(math.pi / 2, math.pi / 2, np.array([0.3, 1.0, 2.0]))
    np.testing.assert_allclose(lune, 2.0 * (math.pi - np.array([0.3, 1.0, 2.0])), rtol=1e-12)


def test_eclipse_offset_brackets_each_event() -> None:
    sun = orb.Sun()
    m = mission(sun, "sun_centre")
    plain = m.timeline(anomalies=orb.grid(0.0, 360.0, step=10.0))
    tl = m.timeline(anomalies=orb.grid(0.0, 360.0, step=10.0), eclipse_offset=0.5)
    assert len(tl) == len(plain) + 4
    for event in plain.events:
        for side in (-0.25, 0.25):
            assert np.min(np.abs(tl.anomaly - (event.anomaly + side))) < 1e-9
    k = np.argmin(np.abs(tl.anomaly - (plain.events[0].anomaly - 0.25)))
    assert tl.sunlit_fraction[k] == 1.0
    assert tl.sunlit_fraction[k + 1] == 0.0
    # times follow the anomalies of the added positions
    assert np.all(np.diff(tl.time) > 0.0)
    with pytest.raises(ValueError, match="positive"):
        m.timeline(anomalies=[0.0, 360.0], eclipse_offset=0.0)


def test_events_on_an_ephemeris_match_the_ellipse() -> None:
    sun = orb.Sun(right_ascension=40.0, declination=5.0)
    m = mission(sun, "penumbra", inclination=40.0, raan=10.0)
    times = orb.grid(0.0, 6000.0, step=30.0)
    kep = m.timeline(times=times)
    eph = orb.Mission(
        planet=PLANET,
        sun=sun,
        orbit=orb.Ephemeris(time=times, position=kep.position, velocity=kep.velocity),
        attitude=NADIR,
        eclipse=orb.EclipseModel.PENUMBRA,
    ).timeline()
    assert [e.kind for e in eph.events] == [e.kind for e in kep.events]
    np.testing.assert_allclose(
        [e.time for e in eph.events], [e.time for e in kep.events], atol=1e-3
    )
    assert all(math.isnan(e.anomaly) for e in eph.events)
    np.testing.assert_allclose(eph.sunlit_fraction, kep.sunlit_fraction, atol=1e-12)
