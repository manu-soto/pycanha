"""Planet, Sun and surface maps."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pycanha as pc
from pycanha import orbit as orb


def test_reachable_from_the_package_root() -> None:
    assert pc.orbit.Planet is orb.Planet


def test_planet_checks_and_surface_gravity() -> None:
    p = orb.Planet.from_surface_gravity(radius=6.4e6, gravity=9.8)
    assert p.mu == pytest.approx(9.8 * 6.4e6**2)
    assert p.albedo == 0.0
    assert p.ir_temperature == 0.0
    with pytest.raises(ValueError, match="radius"):
        orb.Planet(radius=0.0, mu=1.0)
    with pytest.raises(ValueError, match="mu"):
        orb.Planet(radius=1.0, mu=-1.0)
    with pytest.raises(TypeError):
        orb.Planet(6.4e6, 4.0e14)  # type: ignore[misc]


def test_solar_constant_is_pinned() -> None:
    """sigma T^4 (R / d)^2, CODATA sigma and the IAU nominal Sun: 1361.163 W/m^2 at 1 au."""
    sun = orb.Sun()
    s = sun.irradiance(orb.ASTRONOMICAL_UNIT)
    assert float(s) == pytest.approx(1361.16323073678, rel=1e-12)
    other = sun.irradiance(orb.ASTRONOMICAL_UNIT, stefan_boltzmann=5.67e-8)
    assert float(other) == pytest.approx(1361.0733521259456, rel=1e-12)
    luminosity = orb.STEFAN_BOLTZMANN * orb.SUN_TEMPERATURE**4 * 4.0 * math.pi * orb.SUN_RADIUS**2
    assert luminosity == pytest.approx(3.82799e26, rel=1e-5)
    np.testing.assert_allclose(
        sun.irradiance([orb.ASTRONOMICAL_UNIT, 2 * orb.ASTRONOMICAL_UNIT]),
        [1361.16323073678, 1361.16323073678 / 4.0],
        rtol=1e-12,
    )
    assert float(orb.Sun(constant=1370.0).irradiance(1.0e11)) == 1370.0


def test_sun_position_and_precession() -> None:
    sun = orb.Sun(right_ascension=30.0, declination=10.0, distance=2.0e11, precession_rate=1e-3)
    p = sun.position([0.0, 1000.0])
    np.testing.assert_allclose(np.linalg.norm(p, axis=1), 2.0e11)
    ra = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    np.testing.assert_allclose(ra, [30.0, 31.0], atol=1e-12)
    np.testing.assert_allclose(np.degrees(np.arcsin(p[:, 2] / 2.0e11)), 10.0, atol=1e-12)
    # the right ascension given is the one at reference_time: an arc that starts at 5 900 s
    later = orb.Sun(right_ascension=30.0, precession_rate=1e-3, reference_time=5900.0)
    q = later.position([5900.0, 6900.0])
    np.testing.assert_allclose(np.degrees(np.arctan2(q[:, 1], q[:, 0])), [30.0, 31.0], atol=1e-12)


def test_sun_checks() -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        orb.Sun(distance=math.inf)
    with pytest.raises(ValueError, match="light_distance"):
        orb.Sun(light_distance=0.0)
    with pytest.raises(ValueError, match="pointing_line"):
        orb.Sun(pointing_line="moon")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="solar constant"):
        orb.Sun(constant=0.0)
    assert orb.Sun().pointing_line == "planet"


def test_surface_map_reading() -> None:
    m = orb.SurfaceMap(values=np.array([[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0]]))
    # columns at longitudes -90, 0, 90, 180; rows at latitudes +90 (first), -90
    pts = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
    )
    np.testing.assert_allclose(m.evaluate(pts), [6.0, 7.0, 8.0, 1.0, 11.0])
    diag = np.array([[math.cos(math.radians(45.0)), -math.sin(math.radians(45.0)), 0.0]])
    np.testing.assert_allclose(m.evaluate(diag), [5.5])
    np.testing.assert_allclose(m.evaluate(pts[:1], power=2), [(1.0 + 121.0) / 2.0])
    nearest = orb.SurfaceMap(values=m.values, interpolate=False)
    # latitude 30 north, longitude -90: nearest to the first row
    np.testing.assert_allclose(nearest.evaluate(np.array([[0.0, -math.sqrt(0.75), 0.5]])), [0.0])
    np.testing.assert_allclose(nearest.evaluate(np.array([[0.0, -math.sqrt(0.75), -0.5]])), [10.0])
    with pytest.raises(ValueError, match="matrix"):
        orb.SurfaceMap(values=np.ones(4))
    assert not m.values.flags.writeable


def test_surface_map_frame() -> None:
    """(0, 0) at the sub-solar point, north on the axis side; the offsets turn the sphere."""
    dec = math.radians(20.0)
    sun = np.array([[math.cos(dec), 0.0, math.sin(dec)]])
    m = orb.SurfaceMap(values=np.ones((3, 4)))
    f = m.frame(sun)[0]
    np.testing.assert_allclose(f[:, 0], sun[0], atol=1e-15)
    np.testing.assert_allclose(f[:, 1], [0.0, 1.0, 0.0], atol=1e-15)  # east
    assert f[2, 2] > 0.0
    tilted = orb.SurfaceMap(values=np.ones((3, 4)), latitude_offset=-20.0).frame(sun)[0]
    np.testing.assert_allclose(tilted[:, 2], [0.0, 0.0, 1.0], atol=1e-15)  # the planet's north
    turned = orb.SurfaceMap(values=np.ones((3, 4)), longitude_offset=90.0).frame(sun)[0]
    np.testing.assert_allclose(turned[:, 0], f[:, 1], atol=1e-15)
    with pytest.raises(ValueError, match="poles"):
        m.frame(np.array([[0.0, 0.0, 1.0]]))
