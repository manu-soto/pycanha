"""The time line: one clock, the Sun's light and pointing lines, the solar constant, checks."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from pycanha import orbit as orb

PLANET = orb.Planet(radius=6.4e6, mu=4.0e14, j2=1.1e-3)
ORBIT = orb.Keplerian(perigee_altitude=8.0e5, inclination=45.0)
NADIR = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity"))
SUN_POINTED = orb.Pointing(primary=("+Z", "sun"), secondary=("+X", "orbit_normal"))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def mission(
    sun: orb.Sun | None = None,
    attitude: orb.AttitudeLaw = NADIR,
    orbit: orb.Keplerian = ORBIT,
    **kw: float,
) -> orb.Mission:
    return orb.Mission(planet=PLANET, sun=sun or orb.Sun(), orbit=orbit, attitude=attitude, **kw)  # type: ignore[arg-type]


def test_the_clock_is_the_epoch_clock() -> None:
    orbit = orb.Keplerian(perigee_altitude=8.0e5, anomaly_at_epoch=30.0, epoch_time=500.0)
    by_angle = mission(orbit=orbit).timeline(anomalies=[30.0, 120.0, 390.0])
    assert by_angle.time[0] == 500.0
    np.testing.assert_allclose(by_angle.time, orbit.time_at(PLANET, [30.0, 120.0, 390.0]))
    by_time = mission(orbit=orbit).timeline(times=[1000.0, 2000.0, 3000.0])
    np.testing.assert_array_equal(by_time.time, [1000.0, 2000.0, 3000.0])
    np.testing.assert_allclose(by_time.elapsed, [0.0, 1000.0, 2000.0])
    for e in by_angle.events:
        assert e.time == pytest.approx(orbit.time_at(PLANET, e.anomaly)[0])


def test_anomaly_and_time_agree_with_j2_and_chained_arcs_do_not_restart() -> None:
    drifting = orb.Keplerian(perigee_altitude=7.0e5, inclination=98.0, secular_j2=True)
    m = mission(orbit=drifting)
    by_angle = m.timeline(anomalies=[180.0])
    by_time = m.timeline(times=by_angle.time)
    np.testing.assert_allclose(by_time.position, by_angle.position, atol=1e-6)
    whole = m.timeline(anomalies=orb.grid(0.0, 3600.0, step=90.0))
    first = m.timeline(anomalies=orb.grid(0.0, 1800.0, step=90.0))
    second = m.timeline(anomalies=orb.grid(1800.0, 3600.0, step=90.0))
    np.testing.assert_allclose(second.time, whole.time[20:], rtol=1e-14)
    np.testing.assert_allclose(second.position, whole.position[20:], atol=1e-6)
    np.testing.assert_allclose(first.position[-1], second.position[0], atol=1e-6)


def test_solar_constant_follows_the_mission_sigma_and_the_craft_distance() -> None:
    tl = mission().timeline(anomalies=orb.grid(0.0, 360.0, step=30.0))
    d = np.linalg.norm(tl.sun_position - tl.position, axis=1)
    np.testing.assert_allclose(
        tl.solar_constant, 1361.16323073678 * (orb.ASTRONOMICAL_UNIT / d) ** 2, rtol=1e-12
    )
    assert np.ptp(tl.solar_constant) > 0.0
    other = mission(stefan_boltzmann=5.67e-8).timeline(anomalies=orb.grid(0.0, 360.0, step=30.0))
    np.testing.assert_allclose(
        other.solar_constant / tl.solar_constant, 5.67e-8 / orb.STEFAN_BOLTZMANN
    )
    assert other.stefan_boltzmann == 5.67e-8
    far = mission(orb.Sun(infinitely_far=True)).timeline(anomalies=[0.0, 180.0])
    d_far = np.linalg.norm(far.sun_position - far.position, axis=1)
    np.testing.assert_allclose(
        far.solar_constant, 1361.16323073678 * (orb.ASTRONOMICAL_UNIT / d_far) ** 2
    )
    fixed = mission(orb.Sun(constant=1370.0)).timeline(anomalies=[0.0, 90.0])
    np.testing.assert_array_equal(fixed.solar_constant, 1370.0)
    with pytest.raises(ValueError, match="stefan_boltzmann"):
        mission(stefan_boltzmann=0.0)


def test_sun_pointing_line() -> None:
    """A body axis pointed at the Sun follows the planet-to-Sun line, or the craft-to-Sun line."""
    sun = orb.Sun(right_ascension=20.0, declination=-5.0, distance=5.0e9)
    planet_line = mission(sun, SUN_POINTED).timeline(anomalies=orb.grid(0.0, 300.0, step=60.0))
    np.testing.assert_allclose(
        planet_line.attitude[:, :, 2], _unit(planet_line.sun_position), atol=1e-15
    )
    craft = orb.Sun(right_ascension=20.0, declination=-5.0, distance=5.0e9, pointing_line="craft")
    craft_line = mission(craft, SUN_POINTED).timeline(anomalies=orb.grid(0.0, 300.0, step=60.0))
    toward = _unit(craft_line.sun_position - craft_line.position)
    np.testing.assert_allclose(craft_line.attitude[:, :, 2], toward, atol=1e-15)
    np.testing.assert_allclose(
        craft_line.sun_direction_body, np.broadcast_to([0.0, 0.0, 1.0], (6, 3)), atol=1e-12
    )
    parallax = np.arccos(np.clip(np.sum(planet_line.attitude[:, :, 2] * toward, axis=1), -1, 1))
    assert 1e-3 < parallax.max() < 2e-3


def test_light_comes_from_the_source_distance() -> None:
    sun = orb.Sun(distance=5.0e9, light_distance=orb.ASTRONOMICAL_UNIT)
    tl = mission(sun).timeline(anomalies=orb.grid(0.0, 300.0, step=60.0))
    source = _unit(tl.sun_position) * orb.ASTRONOMICAL_UNIT
    np.testing.assert_allclose(tl.sun_direction, _unit(source - tl.position), atol=1e-15)
    # the shadow and the craft's pointing line keep the Sun at its own distance
    near = orb.Sun(distance=5.0e9)
    anomalies = orb.grid(0.0, 360.0, step=1.0)
    for model in (orb.EclipseModel.SUN_CENTRE, orb.EclipseModel.PENUMBRA):
        moved = mission(sun, eclipse=model).timeline(anomalies=anomalies)  # type: ignore[arg-type]
        kept = mission(near, eclipse=model).timeline(anomalies=anomalies)  # type: ignore[arg-type]
        np.testing.assert_array_equal(moved.sunlit_fraction, kept.sunlit_fraction)
        assert [e.anomaly for e in moved.events] == [e.anomaly for e in kept.events]
    craft = orb.Sun(distance=5.0e9, light_distance=orb.ASTRONOMICAL_UNIT, pointing_line="craft")
    pointed = mission(craft, SUN_POINTED).timeline(anomalies=orb.grid(0.0, 300.0, step=60.0))
    centre = _unit(pointed.sun_position - pointed.position)
    np.testing.assert_allclose(pointed.attitude[:, :, 2], centre, atol=1e-15)
    d = np.linalg.norm(tl.sun_position - tl.position, axis=1)  # the irradiance keeps the distance
    np.testing.assert_allclose(
        tl.solar_constant, 1361.16323073678 * (orb.ASTRONOMICAL_UNIT / d) ** 2
    )
    far = mission(orb.Sun(infinitely_far=True)).timeline(anomalies=orb.grid(0.0, 300.0, step=60.0))
    np.testing.assert_allclose(far.sun_direction, _unit(far.sun_position), atol=1e-15)


def test_sun_precession_and_euler_read_the_clock() -> None:
    rate = 360.0 / (365.24219 * 86400.0)
    sun = orb.Sun(right_ascension=10.0, precession_rate=rate)
    tl = mission(sun).timeline(times=[1000.0, 1000.0 + 86400.0])
    ra = np.degrees(np.arctan2(tl.sun_position[:, 1], tl.sun_position[:, 0]))
    np.testing.assert_allclose(ra, 10.0 + rate * tl.time, atol=1e-12)
    # an arc whose first position is at 5 900 s on the clock, the Sun's right ascension given there
    second = orb.Sun(right_ascension=10.0, precession_rate=rate, reference_time=5900.0)
    arc = mission(second, orbit=orb.Keplerian(perigee_altitude=8.0e5, epoch_time=5900.0))
    tl = arc.timeline(anomalies=[0.0, 180.0])
    assert tl.time[0] == 5900.0
    ra = np.degrees(np.arctan2(tl.sun_position[:, 1], tl.sun_position[:, 0]))
    np.testing.assert_allclose(ra, 10.0 + rate * (tl.time - 5900.0), atol=1e-12)
    # rotations start where the clock says: first position and start at 1000 s, phi = 10 deg there
    orbit = orb.Keplerian(perigee_altitude=8.0e5, epoch_time=1000.0)
    spin = orb.Pointing(
        primary=("+Z", (0.0, 0.0, 1.0)),
        secondary=("+X", (1.0, 0.0, 0.0)),
        euler=orb.Euler(phi=10.0, phi_rate=0.05, start_time=1000.0),
    )
    tl = mission(attitude=spin, orbit=orbit).timeline(anomalies=[0.0, 90.0])
    assert tl.time[0] == 1000.0
    phi = np.radians(10.0 + 0.05 * (tl.time - 1000.0))
    np.testing.assert_allclose(
        tl.attitude[:, :, 1], np.column_stack([np.sin(phi), np.cos(phi), 0 * phi]), atol=1e-12
    )


def test_body_frame_views_and_beta() -> None:
    tl = mission(attitude=SUN_POINTED).timeline(anomalies=orb.grid(0.0, 300.0, step=60.0))
    nadir = mission().timeline(anomalies=orb.grid(0.0, 300.0, step=60.0))
    centre = nadir.planet_centre_body
    np.testing.assert_allclose(centre[:, :2], 0.0, atol=1e-6)
    np.testing.assert_allclose(centre[:, 2], nadir.distance)
    np.testing.assert_allclose(nadir.altitude, 8.0e5, rtol=1e-12)
    # beta from the planet-to-Sun line: an equatorial orbit and a Sun at declination 23 deg
    eq = mission(orb.Sun(declination=23.0), orbit=orb.Keplerian(perigee_altitude=8.0e5))
    np.testing.assert_allclose(eq.timeline(anomalies=[0.0, 90.0]).beta_angle, 23.0, atol=1e-12)
    assert len(tl) == 6


def test_time_line_is_read_only() -> None:
    tl = mission().timeline(anomalies=[0.0, 90.0])
    for name in ("time", "position", "attitude", "sunlit_fraction", "solar_constant"):
        assert not getattr(tl, name).flags.writeable


def test_event_step_and_rows_are_checked() -> None:
    m = mission()
    for step in (0.0, -1.0, 1000.0, math.nan):
        with pytest.raises(ValueError, match="event_step"):
            m.timeline(anomalies=[0.0, 360.0], event_step=step)
    tl = m.timeline(anomalies=[0.0, 90.0])
    with pytest.raises(ValueError, match="position must be"):
        dataclasses.replace(tl, position=np.zeros((5, 3)))


def test_an_ephemeris_in_kilometres_is_refused() -> None:
    """Its positions would lie inside the planet, and with no sunlight at any of them."""
    metres = np.array([[7.0e6, 0.0, 0.0], [7.0e6, 1.0e5, 0.0]])
    velocity = np.array([[0.0, 7.5e3, 0.0], [0.0, 7.5e3, 0.0]])

    def craft(position: np.ndarray) -> orb.Mission:
        orbit = orb.Ephemeris(time=np.array([0.0, 13.0]), position=position, velocity=velocity)
        return orb.Mission(planet=PLANET, sun=orb.Sun(), orbit=orbit, attitude=NADIR)

    assert len(craft(metres).timeline()) == 2
    with pytest.raises(ValueError, match=r"position 0 is 7000 m from .* in metres"):
        craft(metres / 1.0e3).timeline()


def test_an_ephemeris_at_any_times() -> None:
    """Between its rows it follows the orbit, and its shadow does not depend on the times."""
    rows = orb.grid(0.0, 12000.0, step=60.0)
    position, velocity = ORBIT.state(PLANET, ORBIT.anomaly_at(PLANET, rows))
    tabled = orb.Mission(
        planet=PLANET,
        sun=orb.Sun(),
        orbit=orb.Ephemeris(time=rows, position=position, velocity=velocity),
        attitude=NADIR,
    )
    times = orb.grid(30.0, 11000.0, step=97.0)
    read, exact = tabled.timeline(times=times), mission().timeline(times=times)
    np.testing.assert_array_equal(read.time, times)
    assert np.linalg.norm(read.position - exact.position, axis=1).max() < 1.0  # metres
    np.testing.assert_allclose(read.sun_direction_body, exact.sun_direction_body, atol=1e-6)
    assert len(exact.events) == 4
    ends = tabled.timeline(times=[30.0, 30.0 + mission().period])  # both at the same place
    for tl, events in ((read, exact.events), (ends, exact.events[:2])):
        assert [e.kind for e in tl.events] == [e.kind for e in events]
        np.testing.assert_allclose([e.time for e in tl.events], [e.time for e in events], atol=0.01)
    assert len(tabled.timeline(times=600.0)) == 1
    with pytest.raises(ValueError, match="outside"):
        tabled.timeline(times=[0.0, 12001.0])


def test_positions_on_the_ground_are_taken() -> None:
    """Rounding, or the planet's flattening, leaves them a little inside its sphere."""
    angle = np.linspace(0.0, 1.5, 40)
    unit = np.stack([np.cos(angle), np.zeros(40), np.sin(angle)], axis=-1)
    flat = 1.0 - np.sin(angle) ** 2 / 298.257
    for ground in (PLANET.radius * unit, PLANET.radius * flat[:, None] * unit):
        orbit = orb.Ephemeris(
            time=np.arange(40.0), position=ground, velocity=np.gradient(ground, axis=0)
        )
        craft = orb.Mission(planet=PLANET, sun=orb.Sun(), orbit=orbit, attitude=NADIR)
        assert len(craft.timeline()) == 40


def test_argument_checks() -> None:
    m = mission()
    with pytest.raises(ValueError, match="exactly one"):
        m.timeline()
    with pytest.raises(ValueError, match="exactly one"):
        m.timeline(anomalies=[0.0], times=[0.0])
    with pytest.raises(ValueError, match="increase"):
        m.timeline(anomalies=[10.0, 5.0])
    with pytest.raises(ValueError, match="empty"):
        m.timeline(times=[])
    with pytest.raises(ValueError, match="times must be finite, and entry 1"):
        m.timeline(times=[0.0, np.nan, 600.0])
    names: dict[str, object] = {"eclipse": "umbral"}
    with pytest.raises(ValueError, match="umbral"):
        orb.Mission(planet=PLANET, sun=orb.Sun(), orbit=ORBIT, attitude=NADIR, **names)  # type: ignore[arg-type]
    names = {"eclipse": "penumbra"}
    by_name = orb.Mission(planet=PLANET, sun=orb.Sun(), orbit=ORBIT, attitude=NADIR, **names)  # type: ignore[arg-type]
    assert by_name.eclipse is orb.EclipseModel.PENUMBRA
    eph = orb.Ephemeris(
        time=np.array([0.0, 10.0]),
        position=np.array([[7e6, 0, 0], [7e6, 1e4, 0]]),
        velocity=np.array([[0, 1e3, 0], [0, 1e3, 0]]),
    )
    on_eph = orb.Mission(planet=PLANET, sun=orb.Sun(), orbit=eph, attitude=NADIR)
    with pytest.raises(ValueError, match="rows"):
        on_eph.timeline(anomalies=[0.0])
    with pytest.raises(TypeError, match="period"):
        _ = on_eph.period
    assert mission().period == pytest.approx(ORBIT.period(PLANET))
    assert math.isnan(on_eph.timeline().anomaly[0])
