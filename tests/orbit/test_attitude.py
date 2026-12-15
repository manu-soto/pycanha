"""Attitude laws: frames are proper rotations and point where they are told to."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pycanha import orbit as orb

PLANET = orb.Planet(radius=6.4e6, mu=4.0e14)
SUN = orb.Sun(right_ascension=75.0, declination=-15.0, distance=1.4e11)
ORBIT = orb.Keplerian(perigee_altitude=5.0e5, apogee_altitude=1.5e6, inclination=70.0, raan=20.0)
ANOMALIES = np.linspace(0.0, 350.0, 36)
FIXED = orb.Pointing(primary=("+Z", (0.0, 0.0, 1.0)), secondary=("+X", (1.0, 0.0, 0.0)))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def states(sun: orb.Sun = SUN, anomalies: np.ndarray = ANOMALIES) -> orb.OrbitState:
    """Orbit states built here from the orbit and the Sun (planet-to-Sun pointing line)."""
    t = ORBIT.time_at(PLANET, anomalies)
    r, v = ORBIT.state(PLANET, anomalies)
    sun_position = sun.position(t)
    return orb.OrbitState(
        time=t, position=r, velocity=v, sun_position=sun_position, sun_pointing=_unit(sun_position)
    )


def assert_rotations(att: np.ndarray) -> None:
    eye = np.broadcast_to(np.eye(3), att.shape)
    np.testing.assert_allclose(np.swapaxes(att, 1, 2) @ att, eye, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(att), 1.0, atol=1e-12)


@pytest.mark.parametrize("direction", orb.DIRECTIONS)
def test_primary_axis_points_at_each_named_direction(direction: str) -> None:
    secondary = "sun" if direction not in ("sun", "anti_sun") else "nadir"
    st = states()
    att = orb.Pointing(primary=("-Y", direction), secondary=("+X", secondary)).body_to_inertial(st)
    assert_rotations(att)
    np.testing.assert_allclose(-att[:, :, 1], _unit(st.direction(direction)), atol=1e-12)


def test_named_directions_by_hand() -> None:
    st = states()
    np.testing.assert_allclose(st.direction("nadir"), -st.position)
    np.testing.assert_allclose(st.direction("ANTI_VELOCITY"), -st.velocity)
    np.testing.assert_allclose(st.direction("normal_to_orbit"), np.cross(st.position, st.velocity))
    np.testing.assert_allclose(st.direction("true_sun"), st.sun_pointing)
    np.testing.assert_allclose(st.direction("anti_true_sun"), -st.sun_pointing)
    with pytest.raises(ValueError, match="unknown pointing direction"):
        st.direction("moon")


def test_secondary_is_the_best_alignment() -> None:
    st = states()
    law = orb.Pointing(primary=("+Z", "sun"), secondary=("+X", (0.0, 0.0, 1.0)))
    att = law.body_to_inertial(st)
    x_axis, z_axis = att[:, :, 0], att[:, :, 2]
    np.testing.assert_allclose(z_axis, st.sun_pointing, atol=1e-12)
    north = np.array([0.0, 0.0, 1.0])
    expected = _unit(north - (z_axis @ north)[:, None] * z_axis)
    np.testing.assert_allclose(x_axis, expected, atol=1e-12)


def test_general_vectors_give_a_fixed_frame() -> None:
    att = FIXED.body_to_inertial(states())
    np.testing.assert_allclose(att, np.broadcast_to(np.eye(3), att.shape), atol=1e-15)
    oblique = orb.Pointing(
        primary=((1.0, 1.0, 0.0), (0.0, 1.0, 0.0)), secondary=((0.0, 0.0, 2.0), (1.0, 0.0, 0.0))
    )
    att = oblique.body_to_inertial(states())
    assert_rotations(att)
    np.testing.assert_allclose(
        att[0] @ _unit(np.array([1.0, 1.0, 0.0])), [0.0, 1.0, 0.0], atol=1e-15
    )


def _turned(euler: orb.Euler, time: float = 0.0) -> np.ndarray:
    return euler.matrix([time])[0]


@pytest.mark.parametrize(
    ("euler", "axis", "expected"),
    [
        # phi turns Y towards X about Z
        (orb.Euler(phi=30.0), 1, [0.5, math.sqrt(3) / 2, 0.0]),
        # psi turns X towards Z about Y
        (orb.Euler(psi=30.0), 0, [math.sqrt(3) / 2, 0.0, 0.5]),
        # omega turns Y towards Z about X
        (orb.Euler(omega=30.0), 1, [0.0, math.sqrt(3) / 2, 0.5]),
        # phi then psi about the turned axes: X -> -Y -> Z, Y -> X
        (orb.Euler(phi=90.0, psi=90.0), 0, [0.0, 0.0, 1.0]),
        (orb.Euler(phi=90.0, psi=90.0), 1, [1.0, 0.0, 0.0]),
        # psi first turns X onto Z; phi then turns Y onto that turned X: Y -> Z
        (orb.Euler(phi=90.0, psi=90.0, order=("psi", "phi", "omega")), 1, [0.0, 0.0, 1.0]),
        # numpy scalars are constants too
        (orb.Euler(phi=np.float32(30.0)), 1, [0.5, math.sqrt(3) / 2, 0.0]),
        (orb.Euler(phi=np.int64(90)), 1, [1.0, 0.0, 0.0]),
    ],
)
def test_euler_rotations_by_hand(euler: orb.Euler, axis: int, expected: list[float]) -> None:
    m = _turned(euler)
    assert_rotations(m[None])
    np.testing.assert_allclose(m[:, axis], expected, atol=1e-7)


def test_euler_rates_start_time_tables_and_functions() -> None:
    t = np.array([100.0, 130.0, 160.0])
    rated = orb.Euler(phi=5.0, phi_rate=0.5, start_time=100.0)
    np.testing.assert_allclose(rated.angles(t)["phi"], [5.0, 20.0, 35.0])
    np.testing.assert_allclose(orb.Euler(omega=lambda c: 2.0 * c).angles(t)["omega"], 2.0 * t)
    with pytest.raises(ValueError, match="order"):
        orb.Euler(order=("phi", "phi", "omega"))
    with pytest.raises(ValueError, match=r"\(m, 2\)"):
        orb.Euler(phi=np.ones((3, 3))).angles(t)
    with pytest.raises(ValueError, match="increase"):
        orb.Euler(phi=[[0.0, 1.0], [0.0, 2.0]]).angles(t)


def test_euler_tables_are_read_as_written() -> None:
    """A step of 270 degrees between rows turns the long way; unwrap reads it the short way."""
    table = [[0.0, 0.0], [100.0, 270.0]]
    np.testing.assert_allclose(orb.Euler(phi=table).angles([50.0, 150.0])["phi"], [135.0, 270.0])
    short = orb.Euler(phi=table, unwrap=True).angles([50.0])["phi"]
    np.testing.assert_allclose(short, [-45.0])
    # tables are on the clock; a rate counts from start_time
    both = orb.Euler(phi=table, phi_rate=1.0, start_time=40.0).angles([50.0])["phi"]
    np.testing.assert_allclose(both, [145.0])


def test_euler_rate_spins_the_body() -> None:
    st = states()
    law = orb.Pointing(
        primary=("+Z", (0.0, 0.0, 1.0)),
        secondary=("+X", (1.0, 0.0, 0.0)),
        euler=orb.Euler(phi_rate=0.01),
    )
    att = law.body_to_inertial(st)
    phi = np.radians(0.01 * st.time)
    np.testing.assert_allclose(
        att[:, :, 1], np.column_stack([np.sin(phi), np.cos(phi), 0 * phi]), atol=1e-12
    )


def test_planet_local_frame() -> None:
    st = states()
    att = orb.LocalFrame(orientation="planet").body_to_inertial(st)
    assert_rotations(att)
    np.testing.assert_allclose(att[:, :, 2], _unit(st.position), atol=1e-12)
    assert np.all(np.sum(att[:, :, 0] * st.velocity, axis=1) > 0.0)
    np.testing.assert_allclose(np.sum(att[:, :, 0] * st.position, axis=1), 0.0, atol=1e-6)
    normal = _unit(np.cross(st.position, st.velocity))
    np.testing.assert_allclose(att[:, :, 1], normal, atol=1e-12)  # Z x X = r x v


def test_sun_local_frames() -> None:
    st = states()
    true_sun = orb.LocalFrame(orientation="true_sun").body_to_inertial(st)
    sun = orb.LocalFrame(orientation="sun").body_to_inertial(st)
    assert_rotations(true_sun)
    assert_rotations(sun)
    np.testing.assert_allclose(true_sun[:, :, 2], _unit(st.sun_position), atol=1e-15)
    assert np.all(true_sun[:, 2, 0] > 0.0)  # +X on the north side
    np.testing.assert_allclose(true_sun[:, 2, 1], 0.0, atol=1e-15)  # +Y in the equator
    np.testing.assert_allclose(sun[:, :, 0], np.broadcast_to([0.0, 0.0, 1.0], (36, 3)), atol=1e-15)
    ra = math.radians(75.0)
    np.testing.assert_allclose(sun[0][:, 2], [math.cos(ra), math.sin(ra), 0.0], atol=1e-15)
    equator = states(orb.Sun(right_ascension=75.0, declination=0.0))
    a = orb.LocalFrame(orientation="true_sun").body_to_inertial(equator)
    b = orb.LocalFrame(orientation="sun").body_to_inertial(equator)
    np.testing.assert_allclose(a, b, atol=1e-15)


def test_degenerate_positions_take_the_nearest_defined_secondary() -> None:
    """Yaw steering: +Z nadir, +X towards the Sun; at the sub-solar point the two are parallel."""
    on_plane = orb.Sun(right_ascension=0.0, declination=0.0)
    flat = orb.Keplerian(perigee_altitude=7.0e5)
    nus = np.array([170.0, 175.0, 180.0, 185.0])
    t = flat.time_at(PLANET, nus)
    r, v = flat.state(PLANET, nus)
    sp = on_plane.position(t)
    st = orb.OrbitState(time=t, position=r, velocity=v, sun_position=sp, sun_pointing=_unit(sp))
    law = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "sun"))
    att = law.body_to_inertial(st)
    assert_rotations(att)
    # at 180 deg the Sun is behind the planet's centre, on the nadir line: the body's X axis as
    # turned at 175 deg (the earlier neighbour) stands in for the Sun there
    np.testing.assert_allclose(att[2][:, 2], _unit(-r[2]), atol=1e-12)
    x_175 = att[1][:, 0]
    nadir = _unit(-r[2])
    expected_x = _unit(x_175 - (x_175 @ nadir) * nadir)
    np.testing.assert_allclose(att[2][:, 0], expected_x, atol=1e-12)


def test_degenerate_laws_are_refused() -> None:
    st = states()
    with pytest.raises(ValueError, match="every position"):
        orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "zenith")).body_to_inertial(st)
    with pytest.raises(ValueError, match="orientation"):
        orb.LocalFrame(orientation="transfer")  # type: ignore[arg-type]


def test_laws_are_checked_at_construction() -> None:
    with pytest.raises(ValueError, match="body vectors are parallel"):
        orb.Pointing(primary=("+Z", "nadir"), secondary=("-Z", "velocity"))
    with pytest.raises(ValueError, match="body axis"):
        orb.Pointing(primary=("+Q", "nadir"), secondary=("+X", "velocity"))
    with pytest.raises(ValueError, match="unknown pointing direction"):
        orb.Pointing(primary=("+Z", "nadri"), secondary=("+X", "velocity"))
    with pytest.raises(ValueError, match="three finite numbers"):
        orb.Pointing(primary=("+Z", (0.0, 0.0, 0.0)), secondary=("+X", "velocity"))
    with pytest.raises(ValueError, match="pair"):
        orb.Pointing(primary=("+Z",), secondary=("+X", "velocity"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="phi"):
        orb.Euler(phi=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="increase"):
        orb.Euler(psi=[[10.0, 1.0], [0.0, 2.0]])
    with pytest.raises(ValueError, match="finite"):
        orb.Euler(omega_rate=math.inf)
    with pytest.raises(ValueError, match="pole"):
        orb.LocalFrame(orientation="true_sun").body_to_inertial(states(orb.Sun(declination=90.0)))
