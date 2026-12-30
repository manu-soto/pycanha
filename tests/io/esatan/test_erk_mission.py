"""DEFINE_MISSION into the orbit module: defaults, positions, attitude, profiles, refusals."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from pycanha import orbit as orb
from pycanha.io.esatan.cases import read_erg_session, read_esatan_erk
from pycanha.io.esatan.cases.mission import (
    PARITY_LIGHT_DISTANCE,
    PARITY_STEFAN_BOLTZMANN,
    MissionNotReadError,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.cases import RadiativeCaseSpec
    from pycanha.io.esatan.cases.erk import CaseFileRead


def read(tmp_path: Path, body: str) -> CaseFileRead:
    path = tmp_path / "mission.erk"
    path.write_text(f"BEGIN_MODEL M\nRADIATIVE_CASE A;\n{body}\nEND_MODEL\n", encoding="utf-8")
    return read_esatan_erk(path, on_diagnostic=lambda _: None)


def case(tmp_path: Path, mission: str, before: str = "", after: str = "") -> RadiativeCaseSpec:
    result = read(tmp_path, f"{before}DEFINE_MISSION(radiative_case = A{mission});\n{after}")
    assert not result.diagnostics.items, [str(d) for d in result.diagnostics]
    return result.session.radiative_case("A")


def test_a_case_without_define_mission_has_no_mission(tmp_path: Path) -> None:
    result = read(tmp_path, "DEFINE_RADIATIVE_CASE(radiative_case = A);")
    assert result.session.radiative_case("A").mission is None


def test_a_mission_starts_from_the_defaults(tmp_path: Path) -> None:
    spec = case(tmp_path, "").mission
    assert spec is not None
    mission, positions = spec.to_mission()
    assert isinstance(mission.orbit, orb.Keplerian)
    assert (mission.orbit.perigee_altitude, mission.orbit.apogee_altitude) == (8.0e5, 8.0e5)
    assert mission.planet.radius == 6.371e6
    assert mission.planet.mu == pytest.approx(9.80655 * 6.371e6**2)
    assert (mission.planet.albedo, mission.planet.ir_temperature) == (0.3, 288.0)
    assert isinstance(mission.attitude, orb.LocalFrame)
    assert mission.attitude.orientation == "planet"
    assert mission.sun.distance == 1.4959787e11
    assert (mission.sun.temperature, mission.sun.radius) == (5770.0, 6.9599e8)
    assert positions.anomalies is not None
    assert list(positions.anomalies) == [0.0, 60.0, 120.0, 180.0, 240.0, 300.0, 360.0]
    assert positions.eclipse_offset is None


def test_the_two_profiles(tmp_path: Path) -> None:
    spec = case(tmp_path, "").mission
    assert spec is not None
    esatan, _ = spec.to_mission("esatan")
    assert esatan.stefan_boltzmann == PARITY_STEFAN_BOLTZMANN
    assert esatan.sun.light_distance == PARITY_LIGHT_DISTANCE
    assert esatan.eclipse is orb.EclipseModel.SUN_CENTRE
    physical, _ = spec.to_mission("physical")
    assert physical.stefan_boltzmann == orb.STEFAN_BOLTZMANN
    assert physical.sun.light_distance is None
    assert physical.eclipse is orb.EclipseModel.PENUMBRA


def test_calls_accumulate_and_an_attribute_equals_its_argument(tmp_path: Path) -> None:
    spec = case(
        tmp_path,
        ", alt_p = 6.0e5, alt_a = 9.0e5, incln = 30.0",
        after="DEFINE_MISSION(radiative_case = A, incln = 45.0);\nA.ORBIT.ALT_P = 6.5e5;\n"
        "REAL p = 0.0;\np = A.ORBIT.ALT_P;\n",
    )
    assert spec.mission is not None
    mission, _ = spec.mission.to_mission()
    assert isinstance(mission.orbit, orb.Keplerian)
    assert mission.orbit.perigee_altitude == 6.5e5
    assert mission.orbit.apogee_altitude == 9.0e5
    assert mission.orbit.inclination == 45.0


def test_an_attribute_read_gives_the_mission_value(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "DEFINE_MISSION(radiative_case = A, alt_p = 6.0e5);\nREAL p = 0.0;\np = A.ORBIT.ALT_P;\n",
    )
    assert result.session.values.variables["p"] == 6.0e5


def test_an_integer_for_a_real_refuses_the_whole_mission(tmp_path: Path) -> None:
    result = read(tmp_path, "DEFINE_MISSION(radiative_case = A, alt_p = 700000, incln = 20.0);")
    assert result.diagnostics.codes() == {"ERK_INTEGER_FOR_REAL"}
    assert result.session.radiative_case("A").mission is None


def test_positions_by_anomalies_get_the_ends_added_outside_them(tmp_path: Path) -> None:
    spec = case(
        tmp_path,
        ', position_method = "ANOMALIES", orbit_anomalies = v, init_anomaly = 10.0, '
        "final_anomaly = 300.0, eclipse_points = TRUE, eclipse_offset = 2.0",
        before="REAL v[3] = {20.0, 90.0, 270.0};\n",
    )
    assert spec.mission is not None
    mission, positions = spec.mission.to_mission()
    assert positions.anomalies is not None
    assert list(positions.anomalies) == [10.0, 20.0, 90.0, 270.0, 300.0]
    assert positions.eclipse_offset == 2.0
    assert isinstance(mission.orbit, orb.Keplerian)
    assert mission.orbit.anomaly_at_epoch == 10.0


def test_positions_by_time_gap_span_the_kepler_time_of_the_arc(tmp_path: Path) -> None:
    spec = case(
        tmp_path,
        ', alt_p = 5.0e5, alt_a = 4.0e6, position_method = "TIME_GAP", time_gap = 300.0, '
        "init_anomaly = 30.0, final_anomaly = 200.0, init_time = 100.0",
    )
    assert spec.mission is not None
    mission, positions = spec.mission.to_mission()
    assert isinstance(mission.orbit, orb.Keplerian)
    span = float(
        mission.orbit.time_at(mission.planet, 200.0)[0]
        - mission.orbit.time_at(mission.planet, 30.0)[0]
    )
    assert positions.times is not None
    assert positions.times[0] == 100.0
    assert positions.times[-1] == pytest.approx(100.0 + span)
    assert np.allclose(np.diff(positions.times)[:-1], 300.0)
    assert mission.orbit.epoch_time == 100.0
    timeline = positions.timeline(mission)
    assert timeline.anomaly[0] == pytest.approx(30.0)
    assert timeline.anomaly[-1] == pytest.approx(200.0)


def test_a_time_gap_on_an_arc_of_one_point_gives_that_position(tmp_path: Path) -> None:
    spec = case(
        tmp_path,
        ', position_method = "TIME_GAP", time_gap = 300.0, init_anomaly = 30.0, '
        "final_anomaly = 30.0, init_time = 100.0",
    ).mission
    assert spec is not None
    _, positions = spec.to_mission()
    assert positions.times is not None
    assert list(positions.times) == [100.0]


@pytest.mark.parametrize(
    "arguments",
    [
        "",
        ", time_gap = 0.0",
        ", time_gap = -60.0",
        ", time_gap = 1.0e-9",
        ", time_gap = 1.0e-320",
        ", time_gap = 60.0, final_anomaly = -90.0",
    ],
)
def test_a_time_gap_that_gives_no_positions_is_reported(tmp_path: Path, arguments: str) -> None:
    result = read(
        tmp_path,
        f'DEFINE_MISSION(radiative_case = A, position_method = "TIME_GAP"{arguments});\n'
        "REAL p = 0.0;\np = A.ORBIT.ORBIT_PERIOD;\n",
    )
    assert "ERK_NO_MISSION" in result.diagnostics.codes()


def test_an_ephemeris_starts_at_the_case_init_time(tmp_path: Path) -> None:
    rows = "0.0, 7.0e6, 0.0, 0.0, 0.0, 7.5e3, 0.0, 60.0, 6.9e6, 4.5e5, 0.0, -4.9e2, 7.4e3, 0.0"
    spec = case(
        tmp_path,
        ', position_method = "POSITION_VELOCITY", ephemeris_data = e',
        before=f"REAL e[2, 7] = {{{rows}}};\n"
        "DEFINE_RADIATIVE_CASE(radiative_case = A, init_time = 40.0);\n",
    )
    assert spec.mission is not None
    mission, positions = spec.mission.to_mission()
    assert isinstance(mission.orbit, orb.Ephemeris)
    assert list(mission.orbit.time) == [40.0, 100.0]
    assert positions.anomalies is None
    assert positions.times is None


def test_pointing_with_general_vectors_and_an_euler_table(tmp_path: Path) -> None:
    spec = case(
        tmp_path,
        ', orientation = "POINTING", primary_vector = [0.0, 0.0, 1.0], '
        'primary_direction = "GENERAL", primary_gen_vector = [0.0, 0.0, 1.0], '
        'second_vector = [1.0, 0.0, 0.0], second_direction = "VELOCITY", init_phi = phi, '
        'euler_order = "psi, phi, omega", init_time = 50.0',
        before="PROPERTY phi;\nREAL t[2, 2] = {0.0, 0.0, 100.0, 90.0};\n"
        'phi = DEFINE_PROPERTY(dependence = "TIME", data = t);\n',
        after="REAL u[2, 2] = {0.0, 5.0, 100.0, 5.0};\n"
        'phi = DEFINE_PROPERTY(dependence = "TIME", data = u);\n',
    )
    assert spec.mission is not None
    mission, _ = spec.mission.to_mission()
    attitude = mission.attitude
    assert isinstance(attitude, orb.Pointing)
    assert attitude.primary == ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    assert attitude.secondary == ((1.0, 0.0, 0.0), "velocity")
    assert attitude.euler is not None
    assert attitude.euler.order == ("psi", "phi", "omega")
    assert attitude.euler.start_time == 50.0
    # the property was copied at the call: its later redefinition does not reach the case
    assert np.asarray(attitude.euler.phi).tolist() == [[0.0, 0.0], [100.0, 90.0]]


@pytest.mark.parametrize(
    ("orientation", "frame"),
    [("PLANET_ORIENTED", "planet"), ("SUN_ORIENTED", "sun"), ("TRUE_SUN_ORIENTED", "true_sun")],
)
def test_local_frames(tmp_path: Path, orientation: str, frame: str) -> None:
    spec = case(tmp_path, f', orientation = "{orientation}", solar_decln = 20.0')
    assert spec.mission is not None
    mission, _ = spec.mission.to_mission()
    assert isinstance(mission.attitude, orb.LocalFrame)
    assert mission.attitude.orientation == frame


def test_the_sun_overrides(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "DEFINE_MISSION(radiative_case = A, solar_const_override = 1361.0, "
        "sun_distance_overide = 1.0e30);",
    )
    assert result.diagnostics.codes() == {"ERK_DEPRECATED_ARGUMENT"}
    spec = result.session.radiative_case("A").mission
    assert spec is not None
    mission, _ = spec.to_mission()
    assert mission.sun.constant == 1361.0
    assert mission.sun.light_distance == 1.0e30


def test_a_finite_sun_ignores_the_distance_its_rays_come_from(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "DEFINE_MISSION(radiative_case = A, sun_size_finite = TRUE, "
        "sun_distance_override = 1.0e8);",
    )
    assert result.diagnostics.codes() == {"ERK_FINITE_SUN"}
    spec = result.session.radiative_case("A").mission
    assert spec is not None
    mission, _ = spec.to_mission()
    assert mission.sun.light_distance == PARITY_LIGHT_DISTANCE


def test_deprecated_spellings_are_read(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'DEFINE_MISSION(radiative_case = A, celestial_body_image = "Earth", '
        "albedo_reflect_coeff = 0.25);",
    )
    assert result.diagnostics.codes() == {"ERK_DEPRECATED_ARGUMENT"}
    spec = result.session.radiative_case("A").mission
    assert spec is not None
    assert spec.value("planet_albedo") == 0.25


@pytest.mark.parametrize(
    ("argument", "code"),
    [
        ('orbit_centre = "SUN"', "ERK_ORBIT_CENTRE"),
        ('celestial_body_positioning = "INTRINSIC"', "ERK_BODY_POSITIONING"),
        ('position_method = "POSITION_ORIENTATION"', "ERK_POSITION_METHOD"),
        ('orientation = "TRANSFER_ORIENTED"', "ERK_ORIENTATION"),
        (
            'orientation = "POINTING", primary_direction = "CELESTIAL_BODY"',
            "ERK_POINTING_DIRECTION",
        ),
        ("spinning_craft = TRUE", "ERK_SPIN"),
        ("rotation_rate = 0.5", "ERK_SPIN"),
        ('planet_temperature_method = "CALCULATED"', "ERK_PLANET_MAP"),
        (
            'planet_albedo_method = "MATRIX", rotate_planet_albedo = TRUE',
            "ERK_ROTATING_MAP",
        ),
        (
            'planet_temperature_method = "MATRIX", rotate_planet_temperature = TRUE',
            "ERK_ROTATING_MAP",
        ),
    ],
)
def test_a_refused_mission_is_named_at_its_line_and_not_built(
    tmp_path: Path, argument: str, code: str
) -> None:
    result = read(tmp_path, f"DEFINE_MISSION(radiative_case = A, {argument});")
    assert result.diagnostics.codes() == {code}
    spec = result.session.radiative_case("A").mission
    assert spec is not None
    with pytest.raises(MissionNotReadError, match=rf"\[{code}\].* at line 3"):
        spec.to_mission()


@pytest.mark.parametrize("what", ["albedo", "temperature"])
@pytest.mark.parametrize("map_first", [True, False])
def test_a_map_and_its_turning_may_come_in_two_calls(
    tmp_path: Path, what: str, map_first: bool
) -> None:
    calls = [f'planet_{what}_method = "MATRIX"', f"rotate_planet_{what} = TRUE"]
    if not map_first:
        calls.reverse()
    source = [f"DEFINE_MISSION(radiative_case = A, {call});" for call in calls]
    assert read(tmp_path, source[0]).diagnostics.codes() == set()
    result = read(tmp_path, "\n".join([*source, "DEFINE_MISSION(radiative_case = A);"]))
    said = [d for d in result.diagnostics.items if d.code == "ERK_ROTATING_MAP"]
    assert len(said) == 1
    assert f"rotate_planet_{what} = True" in said[0].message


def test_a_planet_without_a_map_has_none_to_turn(tmp_path: Path) -> None:
    spec = case(tmp_path, ", rotate_planet_temperature = TRUE, rotate_planet_albedo = TRUE").mission
    assert spec is not None
    mission, positions = spec.to_mission()
    assert (mission.planet.albedo, mission.planet.ir_temperature) == (0.3, 288.0)
    assert len(positions.timeline(mission)) == 7


@pytest.mark.parametrize(
    ("arguments", "named"),
    [
        ("final_anomaly = 540.0", "final_anomaly = 540"),
        ("init_anomaly = 90.0, final_anomaly = 60.0", "final_anomaly = 60"),
        ("init_anomaly = -400.0, final_anomaly = -300.0", "init_anomaly = -400"),
        ("init_anomaly = -90.0", "final_anomaly = 360 is outside the range the source tool gives"),
        ("angle_gap = 400.0", "angle_gap = 400"),
        ("angle_gap = 0.0", "angle_gap = 0"),
        ('position_method = "TIME_GAP", time_gap = 0.0', "time_gap = 0"),
        ("planet_albedo = 1.7", "planet_albedo = 1.7"),
    ],
)
def test_a_value_out_of_its_range_is_named(tmp_path: Path, arguments: str, named: str) -> None:
    result = read(tmp_path, f"DEFINE_MISSION(radiative_case = A, {arguments});")
    (diagnostic,) = result.diagnostics.items
    assert diagnostic.code == "ERK_MISSION_RANGE"
    assert named in diagnostic.message


def test_the_ends_of_the_ranges_are_in_them(tmp_path: Path) -> None:
    case(tmp_path, ", init_anomaly = -90.0, final_anomaly = 270.0, planet_albedo = 1.0")
    case(tmp_path, ", init_anomaly = -359.8, final_anomaly = 0.2")  # -359.8 + 360.0 < 0.2


def test_a_value_after_a_calculate_is_the_one_looked_at(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "DEFINE_MISSION(radiative_case = A, planet_albedo = 0.3);\n"
        'CALCULATE(radiative_case = A, calc_types = "SAF", pos_index = 1);\n'
        "DEFINE_MISSION(radiative_case = A, planet_albedo = 1.7);\n"
        "DEFINE_MISSION(radiative_case = A, planet_albedo = 0.4);\n",
    )
    (said,) = [d for d in result.diagnostics.items if d.code == "ERK_MISSION_RANGE"]
    assert "planet_albedo = 1.7" in said.message


def test_a_position_of_a_case_whose_mission_cannot_be_built(tmp_path: Path) -> None:
    """The file is read to its end, as before the positions were counted."""
    result = read(
        tmp_path,
        'DEFINE_MISSION(radiative_case = A, position_method = "TIME_GAP", time_gap = 0.0);\n'
        'CALCULATE(radiative_case = A, calc_types = "SAF", pos_index = 2);\n',
    )
    assert result.diagnostics.codes() == {"ERK_MISSION_RANGE"}
    assert len(result.session.radiative_case("A").calculations) == 1


def test_a_position_the_case_does_not_have_is_not_calculated(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "DEFINE_MISSION(radiative_case = A, angle_gap = 90.0);\n"
        "INTEGER i = 0;\n"
        "FOR(i = 1; i <= 6; i = i + 1)\n"
        '    CALCULATE(radiative_case = A, calc_types = "SAF", pos_index = i);\n'
        "END_FOR\n",
    )
    assert result.diagnostics.codes() == {"ERK_VALUE_RANGE"}
    done = result.session.radiative_case("A").calculations
    assert [position for request in done for position in request.positions] == [1, 2, 3, 4, 5]


def test_a_finite_sun_is_read_as_a_point(tmp_path: Path) -> None:
    result = read(tmp_path, "DEFINE_MISSION(radiative_case = A, sun_size_finite = TRUE);")
    assert result.diagnostics.codes() == {"ERK_FINITE_SUN"}
    spec = result.session.radiative_case("A").mission
    assert spec is not None
    spec.to_mission()


def test_pointing_vectors_without_an_orientation_are_named(tmp_path: Path) -> None:
    result = read(tmp_path, 'DEFINE_MISSION(radiative_case = A, primary_direction = "NADIR");')
    assert result.diagnostics.codes() == {"ERK_ORIENTATION_DEFAULT"}


@pytest.mark.parametrize(
    "argument",
    ["orbit_anomalies = {0, 90, 180}", "primary_vector = [1, 0, 0]", "alt_p = 7 * 1.0e5"],
)
def test_integers_among_reals_refuse_the_whole_mission(tmp_path: Path, argument: str) -> None:
    result = read(tmp_path, f"DEFINE_MISSION(radiative_case = A, incln = 20.0, {argument});")
    assert result.diagnostics.codes() == {"ERK_INTEGER_FOR_REAL"}
    assert result.session.radiative_case("A").mission is None


def test_a_name_outside_the_list_drops_only_that_argument(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'DEFINE_MISSION(radiative_case = A, planet_name = "Pluto", alt_p = 6.5e5);\n'
        'DEFINE_MISSION(radiative_case = A, celestial_body_image = "Sun");\n',
    )
    assert [d.code for d in result.diagnostics] == ["ERK_OPTION_VALUE", "ERK_DEPRECATED_ARGUMENT"]
    spec = result.session.radiative_case("A").mission
    assert spec is not None
    assert spec.value("alt_p") == 6.5e5
    assert spec.value("planet_name") is None


def _with_geometry_property(tmp_path: Path, definition: str) -> CaseFileRead:
    geometry = tmp_path / "model.erg"
    geometry.write_text(
        "BEGIN_MODEL M\nPROPERTY roll;\nREAL t[2, 2] = {0.0, 0.0, 1000.0, 90.0};\n"
        f"roll = DEFINE_PROPERTY({definition}, data = t);\nEND_MODEL\n",
        encoding="utf-8",
    )
    session, _ = read_erg_session(geometry, on_diagnostic=lambda _: None)
    path = tmp_path / "mission.erk"
    path.write_text(
        "BEGIN_MODEL M\nRADIATIVE_CASE A;\n"
        "DEFINE_MISSION(radiative_case = A, init_omega = roll);\nEND_MODEL\n",
        encoding="utf-8",
    )
    return read_esatan_erk(path, session=session, on_diagnostic=lambda _: None)


@pytest.mark.parametrize(
    ("definition", "time", "expected"),
    [
        ('dependence = "TIME"', 500.0, 45.0),
        ('dependence = "TIME"', 1500.0, 90.0),
        ('dependence = "TIME", interpolation = "step-wise"', 500.0, 0.0),
        ('dependence = "TIME_CYCLIC", period = 1000.0', 1500.0, 45.0),
    ],
)
def test_an_angle_follows_a_property_of_the_geometry(
    tmp_path: Path, definition: str, time: float, expected: float
) -> None:
    result = _with_geometry_property(tmp_path, definition)
    assert not result.diagnostics.items
    spec = result.session.radiative_case("A").mission
    assert spec is not None
    mission, _ = spec.to_mission()
    assert isinstance(mission.attitude, orb.LocalFrame)
    euler = mission.attitude.euler
    assert euler is not None
    assert euler.angles([time])["omega"][0] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("definition", "code"),
    [
        ('dependence = "ANGLE"', "ERK_PROPERTY_DEPENDENCE"),
        ('dependence = "TEMPERATURE"', "ERK_PROPERTY_UNDEFINED"),
        ('dependence = "TIME_CYCLIC"', "ERK_PROPERTY_PERIOD"),
    ],
)
def test_a_property_of_the_geometry_that_gives_no_angle_is_named(
    tmp_path: Path, definition: str, code: str
) -> None:
    assert _with_geometry_property(tmp_path, definition).diagnostics.codes() == {code}


@pytest.mark.parametrize(("dependence", "expected"), [("TIME", 10.0), ("TIME_CYCLIC", 0.0)])
def test_only_a_cyclic_table_repeats(tmp_path: Path, dependence: str, expected: float) -> None:
    spec = case(
        tmp_path,
        ', orientation = "PLANET_ORIENTED", init_phi = phi',
        before="PROPERTY phi;\nREAL t[2, 2] = {0.0, 0.0, 3000.0, 10.0};\n"
        f'phi = DEFINE_PROPERTY(dependence = "{dependence}", period = 4000.0, data = t, '
        'interpolation = "step-wise");\n',
    )
    assert spec.mission is not None
    mission, _ = spec.mission.to_mission()
    assert isinstance(mission.attitude, orb.LocalFrame)
    euler = mission.attitude.euler
    assert euler is not None
    assert euler.angles([4500.0])["phi"][0] == pytest.approx(expected)
