"""What a case's orbit answers in the file, a mission changed after CALCULATE, bound values."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from pycanha.io.esatan.cases import read_erg_session, read_esatan_erk
from pycanha.io.esatan.cases.mission import PARITY_STEFAN_BOLTZMANN

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.cases import CaseFileRead, WorkbenchSession

#: A circular equatorial orbit with the Sun in its plane: an eclipse every orbit.
_MISSION = (
    "DEFINE_MISSION(radiative_case = A, alt_p = 7.0e5, alt_a = 7.0e5, incln = 0.0, "
    'sun_alpha = 0.0, solar_decln = 0.0, orientation = "PLANET_ORIENTED", '
    'position_method = "ANGLE", angle_gap = 30.0, sun_temperature = 5800.0, '
    "sun_radius = 7.0e8, sun_distance = 1.5e11);\n"
)


def read(
    tmp_path: Path, body: str, *, header: str = "M", session: WorkbenchSession | None = None
) -> CaseFileRead:
    path = tmp_path / "feedback.erk"
    path.write_text(
        f"BEGIN_MODEL {header}\nRADIATIVE_CASE A;\n{body}\nEND_MODEL\n", encoding="utf-8"
    )
    return read_esatan_erk(path, session=session, on_diagnostic=lambda _: None)


def test_the_position_loop_runs_once_per_position(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        _MISSION + "INTEGER n = 0, i = 0;\nn = A.NUM_ORBIT_POSITIONS;\n"
        'CALCULATE(radiative_case = A, calc_types = "VF, REF");\n'
        "FOR (i = 1; i <= n; i = i + 1)\n"
        '    CALCULATE(radiative_case = A, calc_types = "SAF, PAF", pos_index = i);\n'
        "END_FOR\n",
    )
    assert not result.diagnostics.items
    assert result.session.values.variables["n"] == 13
    _, loop = result.session.radiative_case("A").calculations
    assert loop.positions == tuple(range(1, 14))


def test_a_case_declared_again_has_the_orbit_of_its_new_mission(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        _MISSION + "INTEGER first = 0, second = 0;\nfirst = A.NUM_ORBIT_POSITIONS;\n"
        "DELETE A;\nRADIATIVE_CASE A;\n"
        + _MISSION.replace("angle_gap = 30.0", "angle_gap = 60.0")
        + "second = A.NUM_ORBIT_POSITIONS;\n",
    )
    assert not result.diagnostics.items
    values = result.session.values.variables
    assert (values["first"], values["second"]) == (13, 7)


def test_period_solar_constant_and_eclipse_anomalies(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        _MISSION + "REAL p = 0.0, s = 0.0, e1 = 0.0, e2 = 0.0;\n"
        "p = A.ORBIT.ORBIT_PERIOD;\ns = A.ORBIT.SOLAR_CONST;\n"
        "e1 = A.ORBIT.ECLIPSE_ENTRY;\ne2 = A.ORBIT.ECLIPSE_EXIT;\n",
    )
    assert not result.diagnostics.items
    values = result.session.values.variables
    mission = result.session.radiative_case("A").mission
    assert mission is not None
    built, _ = mission.to_mission()
    assert values["p"] == pytest.approx(built.period)
    # the solar constant averaged over the positions, with the source tool's sigma
    timeline = mission.to_mission()[1].timeline(built)
    assert values["s"] == pytest.approx(float(np.mean(timeline.solar_constant)), rel=1e-12)
    near = PARITY_STEFAN_BOLTZMANN * 5800.0**4 * (7.0e8 / (1.5e11 - 7.071e6)) ** 2
    far = PARITY_STEFAN_BOLTZMANN * 5800.0**4 * (7.0e8 / (1.5e11 + 7.071e6)) ** 2
    solar = values["s"]
    assert isinstance(solar, float)
    assert far < solar < near
    # the Sun along +X, the orbit from +X: the shadow centred on 180 degrees
    entry, exit_ = values["e1"], values["e2"]
    assert isinstance(entry, float)
    assert isinstance(exit_, float)
    assert 90.0 < entry < 180.0 < exit_ < 270.0
    assert entry + exit_ == pytest.approx(360.0, abs=1e-6)


def test_the_solar_constant_attribute_is_zero_when_overridden(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "DEFINE_MISSION(radiative_case = A, solar_const_override = 1361.0);\n"
        "REAL s = 1.0;\ns = A.ORBIT.SOLAR_CONST;\n",
    )
    assert result.session.values.variables["s"] == 0.0


def test_in_eclipse_answers_from_the_shadow(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        _MISSION + "INTEGER i = 0;\nREAL f[13], e1 = 0.0, e2 = 0.0;\n"
        "e1 = A.ORBIT.ECLIPSE_ENTRY;\ne2 = A.ORBIT.ECLIPSE_EXIT;\n"
        "FOR (i = 1; i <= A.NUM_ORBIT_POSITIONS; i = i + 1)\n"
        "    IF (IN_ECLIPSE(radiative_case = A, pos_index = i)) THEN f[i] = 1.0; END_IF\n"
        "END_FOR\n",
    )
    assert not result.diagnostics.items
    values = result.session.values.variables
    entry, exit_ = values["e1"], values["e2"]
    assert isinstance(entry, float)
    assert isinstance(exit_, float)
    expected = tuple(1.0 if entry < 30.0 * k < exit_ else 0.0 for k in range(13))
    assert values["f"] == expected
    assert 1.0 in expected
    assert 0.0 in expected


def test_the_orbit_lists_are_refused_as_the_source_tool_refuses_them(tmp_path: Path) -> None:
    result = read(tmp_path, _MISSION + "REAL t = 0.0;\nt = A.ORBIT_TIMES[1];\n")
    assert result.diagnostics.codes() == {"ERK_ATTRIBUTE_REFUSED"}


def test_a_mission_changed_after_calculate_keeps_the_earlier_results(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        _MISSION + "INTEGER i = 0;\n"
        'CALCULATE(radiative_case = A, calc_types = "VF, REF");\n'
        "FOR (i = 1; i <= 13; i = i + 1)\n"
        "    IF (i == 5) THEN\n"
        '        A.ORBIT.PRIMARY_DIRECTION = "ZENITH";\n'
        "    END_IF\n"
        '    CALCULATE(radiative_case = A, calc_types = "SAF", pos_index = i);\n'
        "END_FOR\n",
    )
    assert [d.code for d in result.diagnostics] == [
        "ERK_MISSION_CHANGED_AFTER_CALCULATE",
        *(["ERK_CALCULATE_REFUSED"] * 9),
    ]
    spec = result.session.radiative_case("A")
    assert spec.calculations[-1].positions == (1, 2, 3, 4)
    assert spec.mission is not None
    assert "primary_direction" not in {
        name for name, given in spec.mission.attributes.items() if not given.defaulted
    }


def test_bound_values_follow_the_geometry_and_refuse_the_case_file(tmp_path: Path) -> None:
    geometry = tmp_path / "m.erg"
    geometry.write_text(
        "BEGIN_MODEL M WORKBENCH_V1\nREAL perigee = 5.0e5;\nGEOMETRY P;\n"
        "P = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 1);\nGEOMETRY M;\nM = P;\n"
        "END_MODEL\n",
        encoding="utf-8",
    )
    session, _ = read_erg_session(geometry, on_diagnostic=lambda _: None)
    result = read(
        tmp_path,
        "REAL apogee = 6.0e5;\n"
        "DEFINE_MISSION(radiative_case = A, alt_p = perigee, alt_a = apogee);\n"
        "perigee = 5.5e5;\napogee = 9.0e5;\n",
        header="M WORKBENCH_V1",
        session=session,
    )
    assert [d.code for d in result.diagnostics] == ["ERK_REBOUND", "ERK_BOUND_VARIABLE"]
    mission = result.session.radiative_case("A").mission
    assert mission is not None
    assert (mission.value("alt_p"), mission.value("alt_a")) == (5.5e5, 6.0e5)
    assert result.session.values.variables["apogee"] == 6.0e5


def test_without_the_header_values_are_taken_at_the_call(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "REAL apogee = 6.0e5;\nDEFINE_MISSION(radiative_case = A, alt_a = apogee);\n"
        "apogee = 9.0e5;\n",
    )
    assert not result.diagnostics.items
    mission = result.session.radiative_case("A").mission
    assert mission is not None
    assert mission.value("alt_a") == 6.0e5
