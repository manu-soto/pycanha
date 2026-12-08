"""Cavities by element list, the faces a case traces, and the property environment chosen afresh."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.io.esatan.cases import face_selection, read_erg_session, read_esatan_erk

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.cases import WorkbenchSession

_GEOMETRY = """BEGIN_MODEL M
OPTICAL paint;
paint = [0.1, 0.1, 0.8, 0.2, 0.2, 0.6, 0.0, 0.0];
paint[EOL] = [0.3, 0.3, 0.4, 0.4, 0.4, 0.2, 0.0, 0.0];
GEOMETRY P, Q, R;
P = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 1, opt1 = paint, opt2 = paint);
Q = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 10, opt1 = paint, opt2 = paint);
R = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 20, opt1 = paint, opt2 = paint);
GEOMETRY M;
M = P + Q + R;
END_MODEL
"""


def session_with_cases(tmp_path: Path, cases: str) -> tuple[WorkbenchSession, set[str]]:
    geometry = tmp_path / "m.erg"
    geometry.write_text(_GEOMETRY, encoding="utf-8")
    session, _ = read_erg_session(geometry, on_diagnostic=lambda _: None)
    path = tmp_path / "cases.erk"
    path.write_text(f"BEGIN_MODEL M\n{cases}\nEND_MODEL\n", encoding="utf-8")
    read = read_esatan_erk(path, session=session, on_diagnostic=lambda _: None)
    return read.session, read.diagnostics.codes()


_CAVITIES = """CAVITY C1;
CAVITY C2;
DEFINE_CAVITY(cavity = C1, description = "first", element_list = {"P", "Q:side1"});
DEFINE_CAVITY(cavity = C2, element_list = {"R"});
RADIATIVE_CASE A;
RADIATIVE_CASE B;
RADIATIVE_CASE N;
RADIATIVE_CASE W;
DEFINE_RADIATIVE_CASE(radiative_case = A, geometry = "Single Cavity", cavity = C1);
DEFINE_RADIATIVE_CASE(radiative_case = B, geometry = "Multiple Cavities", cavities = {C1, C2});
DEFINE_RADIATIVE_CASE(radiative_case = N, geometry = "Not in Cavity", environment = FALSE);
"""


def test_a_cavity_keeps_its_elements(tmp_path: Path) -> None:
    session, codes = session_with_cases(tmp_path, _CAVITIES)
    assert not codes
    cavity = session.cavities["C1"]
    assert cavity.elements == ("P", "Q:side1")
    assert cavity.description == "first"


@pytest.mark.parametrize(
    ("case", "include", "exclude"),
    [
        ("A", ("P", "Q:side1"), ()),
        ("B", ("P", "Q:side1", "R"), ()),
        ("N", None, ("P", "Q:side1", "R")),
        ("W", None, ()),
    ],
)
def test_the_faces_a_case_traces(
    tmp_path: Path, case: str, include: tuple[str, ...] | None, exclude: tuple[str, ...]
) -> None:
    session, _ = session_with_cases(tmp_path, _CAVITIES)
    selection = face_selection(session, session.radiative_case(case))
    assert selection.include == include
    assert selection.exclude == exclude
    assert selection.whole is (case == "W")
    assert session.radiative_case("N").environment is False


def test_an_element_the_geometry_does_not_hold_is_named(tmp_path: Path) -> None:
    session, codes = session_with_cases(
        tmp_path, 'CAVITY C;\nDEFINE_CAVITY(cavity = C, element_list = {"P", "Z:face1"});\n'
    )
    assert codes == {"ERK_CAVITY_ELEMENT"}
    assert session.cavities["C"].elements == ("P",)


@pytest.mark.parametrize("how", ['from = "P:face1"', "external = TRUE"])
def test_a_cavity_found_by_rays_is_refused(tmp_path: Path, how: str) -> None:
    session, codes = session_with_cases(tmp_path, f"CAVITY C;\nDEFINE_CAVITY(cavity = C, {how});\n")
    assert codes == {"ERK_CAVITY_BY_RAYS"}
    assert "C" not in session.cavities


def test_a_cavity_with_no_element_list_is_named(tmp_path: Path) -> None:
    session, codes = session_with_cases(
        tmp_path, 'CAVITY C;\nDEFINE_CAVITY(cavity = C, description = "none", external = FALSE);\n'
    )
    assert codes == {"ERK_CAVITY_EMPTY"}
    assert session.cavities["C"].elements == ()


def test_a_case_selects_another_property_environment_without_a_second_read(
    tmp_path: Path,
) -> None:
    session, _ = session_with_cases(tmp_path, "")
    material = session.opticals["paint"]
    default = list(material.th_optical_properties)  # type: ignore[attr-defined]
    assert session.select_property_environment("EOL") == ("paint",)
    chosen = list(material.th_optical_properties)  # type: ignore[attr-defined]
    assert chosen != default
    assert chosen == list(session.optical_rows["paint"]["eol"])
    assert session.select_property_environment("") == ()
    assert list(material.th_optical_properties) == default  # type: ignore[attr-defined]
