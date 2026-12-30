"""load_case: a case's files read in order, the case chosen, one report, strict mode."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.io import esatan
from pycanha.io.coverage import CaseCoverageError
from pycanha.io.esatan.cases import (
    Case,
    CaseMissionError,
    CaseSelectionError,
    load_case,
)
from pycanha.io.esatan.errors import EsatanParseError

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import Diagnostic

_GEOMETRY = """BEGIN_MODEL M
OPTICAL black;
black = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
BULK al;
DEFINE_BULK (bulk = al, density = 2700.0, sp_heat = 900.0, type = "Isotropic", cond = 160.0);
GEOMETRY P;
P = SHELL_RECTANGLE(point1 = [0.0, 0.0, 0.0], point2 = [1.0, 0.0, 0.0], point4 = [0.0, 1.0, 0.0],
    nbase1 = 1, nbase2 = 2, opt1 = black, opt2 = black, bulk = al, thick = 1.0e-3,
    nodes1 = 1, nodes2 = 1);
M = P;
END_MODEL
"""

_RADIATIVE = """BEGIN_MODEL M
RADIATIVE_CASE HOT;
DEFINE_RADIATIVE_CASE(radiative_case = HOT, title = "hot");
{extra}END_MODEL
"""

_ANALYSIS = """BEGIN_MODEL M
INTEGER flag = 0;
ANALYSIS_CASE {name};
DEFINE_ANALYSIS_CASE(analysis_case = {name}, analysis_case_type = "Single Radiative Case",
    radiative_case = HOT, error_code = flag{extra});
END_MODEL
"""


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def files(tmp_path: Path, *, radiative: str = "", analysis: str = "") -> tuple[Path, Path]:
    erk = write(tmp_path, "r.erk", _RADIATIVE.format(extra=radiative))
    ere = write(tmp_path, "a.ere", _ANALYSIS.format(name="RUN", extra=analysis))
    return erk, ere


def quiet(_: object) -> None:
    return None


def test_a_case_is_read_from_its_files_in_order(tmp_path: Path) -> None:
    erk, ere = files(tmp_path)
    case = load_case(erk, ere, on_diagnostic=quiet)
    assert isinstance(case, Case)
    assert case.name == "RUN"
    assert case.files == (erk, ere)
    assert case.analysis is not None
    assert case.analysis.radiative_cases == ("HOT",)
    assert list(case.radiative_cases) == ["HOT"]
    assert case.radiative_case().title == "hot"
    assert case.thermal_model is None
    assert case.geometry is None
    assert case.report.headline().startswith("Load ESATAN case RUN --")
    assert case.report.serious() == []


def test_the_geometry_comes_first_and_joins_the_report(tmp_path: Path) -> None:
    erg = write(tmp_path, "m.erg", _GEOMETRY)
    erk, ere = files(tmp_path)
    case = load_case(erg, erk, ere, on_diagnostic=quiet)
    assert case.geometry is not None
    assert case.session.model_name == "M"
    assert {entry.row.file_kind for entry in case.report.entries if entry.row} >= {"erk", "ere"}


@pytest.mark.parametrize(
    ("order", "why"),
    [
        (("r.erk", "m.erg"), "read first"),
        (("m.erg", "m.erg"), "read first"),
        (("r.erk", "notes.txt"), "not a geometry"),
        ((), "needs the case's files"),
    ],
)
def test_the_files_must_be_case_files_in_run_order(
    tmp_path: Path, order: tuple[str, ...], why: str
) -> None:
    write(tmp_path, "m.erg", _GEOMETRY)
    write(tmp_path, "notes.txt", "")
    files(tmp_path)
    with pytest.raises(ValueError, match=why):
        load_case(*(tmp_path / name for name in order), on_diagnostic=quiet)


def test_one_of_several_analysis_cases_must_be_named(tmp_path: Path) -> None:
    erk, ere = files(tmp_path)
    second = write(tmp_path, "b.ere", _ANALYSIS.format(name="OTHER", extra=""))
    with pytest.raises(CaseSelectionError, match="RUN, OTHER"):
        load_case(erk, ere, second, on_diagnostic=quiet)
    case = load_case(erk, ere, second, analysis_case="OTHER", on_diagnostic=quiet)
    assert case.name == "OTHER"
    with pytest.raises(CaseSelectionError, match="no analysis case MISSING"):
        load_case(erk, ere, analysis_case="MISSING", on_diagnostic=quiet)


def test_a_file_set_without_an_analysis_case_gives_its_radiative_case(tmp_path: Path) -> None:
    erk = write(tmp_path, "r.erk", _RADIATIVE.format(extra="RADIATIVE_CASE COLD;\n"))
    with pytest.raises(CaseSelectionError, match="HOT, COLD"):
        load_case(erk, on_diagnostic=quiet)
    case = load_case(erk, radiative_case="COLD", on_diagnostic=quiet)
    assert (case.name, case.analysis, list(case.radiative_cases)) == ("COLD", None, ["COLD"])
    with pytest.raises(CaseSelectionError, match="no radiative case WARM"):
        load_case(erk, radiative_case="WARM", on_diagnostic=quiet)


def test_strict_lists_every_construct_that_may_change_the_results(tmp_path: Path) -> None:
    erk, ere = files(
        tmp_path,
        radiative='DEFINE_ACCURACY(radiative_case = HOT, control_method = "RAY_DENSITY");\n',
        analysis=', solver = "SINDA-G"',
    )
    with pytest.raises(CaseCoverageError) as raised:
        load_case(erk, ere, strict=True, on_diagnostic=quiet)
    constructs = {entry.construct for entry in raised.value.entries}
    assert constructs == {
        'DEFINE_ACCURACY(control_method="RAY_DENSITY")',
        'DEFINE_ANALYSIS_CASE(solver="SINDA-G")',
    }
    case = load_case(
        erk, ere, strict=True, allow={"ERK_ACCURACY_METHOD", "ERE_SOLVER"}, on_diagnostic=quiet
    )
    assert len(case.report.serious()) == 2
    assert case.report.serious(allow={"ERK_ACCURACY_METHOD", "ERE_SOLVER"}) == []


def test_a_call_refused_whole_fails_a_strict_load(tmp_path: Path) -> None:
    erk, ere = files(tmp_path)
    assert "error" not in load_case(erk, ere, on_diagnostic=quiet).report.headline()
    refused = write(
        tmp_path,
        "g.ere",
        "BEGIN_MODEL M\nGENERATE_ANALYSIS_FILE(analysis_case = RUN, area_mf = 3);\nEND_MODEL\n",
    )
    case = load_case(erk, ere, refused, on_diagnostic=quiet)
    assert case.report.headline().endswith("1 with errors")
    assert case.analysis is not None
    assert case.analysis.generation is None
    with pytest.raises(CaseCoverageError, match="INTEGER given for a REAL"):
        load_case(erk, ere, refused, strict=True, on_diagnostic=quiet)


def test_a_syntax_error_raises_whatever_strict_says(tmp_path: Path) -> None:
    erk, _ = files(tmp_path)
    broken = write(tmp_path, "x.ere", "BEGIN_MODEL M\nANALYSIS_CASE ;\nEND_MODEL\n")
    with pytest.raises(EsatanParseError):
        load_case(erk, broken, on_diagnostic=quiet)


def test_a_radiative_case_without_a_mission_says_so(tmp_path: Path) -> None:
    erk, ere = files(tmp_path)
    case = load_case(erk, ere, on_diagnostic=quiet)
    with pytest.raises(CaseMissionError, match="HOT has no mission"):
        case.mission()


def test_a_radiative_case_gives_its_mission_and_positions(tmp_path: Path) -> None:
    erk, ere = files(
        tmp_path,
        radiative="DEFINE_MISSION(radiative_case = HOT, alt_p = 7.0e5, alt_a = 7.0e5, "
        'position_method = "ANGLE", angle_gap = 90.0);\n',
    )
    case = load_case(erk, ere, on_diagnostic=quiet)
    mission = case.mission()
    assert mission is not None
    timeline = case.timeline()
    assert len(timeline) == 5
    assert case.report.serious() == []


def aged_geometry(folder: Path) -> Path:
    """The geometry, its black paint with a row for the property environment AGED."""
    return write(
        folder,
        "m.erg",
        _GEOMETRY.replace(
            "black = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];",
            "black = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];\n"
            "black[AGED] = [0.6, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0];",
        ),
    )


def test_a_case_without_a_property_environment_uses_the_default_rows(tmp_path: Path) -> None:
    # Two radiative cases of one analysis, HOT aged and COLD not: one geometry
    # cannot hold both, so it keeps the default rows and the report says so.
    erg = aged_geometry(tmp_path)
    mission = 'mission_type = "ENCLOSURE"'
    erk = write(
        tmp_path,
        "two.erk",
        "BEGIN_MODEL M\nRADIATIVE_CASE HOT;\nRADIATIVE_CASE COLD;\n"
        f'DEFINE_RADIATIVE_CASE(radiative_case = HOT, {mission}, prop_env = "AGED");\n'
        f"DEFINE_RADIATIVE_CASE(radiative_case = COLD, {mission});\nEND_MODEL\n",
    )
    ere = write(
        tmp_path,
        "two.ere",
        "BEGIN_MODEL M\nANALYSIS_CASE AC;\nDEFINE_ANALYSIS_CASE(analysis_case = AC, "
        'analysis_case_type = "Multiple Radiative Cases", radiative_cases = {HOT, COLD});\n'
        "END_MODEL\n",
    )
    heard: list[Diagnostic] = []
    case = load_case(erg, erk, ere, on_diagnostic=heard.append)
    codes = [d.code for d in heard if d.code.startswith("ERE_PROP_ENV")]
    assert codes == ["ERE_PROP_ENV_NOT_APPLIED"]
    assert case.session.opticals["black"].th_optical_properties[0] == pytest.approx(1.0)


@pytest.mark.parametrize("definition", ["DEFINE_MISSION", "DEFINE_RADIATIVE_CASE"])
def test_results_keep_the_property_environment_they_were_made_with(
    tmp_path: Path, definition: str
) -> None:
    erg = aged_geometry(tmp_path)
    calculate = 'CALCULATE(radiative_case = HOT, calc_types = "REF", pos_index = 1);\n'
    aged = f'{definition}(radiative_case = HOT, prop_env = "AGED");\n'
    mission = "DEFINE_MISSION(radiative_case = HOT, angle_gap = 90.0);\n"
    for text, emissivity, code in (
        (calculate + aged, 1.0, "ERE_PROP_ENV_NOT_APPLIED"),
        (aged + calculate, 0.6, "ERE_PROP_ENV_APPLIED"),
    ):
        erk, ere = files(tmp_path, radiative=mission + text)
        heard: list[Diagnostic] = []
        case = load_case(erg, erk, ere, on_diagnostic=heard.append)
        black = case.session.opticals["black"]
        assert black.th_optical_properties[0] == pytest.approx(emissivity)
        assert [d.code for d in heard if d.code.startswith("ERE_PROP_ENV")] == [code]


def test_the_radiative_case_property_environment_is_applied_to_the_geometry(
    tmp_path: Path,
) -> None:
    erg = aged_geometry(tmp_path)
    heard: list[Diagnostic] = []
    erk, ere = files(
        tmp_path, radiative='DEFINE_RADIATIVE_CASE(radiative_case = HOT, prop_env = "AGED");\n'
    )
    case = load_case(erg, erk, ere, on_diagnostic=heard.append)
    assert [d.code for d in heard if d.code.startswith("ERE_PROP_ENV")] == ["ERE_PROP_ENV_APPLIED"]
    missing, _ = files(
        tmp_path, radiative='DEFINE_RADIATIVE_CASE(radiative_case = HOT, prop_env = "NEW");\n'
    )
    heard.clear()
    case = load_case(erg, missing, ere, on_diagnostic=heard.append)
    assert "ERE_PROP_ENV_NOT_APPLIED" in {d.code for d in heard}
    assert case.report.serious()


def test_products_are_checked(tmp_path: Path) -> None:
    erk, ere = files(tmp_path)
    with pytest.raises(NotImplementedError, match="not available yet"):
        load_case(erk, ere, products="pycanha", on_diagnostic=quiet)
    with pytest.raises(ValueError, match="products"):
        load_case(erk, ere, products="all", on_diagnostic=quiet)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="parity"):
        load_case(erk, ere, parity="exact", on_diagnostic=quiet)  # type: ignore[arg-type]


def test_the_readers_are_reached_from_the_esatan_package() -> None:
    assert esatan.load_case is load_case
    assert esatan.Case is Case
    with pytest.raises(AttributeError):
        _ = esatan.no_such_reader
