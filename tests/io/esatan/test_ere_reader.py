"""Reading analysis-case files: cases as attribute stores, their files, recorded actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.io.coverage import CoverageReport, CoverageTable
from pycanha.io.esatan.cases import WorkbenchSession, read_esatan_ere, read_esatan_erk
from pycanha.io.esatan.cases.ere_coverage import ere_rows
from pycanha.io.esatan.cases.erk_coverage import erk_rows
from pycanha.io.esatan.errors import EsatanParseError

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.cases import CaseFileRead

RADIATIVE = "RADIATIVE_CASE HOT;\nRADIATIVE_CASE COLD;\nRADIATIVE_CASE ARC;\n"


def session_with_cases(tmp_path: Path) -> WorkbenchSession:
    path = tmp_path / "cases.erk"
    path.write_text(f"BEGIN_MODEL M\n{RADIATIVE}END_MODEL\n", encoding="utf-8")
    return read_esatan_erk(path, on_diagnostic=lambda _: None).session


def read(
    tmp_path: Path,
    body: str,
    *,
    session: WorkbenchSession | None = None,
    name: str = "cases.ere",
    strict: bool = False,
    relocate: bool = False,
) -> CaseFileRead:
    path = tmp_path / name
    path.write_text(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n", encoding="utf-8")
    if session is None:
        session = session_with_cases(tmp_path)
    return read_esatan_ere(
        path,
        session=session,
        strict=strict,
        on_diagnostic=lambda _: None,
        relocate_includes=relocate,
    )


def test_a_case_starts_from_the_defaults_and_calls_accumulate(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\nINTEGER flag = 3;\n"
        'DEFINE_ANALYSIS_CASE(analysis_case = A, analysis_case_type = "Single Radiative Case", '
        'radiative_case = HOT, title = "first", error_code = flag);\n'
        'DEFINE_ANALYSIS_CASE(analysis_case = A, description = "later");\n',
    )
    assert not result.diagnostics.items
    spec = result.session.analysis_case("A")
    assert (spec.title, spec.description, spec.solver) == ("first", "later", "ESATAN")
    assert spec.case_type == "Single Radiative Case"
    assert spec.case_type_given
    assert spec.radiative_cases == ("HOT",)
    assert spec.files.initial_condition_time == 0.0
    assert spec.attributes["SOLVER"].defaulted
    assert spec.attributes["TITLE"].line == 4
    assert result.session.values.variables["flag"] == 0


def test_an_attribute_set_on_its_own_equals_the_procedure_argument(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\nANALYSIS_CASE B;\n"
        'DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = COLD, title = "t", '
        'analysis_file = "a.d", user_files = {"x.inc", "y.inc"});\n'
        'B.RAD_CASE = COLD;\nB.TITLE = "t";\nB.ANALYSIS_FILE = "a.d";\n'
        'B.USER_FILES = {"x.inc", "y.inc"};\n'
        "STRING t;\nt = B.TITLE;\n",
    )
    codes = result.diagnostics.codes()
    assert codes <= {"ERE_CASE_TYPE_DERIVED", "ERE_FILE_NOT_FOUND"}
    a, b = result.session.analysis_case("A"), result.session.analysis_case("B")
    for key in ("TITLE", "RADIATIVE_CASE", "ANALYSIS_FILE", "USER_FILES"):
        assert a.attributes[key].value == b.attributes[key].value
    assert b.radiative_cases == ("COLD",)
    assert result.session.values.variables["t"] == "t"


def test_the_type_follows_from_the_arguments_when_not_given(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\nANALYSIS_CASE N;\n"
        "DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT);\n"
        'DEFINE_ANALYSIS_CASE(analysis_case = N, title = "conduction only");\n',
    )
    assert [d.code for d in result.diagnostics.items] == ["ERE_CASE_TYPE_DERIVED"]
    a = result.session.analysis_case("A")
    assert (a.case_type, a.case_type_given) == ("Single Radiative Case", False)
    n = result.session.analysis_case("N")
    assert (n.case_type, n.radiative_cases) == ("No Radiative Case", ())


def test_chained_and_multiple_cases_are_recorded_and_their_products_refused(
    tmp_path: Path,
) -> None:
    result = read(
        tmp_path,
        "ANALYSIS_CASE C;\nANALYSIS_CASE U;\n"
        "DEFINE_ANALYSIS_CASE(analysis_case = C, radiative_cases = {HOT, ARC, COLD}, "
        "cycles = {1, 3, 1}, end_point_results = {TRUE, FALSE});\n"
        'DEFINE_ANALYSIS_CASE(analysis_case = U, analysis_case_type = "Multiple Radiative Cases", '
        "radiative_cases = {HOT, COLD});\n",
    )
    codes = [d.code for d in result.diagnostics.items]
    assert codes == ["ERE_CASE_TYPE_DERIVED", "ERE_CASE_TYPE", "ERE_CASE_TYPE"]
    chained = result.session.analysis_case("C")
    assert chained.case_type == "Chained Radiative Cases"
    assert chained.radiative_cases == ("HOT", "ARC", "COLD")
    assert chained.cycles == (1, 3, 1)
    assert chained.end_point_results == (True, False)
    assert result.session.analysis_case("U").radiative_cases == ("HOT", "COLD")


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ('solver = "SINDA-G", radiative_case = HOT', "ERE_SOLVER"),
        ('thermal_model = "tm", radiative_case = HOT', "ERE_THERMAL_MODEL"),
        (
            'analysis_case_type = "Wavelength Dependent", radiative_cases = {HOT, COLD}, '
            "wavebandArray = {0.3, 0.5, 0.7}",
            "ERE_CASE_TYPE",
        ),
        ('analysis_case_type = "Single Radiative Case"', "ERE_CASE_TYPE_ARGUMENTS"),
    ],
)
def test_what_cannot_be_made_is_named(tmp_path: Path, arguments: str, code: str) -> None:
    result = read(
        tmp_path, f"ANALYSIS_CASE A;\nDEFINE_ANALYSIS_CASE(analysis_case = A, {arguments});\n"
    )
    assert code in result.diagnostics.codes()


def test_the_wavelength_limits_are_kept(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\nREAL band[3] = {0.3, 0.5, 0.7};\n"
        "DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_cases = {HOT, COLD}, "
        "wavebandArray = band);\n",
    )
    spec = result.session.analysis_case("A")
    assert spec.case_type == "Wavelength Dependent"
    assert spec.waveband_limits == (0.3, 0.5, 0.7)


def test_a_radiative_case_must_be_declared(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\nDEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = WARM);\n",
    )
    assert "ERE_UNKNOWN_SYMBOL" in result.diagnostics.codes()
    assert result.session.analysis_case("A").radiative_cases == ()


def test_the_status_guard_runs_what_it_guards(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "DELETE A;\nANALYSIS_CASE A;\nINTEGER flag = 0;\n"
        "DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT, error_code = flag);\n"
        "IF (flag == 0) THEN\n"
        '    RUN_ANALYSIS(analysis_case = A, options = "preprocess, solve");\n'
        "END_IF\n"
        "DELETE flag;\n",
    )
    assert result.diagnostics.codes() == {"ERE_DELETE_UNKNOWN", "ERE_CASE_TYPE_DERIVED"}
    (run,) = result.session.analysis_case("A").actions
    assert run.procedure == "RUN_ANALYSIS"
    assert run.arguments["options"] == "PreProcess,Solve"
    assert run.version == result.session.analysis_cases["A"].version
    assert "flag" not in result.session.values


def test_a_later_file_records_its_run_on_the_case_defined_before(tmp_path: Path) -> None:
    first = read(
        tmp_path,
        "ANALYSIS_CASE A;\nDEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT);\n",
    )
    second = read(
        tmp_path,
        'RUN_ANALYSIS(analysis_case = A, options = "Solve");\nRUN_ANALYSIS(analysis_case = A);\n',
        session=first.session,
        name="run.ere",
    )
    assert not second.diagnostics.items
    runs = second.session.analysis_case("A").actions
    assert [run.arguments.get("options") for run in runs] == ["Solve", None]


def test_a_run_option_outside_the_list_is_refused(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\nDEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT);\n"
        'RUN_ANALYSIS(analysis_case = A, options = "Solve,Twice");\n',
    )
    assert "ERE_RUN_OPTION" in result.diagnostics.codes()
    assert not result.session.analysis_case("A").actions


def test_file_operations_are_recorded_not_done(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\nDEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT);\n"
        'COPY_FILE(source = "a.txt", destination = "b.txt");\nDELETE_FILE(file = "a.txt");\n'
        "GENERATE_TEMPLATE(analysis_case = A, maxmin = TRUE);\nCALCULATE_CONDUCTORS();\n",
    )
    assert (tmp_path / "a.txt").exists()
    assert not (tmp_path / "b.txt").exists()
    assert [action.procedure for action in result.session.actions] == [
        "COPY_FILE",
        "DELETE_FILE",
        "CALCULATE_CONDUCTORS",
    ]
    actions = result.session.analysis_case("A").actions
    assert [action.procedure for action in actions] == ["GENERATE_TEMPLATE"]
    assert actions[0].arguments == {"maxmin": True}
    assert "ERE_FILE_ACTION_NOT_DONE" in result.diagnostics.codes()


def test_relative_files_are_found_in_the_working_directory_only(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "case.tpl").write_text("$MODEL M\n", encoding="utf-8")
    (work / "global.dat").write_text("", encoding="utf-8")
    (tmp_path / "missing.inc").write_text("", encoding="utf-8")
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\n"
        "DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT, "
        f'working_directory = "{work}", template_file = "case.tpl", analysis_file = "A.d", '
        'global_file = "global.dat", user_files = {"missing.inc"}, '
        'initial_condition_file = "start.TMD");\n',
    )
    files = result.session.analysis_case("A").files
    assert files.working_directory is not None
    assert files.working_directory.exists
    assert files.template is not None
    assert files.template.path == work / "case.tpl"
    assert files.global_file is not None
    assert files.global_file.path == work / "global.dat"
    assert files.analysis is not None
    assert files.analysis.path == work / "A.d"
    assert not files.analysis.exists
    missing = [item.written for item in files.missing_inputs()]
    assert missing == ["missing.inc", "start.TMD"]
    codes = [d.code for d in result.diagnostics.items]
    assert codes.count("ERE_FILE_NOT_FOUND") == 2
    assert "ERE_RELATIVE_PATH" in codes
    assert all(d.line == 3 for d in result.diagnostics.items if d.code == "ERE_FILE_NOT_FOUND")


def test_a_case_without_a_working_directory_leaves_it_to_the_source_tool(tmp_path: Path) -> None:
    (tmp_path / "next.tpl").write_text("$MODEL M\n", encoding="utf-8")
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\nDEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT, "
        'template_file = "next.tpl");\n',
    )
    files = result.session.analysis_case("A").files
    assert files.working_directory is None
    assert files.template is not None
    assert (files.template.path, files.template.exists) == (None, False)
    (missing,) = [d for d in result.diagnostics.items if d.code == "ERE_FILE_NOT_FOUND"]
    assert "own working folder" in missing.message


def test_moved_files_are_found_under_the_case_file_when_asked(tmp_path: Path) -> None:
    model = tmp_path / "model"
    (model / "Analyses" / "Hot").mkdir(parents=True)
    (model / "Analyses" / "Hot" / "hot.tpl").write_text("$MODEL M\n", encoding="utf-8")
    old = "D:\\elsewhere\\model\\Analyses\\Hot"
    body = (
        "ANALYSIS_CASE A;\n"
        "DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT, "
        f'working_directory = "{old}", template_file = "{old}\\hot.tpl", analysis_file = "A.d");\n'
    )
    session = session_with_cases(tmp_path)
    stay = read(model / "Analyses" / "Hot", body, session=session)
    assert stay.session.analysis_case("A").files.missing_inputs()
    assert "ERE_FILE_NOT_FOUND" in stay.diagnostics.codes()
    moved = read(model / "Analyses" / "Hot", body, session=session, relocate=True)
    files = moved.session.analysis_case("A").files
    assert not files.missing_inputs()
    assert files.template is not None
    assert files.template.relocated
    assert files.template.path == model / "Analyses" / "Hot" / "hot.tpl"
    assert files.working_directory is not None
    assert files.working_directory.path == model / "Analyses" / "Hot"
    assert files.analysis is not None
    assert files.analysis.path == model / "Analyses" / "Hot" / "A.d"
    assert "ERE_FILE_RELOCATED" in moved.diagnostics.codes()

    # A file elsewhere that only generates leaves them where they are.
    runs = tmp_path / "runs"
    runs.mkdir()
    later = read(runs, "GENERATE_ANALYSIS_FILE(analysis_case = A);\n", session=session)
    assert "ERE_FILE_NOT_FOUND" not in later.diagnostics.codes()
    assert later.session.analysis_case("A").files is files


def test_legacy_and_fluid_procedures_are_named(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "ANALYSIS_CASE A;\nDEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT);\n"
        "UNSET_HF_MULTIPLIERS(analysis_case = A);\n"
        'RUN_ESATAN(x = 1);\nPRESSURE(reference = "p", value = 1.0);\n',
    )
    codes = [d.code for d in result.diagnostics.items]
    assert "ERE_LEGACY_PROCEDURE" in codes
    assert "ERE_FLUID_CONDITION" in codes


def test_strict_raises_at_the_first_refusal(tmp_path: Path) -> None:
    with pytest.raises(EsatanParseError, match="ERE_SOLVER"):
        read(
            tmp_path,
            "ANALYSIS_CASE A;\n"
            'DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = HOT, solver = "SINDA-G");\n',
            strict=True,
        )


def test_a_report_joins_the_radiative_and_the_analysis_reads(tmp_path: Path) -> None:
    session = session_with_cases(tmp_path)
    erk = tmp_path / "more.erk"
    erk.write_text("BEGIN_MODEL M\nRADIATIVE_CASE R;\nEND_MODEL\n", encoding="utf-8")
    first = read_esatan_erk(erk, session=session, on_diagnostic=lambda _: None)
    second = read(
        tmp_path,
        "ANALYSIS_CASE A;\n"
        'DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = R, solver = "SINDA-G");\n',
        session=session,
    )
    report = CoverageReport(CoverageTable([*erk_rows(), *ere_rows()]), name="A")
    report.add(first.diagnostics.items, first.tally, file_kind="erk")
    report.add(second.diagnostics.items, second.tally, file_kind="ere")
    assert report.headline().startswith("Load ESATAN case A --")
    serious = report.serious()
    assert [entry.construct for entry in serious] == ['DEFINE_ANALYSIS_CASE(solver="SINDA-G")']
    assert report.serious(allow={"ERE_SOLVER"}) == []
