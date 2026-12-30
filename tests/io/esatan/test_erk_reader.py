"""Reading radiative-case files: cases as attribute stores, properties, calculations, refusals."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.io.coverage import CoverageReport, Effect
from pycanha.io.esatan.cases import read_erg_session, read_esatan_erk
from pycanha.io.esatan.cases.erk_coverage import erk_table
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan.lang.signatures import Matrix

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.cases import CaseFileRead, WorkbenchSession


def read(
    tmp_path: Path,
    body: str,
    *,
    header: str = "M",
    session: WorkbenchSession | None = None,
    strict: bool = False,
) -> CaseFileRead:
    path = tmp_path / "cases.erk"
    path.write_text(f"BEGIN_MODEL {header}\n{body}\nEND_MODEL\n", encoding="utf-8")
    return read_esatan_erk(path, session=session, strict=strict, on_diagnostic=lambda _: None)


def test_a_case_starts_from_the_defaults_and_procedures_accumulate(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\n"
        'DEFINE_RADIATIVE_CASE(radiative_case = A, title = "first");\n'
        "DEFINE_ACCURACY(radiative_case = A, coupling_min_rays_normal = 2500, extinct = 1.0e-5);\n"
        "DEFINE_ACCURACY(radiative_case = A, seed = 77);\n",
    )
    assert not result.diagnostics.items
    spec = result.session.radiative_case("A")
    assert spec.title == "first"
    assert spec.accuracy.coupling_rays["NORMAL"] == 2500
    assert spec.accuracy.coupling_rays["CRITICAL"] == 100_000
    assert spec.accuracy.seed == 77
    assert spec.accuracy.extinct == 1.0e-5
    assert spec.accuracy.ray_total_cutoff == 0.005
    assert spec.mission_type == "orbital"
    assert spec.environment is True
    assert spec.selection.method == "whole"
    assert spec.attributes["ACCURACY.SEED"].defaulted is False
    assert spec.attributes["ACCURACY.RAY_TOTAL_CUTOFF"].defaulted is True
    assert spec.attributes["TITLE"].line == 3


def test_an_attribute_set_on_its_own_equals_the_procedure_argument(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\nRADIATIVE_CASE B;\n"
        'DEFINE_RADIATIVE_CASE(radiative_case = A, title = "t", init_time = 120.0, '
        'prop_env = "late", description = "d");\n'
        'B.TITLE = "t";\nB.INIT_TIME = 120.0;\nB.PROP_ENV = "late";\nB.DESCRIPTION = "d";\n',
    )
    assert not result.diagnostics.items
    a, b = result.session.radiative_case("A"), result.session.radiative_case("B")
    for key in ("TITLE", "INIT_TIME", "PROP_ENV", "DESCRIPTION"):
        assert a.attributes[key].value == b.attributes[key].value
        assert not b.attributes[key].defaulted
    assert (a.title, a.init_time, a.prop_env) == (b.title, b.init_time, b.prop_env)


def test_an_attribute_set_on_its_own_is_type_checked_as_the_argument(tmp_path: Path) -> None:
    result = read(tmp_path, 'RADIATIVE_CASE A;\nA.INIT_TIME = "soon";\n')
    assert result.diagnostics.codes() == {"ERK_ARGUMENT_TYPE"}
    assert result.session.radiative_case("A").attributes["INIT_TIME"].defaulted


def test_an_attribute_is_read_back(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'RADIATIVE_CASE A;\nA.TITLE = "orbit";\nSTRING t;\nt = A.TITLE;\n'
        "REAL s = 0.0;\ns = A.INIT_TIME + 1.0;\n",
    )
    assert not result.diagnostics.items
    assert result.session.values.variables["t"] == "orbit"
    assert result.session.values.variables["s"] == 1.0


def test_calculations_are_recorded_with_the_version_and_folded_over_positions(
    tmp_path: Path,
) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\nINTEGER err = 7;\nINTEGER i = 0;\n"
        'CALCULATE(radiative_case = A, calc_types = "VF, REF", error_code = err);\n'
        "FOR (i = 1; i <= 3; i = i + 1)\n"
        '    CALCULATE(radiative_case = A, calc_types = "saf, PAF", pos_index = i);\n'
        "END_FOR\n"
        'A.TITLE = "changed";\n'
        'CALCULATE(radiative_case = A, calc_types = "SAF, PAF", pos_index = 4);\n',
    )
    assert not result.diagnostics.items
    first, loop, after = result.session.radiative_case("A").calculations
    assert first.calc_types == ("VF", "REF")
    assert first.positions == (1,)
    assert loop.calc_types == ("SAF", "PAF")
    assert loop.positions == (1, 2, 3)
    assert loop.calls == 3
    assert loop.eclipse_check is True
    assert after.positions == (4,)
    assert after.version > loop.version
    assert result.session.values.variables["err"] == 0


def test_a_property_keeps_its_table_with_its_shape(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "PROPERTY p;\nREAL d[3, 2] = {0.0, 0.0, 10.0, 90.0, 20.0, 45.0};\n"
        'p = DEFINE_PROPERTY(dependence = "TIME", data = d, interpolation = "LINEAR");\n'
        "PROPERTY q;\n"
        'q = DEFINE_PROPERTY(dependence = "TIME_CYCLIC", period = 20.0, data = d, '
        'interpolation = "step-wise");\n',
    )
    assert not result.diagnostics.items
    p, q = result.session.properties["p"], result.session.properties["q"]
    assert p.data == Matrix((3, 2), (0.0, 0.0, 10.0, 90.0, 20.0, 45.0))
    assert p.data.rows()[1] == (10.0, 90.0)
    assert p.interpolation == "linear"
    assert p.period is None
    assert (q.dependence, q.period, q.interpolation) == ("TIME_CYCLIC", 20.0, "step-wise")


@pytest.mark.parametrize(
    ("call", "code"),
    [
        ('p = DEFINE_PROPERTY(dependence = "TIME", data = w);', "ERK_PROPERTY_DATA"),
        ('p = DEFINE_PROPERTY(dependence = "TIME_CYCLIC", data = d);', "ERK_PROPERTY_PERIOD"),
        ('DEFINE_PROPERTY(dependence = "TIME", data = d);', "ERK_PROPERTY_TARGET"),
        ('p = DEFINE_PROPERTY(dependence = "TIME");', "ERK_MISSING_ARGUMENT"),
    ],
)
def test_a_property_that_cannot_be_kept_is_named(tmp_path: Path, call: str, code: str) -> None:
    result = read(
        tmp_path,
        f"PROPERTY p;\nREAL d[2, 2] = {{0.0, 1.0, 2.0, 3.0}};\nREAL w[1, 3] = {{1.0, 2.0, 3.0}};\n"
        f"{call}\n",
    )
    assert result.diagnostics.codes() == {code}
    assert "p" not in result.session.properties


def test_a_case_file_uses_a_matrix_the_geometry_declared(tmp_path: Path) -> None:
    geometry = tmp_path / "m.erg"
    geometry.write_text(
        "BEGIN_MODEL M\nREAL table[2, 2] = {0.0, 5.0, 100.0, 15.0};\nGEOMETRY P;\n"
        "P = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 1);\nGEOMETRY M;\nM = P;\n"
        "END_MODEL\n",
        encoding="utf-8",
    )
    session, _ = read_erg_session(geometry, on_diagnostic=lambda _: None)
    result = read(
        tmp_path,
        'PROPERTY phi;\nphi = DEFINE_PROPERTY(dependence = "TIME", data = table);\n',
        session=session,
    )
    assert not result.diagnostics.items
    assert result.session.properties["phi"].data.rows() == ((0.0, 5.0), (100.0, 15.0))
    assert result.session.files == [str(geometry), str(tmp_path / "cases.erk")]


def test_an_included_table_is_read_in_place(tmp_path: Path) -> None:
    (tmp_path / "table.inc").write_text("REAL d[2, 2] = {0.0, 1.0, 60.0, 2.0};\n", encoding="utf-8")
    include = (tmp_path / "table.inc").as_posix()
    result = read(
        tmp_path,
        f'PROPERTY p;\nINCLUDE "{include}"\np = DEFINE_PROPERTY(dependence = "TIME", data = d);\n',
    )
    assert not result.diagnostics.items
    assert result.session.properties["p"].data.shape == (2, 2)


def test_an_enclosure_case_takes_its_own_flux_ray_defaults(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE E;\nRADIATIVE_CASE G;\n"
        'DEFINE_RADIATIVE_CASE(radiative_case = E, mission_type = "enclosure");\n'
        "DEFINE_RADIATIVE_CASE(radiative_case = G, orbital_modelling = FALSE);\n",
    )
    enclosure = result.session.radiative_case("E")
    assert enclosure.mission_type == "enclosure"
    assert enclosure.accuracy.flux_rays["NORMAL"] == 1_000_000
    assert enclosure.accuracy.coupling_rays["NORMAL"] == 10_000
    assert result.session.radiative_case("G").mission_type == "enclosure"
    assert result.diagnostics.codes() == {"ERK_DEPRECATED_ARGUMENT"}


def test_a_cavity_selection_names_its_cavities(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "CAVITY C1;\nCAVITY C2;\nRADIATIVE_CASE A;\nRADIATIVE_CASE B;\n"
        'DEFINE_RADIATIVE_CASE(radiative_case = A, geometry = "Single Cavity", cavity = C1, '
        "environment = FALSE);\n"
        'DEFINE_RADIATIVE_CASE(radiative_case = B, geometry = "Multiple Cavities");\n',
    )
    a = result.session.radiative_case("A")
    assert (a.selection.method, a.selection.cavities, a.environment) == ("cavities", ("C1",), False)
    assert result.diagnostics.codes() == {"ERK_CAVITY_SELECTION"}


def test_trace_passes_follow_the_criticalities_present(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\nRADIATIVE_CASE B;\n"
        "DEFINE_ACCURACY(radiative_case = A, hf_min_rays_critical = 5000);\n"
        'DEFINE_ACCURACY(radiative_case = B, control_method = "RAY_DENSITY");\n',
    )
    accuracy = result.session.radiative_case("A").accuracy
    assert accuracy.trace_passes("flux", ["critical", "NORMAL"]) == (
        ("NORMAL", 10_000),
        ("CRITICAL", 5000),
    )
    with pytest.raises(ValueError, match="RAY_DENSITY"):
        result.session.radiative_case("B").accuracy.trace_passes("coupling", ["NORMAL"])
    assert result.diagnostics.codes() == {"ERK_ACCURACY_METHOD"}


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ("DIRECTED_EMISSION(radiative_case = A);", "ERK_PROCEDURE_NOT_READ"),
        ("INTEGER n = 0;\nn = A.NUM_ORBIT_POSITIONS;", "ERK_NO_MISSION"),
        (
            "LOGICAL e = FALSE;\ne = IN_ECLIPSE(radiative_case = A, pos_index = 1);",
            "ERK_NO_MISSION",
        ),
        ("A.SAF[1] = 0.0;", "ERK_RESULT_WRITE"),
        ("A.SPIN_AXIS_X = 1.0;", "ERK_ATTRIBUTE_NOT_READ"),
        ("DEFINE_ACCURACY(radiative_case = A, rays = 4);", "ERK_UNKNOWN_ARGUMENT"),
        (
            'DEFINE_RADIATIVE_CASE(radiative_case = A, mission_type = "SURFACE");',
            "ERK_MISSION_TYPE",
        ),
        ("FROBNICATE(radiative_case = A);", "ERK_UNKNOWN_PROCEDURE"),
        ("GEOMETRY S;", "ERK_GEOMETRY_STATEMENT"),
        ("REAL r;\nr = 3;", "ERK_VALUE_TYPE"),
        ("x = 1.0;", "ERK_UNDECLARED"),
        ("DEFINE_RADIATIVE_CASE(radiative_case = A, init_time = -1.0);", "ERK_VALUE_RANGE"),
        (
            'DEFINE_RADIATIVE_CASE(radiative_case = A, mission_type = "ENCLOSURE");\n'
            'CALCULATE(radiative_case = A, calc_types = "REF, SAF");',
            "ERK_ENCLOSURE_CALC_TYPE",
        ),
        ('CALCULATE(radiative_case = A, calc_types = "VF, UV_EAF");', "ERK_CALC_TYPE"),
    ],
)
def test_what_is_not_read_is_named(tmp_path: Path, body: str, code: str) -> None:
    result = read(tmp_path, f"RADIATIVE_CASE A;\n{body}\n")
    assert code in result.diagnostics.codes()
    assert not result.tally.unknown


@pytest.mark.parametrize("mission_type", ["ORBITAL", "SURFACE", "ENCLOSURE"])
def test_only_an_orbital_case_has_a_mission(tmp_path: Path, mission_type: str) -> None:
    # DEFINE_MISSION gives the property environment of any case; it gives no orbit to an enclosure.
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\n"
        f'DEFINE_RADIATIVE_CASE(radiative_case = A, mission_type = "{mission_type}");\n'
        'DEFINE_MISSION(radiative_case = A, prop_env = "AGED", angle_gap = 90.0);\n'
        "REAL gap;\ngap = A.ANGLE_GAP;\n",
    )
    assert result.session.values.variables["gap"] == 90.0
    case = result.session.radiative_case("A")
    assert case.prop_env == "AGED"
    assert (case.mission is not None) == (mission_type == "ORBITAL")


def test_a_header_asking_for_bound_values_is_named(tmp_path: Path) -> None:
    result = read(tmp_path, "RADIATIVE_CASE A;", header="M WORKBENCH_V1")
    assert not result.diagnostics.items
    assert result.tally.counts["WORKBENCH_V1 header"] == 1


def test_a_deleted_case_is_declared_afresh(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'DELETE A;\nRADIATIVE_CASE A;\nA.TITLE = "old";\nDELETE A;\nRADIATIVE_CASE A;\n'
        'A.TITLE = "new";\n',
    )
    assert result.diagnostics.codes() == {"ERK_DELETE_UNKNOWN"}
    assert result.session.radiative_case("A").title == "new"


def test_a_second_declaration_is_refused_and_a_second_definition_merges(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\n"
        'DEFINE_RADIATIVE_CASE(radiative_case = A, title = "one", description = "kept");\n'
        "RADIATIVE_CASE A;\n"
        'DEFINE_RADIATIVE_CASE(radiative_case = A, title = "two");\n'
        "INTEGER n = 1;\nINTEGER n = 2;\n",
    )
    assert [d.code for d in result.diagnostics] == ["ERK_REDECLARED", "ERK_REDECLARED"]
    spec = result.session.radiative_case("A")
    assert (spec.title, spec.description) == ("two", "kept")
    assert result.session.values.variables["n"] == 1


def test_accuracy_attributes_are_set_as_the_source_tool_takes_them(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\nA.SEED = 77;\nA.HF_MIN_RAYS = 500;\nA.RAY_TOTAL_CUTOFF = 0.02;\n"
        "A.COUPLING_MIN_RAYS_CRITICAL = 900;\nA.COUPLING_MIN_RAYS_NORMAL = 5;\n"
        "INTEGER s = 0;\ns = A.SEED;\n",
    )
    assert [d.code for d in result.diagnostics] == ["ERK_ATTRIBUTE_REFUSED"]
    accuracy = result.session.radiative_case("A").accuracy
    assert (accuracy.seed, accuracy.flux_rays["NORMAL"], accuracy.ray_total_cutoff) == (
        77,
        500,
        0.02,
    )
    assert accuracy.coupling_rays["CRITICAL"] == 900
    assert accuracy.coupling_rays["NORMAL"] == 10_000
    assert result.session.values.variables["s"] == 77


def test_an_integer_for_a_real_refuses_the_whole_call(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\n"
        'DEFINE_RADIATIVE_CASE(radiative_case = A, title = "t", init_time = 5);\n',
    )
    assert result.diagnostics.codes() == {"ERK_INTEGER_FOR_REAL"}
    assert result.session.radiative_case("A").title == ""


def test_strict_raises_on_the_first_construct_not_read(tmp_path: Path) -> None:
    with pytest.raises(EsatanParseError, match="ERK_PROCEDURE_NOT_READ"):
        read(tmp_path, "RADIATIVE_CASE A;\nDIRECTED_EMISSION(radiative_case = A);\n", strict=True)


def test_a_read_joins_a_coverage_report(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\nDEFINE_ACCURACY(radiative_case = A, seed = 5);\n"
        "DIRECTED_EMISSION(radiative_case = A);\n",
    )
    report = CoverageReport(erk_table(), name="A")
    report.add(result.diagnostics, result.tally, file_kind="erk")
    constructs = {entry.construct: entry for entry in report.entries}
    assert constructs["DEFINE_ACCURACY(seed)"].count == 1
    assert constructs["RADIATIVE_CASE declaration"].count == 1
    assert constructs["DIRECTED_EMISSION"].codes == ("ERK_PROCEDURE_NOT_READ",)
    assert [entry.construct for entry in report.serious()] == ["DIRECTED_EMISSION"]
    assert report.serious()[0].effect is Effect.RESULTS
    assert report.headline().endswith("1 refused")


def test_an_albedo_flux_needs_its_planet_flux(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "RADIATIVE_CASE A;\n"
        'CALCULATE(radiative_case = A, calc_types = "SAF, ALBEDO_PAF");\n'
        'CALCULATE(radiative_case = A, calc_types = "PDF, ALBEDO_PDF");\n'
        'CALCULATE(radiative_case = A, calc_types = "PAF", pos_index = 2);\n'
        'CALCULATE(radiative_case = A, calc_types = "ALBEDO_PAF", pos_index = 2);\n',
    )
    assert [d.code for d in result.diagnostics] == ["ERK_ALBEDO_WITHOUT_PLANET"]
    requests = result.session.radiative_case("A").calculations
    assert [r.calc_types for r in requests] == [("PDF", "ALBEDO_PDF"), ("PAF",), ("ALBEDO_PAF",)]
