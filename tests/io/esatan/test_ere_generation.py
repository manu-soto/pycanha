"""GENERATE_ANALYSIS_FILE: the case's generation options, and its environment in kelvin."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.io.esatan.cases import (
    WorkbenchSession,
    read_erg_session,
    read_esatan_ere,
    read_esatan_erk,
)
from pycanha.io.esatan.cases.analysis import EnvironmentTable
from pycanha.io.esatan.cases.template import CELSIUS_TABS, template_tabs

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.cases.erk import CaseFileRead

_TEMPLATE = """$MODEL M
  $NODES
  # GENCODE NODES - DO NOT REMOVE
  $CONSTANTS
    $CONTROL
      RELXCA = 0.01;
{control}
    $REAL
      X = 1.0;
  # GENCODE CONSTANTS - DO NOT REMOVE
  $INITIAL
      TABS = 0.0
$ENDMODEL M
"""


def read(
    tmp_path: Path,
    body: str,
    *,
    control: str = "",
    radiative: str = "",
    template: bool = True,
    session: WorkbenchSession | None = None,
) -> CaseFileRead:
    erk = tmp_path / "cases.erk"
    erk.write_text(f"BEGIN_MODEL M\nRADIATIVE_CASE R;\n{radiative}END_MODEL\n", encoding="utf-8")
    session = session or WorkbenchSession()
    read_esatan_erk(erk, session=session, on_diagnostic=lambda _: None)
    tpl = tmp_path / "case.tpl"
    tpl.write_text(_TEMPLATE.format(control=control), encoding="utf-8")
    where = f', template_file = "{tpl}"' if template else ""
    path = tmp_path / "cases.ere"
    path.write_text(
        "BEGIN_MODEL M\nANALYSIS_CASE A;\nINTEGER flag = 0;\n"
        f"DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = R{where}, error_code = flag);\n"
        f"{body}\nEND_MODEL\n",
        encoding="utf-8",
    )
    return read_esatan_ere(path, session=session, on_diagnostic=lambda _: None)


def codes(result: CaseFileRead) -> set[str]:
    return result.diagnostics.codes() - {"ERE_CASE_TYPE_DERIVED"}


def test_the_options_a_case_gives_are_kept(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "IF (flag == 0) THEN\n"
        '    GENERATE_ANALYSIS_FILE(analysis_case = A, results = "GL, TRANS_HF, REF", '
        "ref_averaged = TRUE, ref_cyclic = TRUE, ref_mf = 2.0, hf_averaged = TRUE, "
        'hf_cyclic = TRUE, hf_type = "S,A,P", title = "run", dystor = 0, environment = 900, '
        "environment_temperature = -250.0, inactive = 901, area_mf = 1.5, segments = FALSE, "
        "acd_file = FALSE, environment_coordinates = [1.0, 2.0, 3.0]);\n"
        "END_IF\n",
    )
    assert codes(result) == set()
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert options.results == ("GL", "TRANS_HF", "REF")
    assert (options.ref_averaged, options.ref_cyclic, options.ref_mf) == (True, True, 2.0)
    assert (options.hf_type, options.title, options.area_mf) == ("S,A,P", "run", 1.5)
    assert (options.environment_node, options.inactive_node) == (900, 901)
    assert options.environment_coordinates == (1.0, 2.0, 3.0)
    assert options.environment_temperature_written == -250.0
    assert options.environment_temperature == pytest.approx(-250.0 + CELSIUS_TABS)
    assert not options.tabs_given
    assert (options.segments, options.acd_file) == (False, False)
    assert options.writes_file


def test_the_defaults_hold_what_is_not_given(tmp_path: Path) -> None:
    result = read(tmp_path, "GENERATE_ANALYSIS_FILE(analysis_case = A);\n")
    assert codes(result) == {"ERE_DEFAULT_NODE_NUMBER"}
    spec = result.session.analysis_case("A")
    options = spec.generation
    assert options is not None
    assert options.results == ()
    assert options.title == "M_A"
    assert options.acd_file is True
    assert options.acd_file_contents == ("RadiativeResults",)
    assert (options.ref_deviation, options.hf_deviation) == (0.005, 0.005)
    assert (options.ref_minimum, options.vf_minimum, options.ref_mf) == (0.0, 0.0, 1.0)
    assert (options.hf_averaged, options.hf_cyclic) == (True, True)
    assert options.hf_type == "S,A,P"
    assert (options.environment_node, options.inactive_node) == (99999, 99998)
    assert options.environment_temperature == pytest.approx(3.15)
    assert spec.attributes["GENERATE.REF_DEVIATION"].defaulted
    assert spec.attributes["GENERATE.HF_TYPE"].defaulted


def test_a_case_never_generated_has_no_options(tmp_path: Path) -> None:
    result = read(tmp_path, "")
    spec = result.session.analysis_case("A")
    assert spec.generation is None
    assert "GENERATE.REF_MF" not in spec.attributes


def test_calls_accumulate_and_save_only_writes_no_file(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'GENERATE_ANALYSIS_FILE(analysis_case = A, results = "GL", environment = 7, inactive = 8, '
        "save_only = TRUE);\n"
        "GENERATE_ANALYSIS_FILE(analysis_case = A, ref_mf = 3.0, save_only = TRUE);\n",
    )
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert options.results == ("GL",)
    assert options.ref_mf == 3.0
    assert len(options.requests) == 2
    assert not options.writes_file
    assert options.requests[1].version > options.requests[0].version


@pytest.mark.parametrize(
    ("written", "read_as"),
    [("s, a, p", "S,A,P"), ("S + A", "S+A"), ("e", "E"), ("S+A,P", "S+A,P")],
)
def test_the_heat_flux_type_is_matched_without_regard_to_spaces(
    tmp_path: Path, written: str, read_as: str
) -> None:
    result = read(
        tmp_path,
        f'GENERATE_ANALYSIS_FILE(analysis_case = A, hf_type = "{written}", environment = 1, '
        "inactive = 2);\n",
    )
    assert codes(result) == set()
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert options.hf_type == read_as
    assert f'GENERATE_ANALYSIS_FILE(hf_type="{read_as}")' in result.tally.counts


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ('hf_type = "S,X"', "ERE_OPTION_VALUE"),
        ('results = "HF, TRANS_HF"', "ERE_RESULTS"),
        ('results = "REF, VF, GL"', "ERE_RESULTS"),
        ('results = "GL, HEAT"', "ERE_OPTION_VALUE"),
        ("ref_deviation = -0.1", "ERE_VALUE_RANGE"),
        ('acd_file_contents = {"Everything"}', "ERE_OPTION_VALUE"),
    ],
)
def test_what_the_source_tool_does_not_allow_is_refused(
    tmp_path: Path, arguments: str, code: str
) -> None:
    result = read(
        tmp_path,
        f"GENERATE_ANALYSIS_FILE(analysis_case = A, {arguments}, environment = 1, inactive = 2);\n",
    )
    assert codes(result) == {code}


def test_an_enclosure_defaults_to_emission_fluxes_and_has_no_transient_ones(
    tmp_path: Path,
) -> None:
    enclosure = 'DEFINE_RADIATIVE_CASE(radiative_case = R, mission_type = "ENCLOSURE");\n'
    defaulted = read(
        tmp_path,
        "GENERATE_ANALYSIS_FILE(analysis_case = A, environment = 1, inactive = 2);\n",
        radiative=enclosure,
    )
    options = defaulted.session.analysis_case("A").generation
    assert options is not None
    assert options.hf_type == "E"
    refused = read(
        tmp_path,
        'GENERATE_ANALYSIS_FILE(analysis_case = A, results = "TRANS_HF", environment = 1, '
        "inactive = 2);\n",
        radiative=enclosure,
    )
    assert codes(refused) == {"ERE_RESULTS"}


def test_the_file_is_titled_after_model_and_case_whatever_the_case_title(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'A.TITLE = "own words";\nGENERATE_ANALYSIS_FILE(analysis_case = A, environment = 1, '
        "inactive = 2);\n",
    )
    spec = result.session.analysis_case("A")
    assert spec.title == "own words"
    assert spec.generation is not None
    assert spec.generation.title == "M_A"


def test_averaged_fluxes_are_written_whatever_hf_averaged_says(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "GENERATE_ANALYSIS_FILE(analysis_case = A, hf_averaged = FALSE, environment = 1, "
        "inactive = 2);\n",
    )
    assert codes(result) == {"ERE_HF_AVERAGED"}
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert options.hf_averaged is True
    assert result.session.analysis_case("A").attributes["GENERATE.HF_AVERAGED"].value is False


def test_an_integer_for_a_real_refuses_the_whole_generation(tmp_path: Path) -> None:
    result = read(
        tmp_path, "GENERATE_ANALYSIS_FILE(analysis_case = A, area_mf = 3, environment = 1);\n"
    )
    assert "ERE_INTEGER_FOR_REAL" in codes(result)
    assert result.session.analysis_case("A").generation is None


def test_a_positive_deviation_makes_averaged_exchange_factors(tmp_path: Path) -> None:
    forced = read(
        tmp_path,
        "GENERATE_ANALYSIS_FILE(analysis_case = A, ref_averaged = FALSE, environment = 1, "
        "inactive = 2);\n",
    )
    assert codes(forced) == {"ERE_DEVIATION_AVERAGE"}
    options = forced.session.analysis_case("A").generation
    assert options is not None
    assert options.ref_averaged is True
    kept = read(
        tmp_path,
        "GENERATE_ANALYSIS_FILE(analysis_case = A, ref_averaged = FALSE, ref_deviation = 0.0, "
        "environment = 1, inactive = 2);\n",
    )
    assert codes(kept) == set()
    options = kept.session.analysis_case("A").generation
    assert options is not None
    assert options.ref_averaged is False


def test_the_deprecated_environment_number_is_read_when_no_other_is_given(
    tmp_path: Path,
) -> None:
    alone = read(
        tmp_path, "GENERATE_ANALYSIS_FILE(analysis_case = A, deep_space = 500, inactive = 2);\n"
    )
    options = alone.session.analysis_case("A").generation
    assert options is not None
    assert options.environment_node == 500
    assert codes(alone) == {"ERE_DEPRECATED_ARGUMENT"}
    both = read(
        tmp_path,
        "GENERATE_ANALYSIS_FILE(analysis_case = A, deep_space = 500, environment = 600, "
        "inactive = 2);\n",
    )
    options = both.session.analysis_case("A").generation
    assert options is not None
    assert options.environment_node == 600
    assert "ERE_DEEP_SPACE" in codes(both)


def test_the_acd_contents_are_read_from_one_string_or_a_list(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'GENERATE_ANALYSIS_FILE(analysis_case = A, acd_file_contents = "radiativeresults, Nodes", '
        "environment = 1, inactive = 2);\n",
    )
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert options.acd_file_contents == ("RadiativeResults", "Nodes")
    unused = read(
        tmp_path,
        'GENERATE_ANALYSIS_FILE(analysis_case = A, acd_file = FALSE, acd_file_contents = {"Full"}, '
        "environment = 1, inactive = 2);\n",
    )
    assert codes(unused) == {"ERE_ACD_CONTENTS"}


_PROPERTY = (
    "REAL table[3, 2] = {0.0, -200.0, 100.0, -150.0, 300.0, -250.0};\n"
    "PROPERTY env;\n"
    'env = DEFINE_PROPERTY(dependence = "{dependence}", data = table{extra});\n'
)


def test_a_time_property_gives_a_table_in_kelvin(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        _PROPERTY.replace("{dependence}", "TIME").replace("{extra}", "")
        + "GENERATE_ANALYSIS_FILE(analysis_case = A, environment_temperature = env, "
        "environment = 1, inactive = 2);\n",
    )
    assert codes(result) == set()
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert options.environment_temperature_written == "env"
    table = options.environment_temperature
    assert isinstance(table, EnvironmentTable)
    assert table.times == (0.0, 100.0, 300.0)
    assert table.kelvin == pytest.approx((73.15, 123.15, 23.15))
    assert table.period is None


@pytest.mark.parametrize(
    ("last", "kelvin"),
    [
        ("", (293.15, 303.15)),  # written again, with the argument it has
        (", save_only = TRUE", (73.15, 123.15, 23.15)),  # no file: the first one stands
    ],
)
def test_the_property_is_that_of_the_last_file_written(
    tmp_path: Path, last: str, kelvin: tuple[float, ...]
) -> None:
    generate = "GENERATE_ANALYSIS_FILE(analysis_case = A, {}environment = 1, inactive = 2{});\n"
    first = _PROPERTY.replace("{dependence}", "TIME").replace("{extra}", "")
    result = read(
        tmp_path,
        first
        + generate.format("environment_temperature = env, ", "")
        + "REAL later[2, 2] = {0.0, 20.0, 100.0, 30.0};\n"
        + 'env = DEFINE_PROPERTY(dependence = "TIME", data = later);\n'
        + generate.format("", last),
    )
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert isinstance(options.environment_temperature, EnvironmentTable)
    assert options.environment_temperature.kelvin == pytest.approx(kelvin)


def test_a_property_given_without_a_file_is_read_when_the_file_is_written(tmp_path: Path) -> None:
    first = _PROPERTY.replace("{dependence}", "TIME").replace("{extra}", "")
    result = read(
        tmp_path,
        first
        + "GENERATE_ANALYSIS_FILE(analysis_case = A, environment_temperature = env, "
        + "environment = 1, inactive = 2, save_only = TRUE);\n"
        + "REAL later[2, 2] = {0.0, 20.0, 100.0, 30.0};\n"
        + 'env = DEFINE_PROPERTY(dependence = "TIME", data = later);\n'
        + "GENERATE_ANALYSIS_FILE(analysis_case = A);\n",
    )
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert isinstance(options.environment_temperature, EnvironmentTable)
    assert options.environment_temperature.kelvin == pytest.approx((293.15, 303.15))


def test_each_case_keeps_the_property_as_it_was_when_its_file_was_written(tmp_path: Path) -> None:
    """The property is defined again between two cases, and a third names a number."""
    generate = (
        "GENERATE_ANALYSIS_FILE(analysis_case = {}, environment_temperature = {}, "
        "environment = 1, inactive = 2);\n"
    )
    first = _PROPERTY.replace("{dependence}", "TIME").replace("{extra}", "")
    result = read(
        tmp_path,
        "ANALYSIS_CASE B;\nANALYSIS_CASE C;\n"
        + first
        + generate.format("A", "env")
        + generate.format("C", "env")
        + "REAL later[2, 2] = {0.0, 20.0, 100.0, 30.0};\n"
        + 'env = DEFINE_PROPERTY(dependence = "TIME", data = later);\n'
        + generate.format("B", "env")
        + generate.format("C", "-250.0"),
    )
    given = {}
    for name in ("A", "B", "C"):
        options = result.session.analysis_case(name).generation
        assert options is not None
        given[name] = options.environment_temperature
    assert isinstance(given["A"], EnvironmentTable)
    assert isinstance(given["B"], EnvironmentTable)
    assert given["A"].kelvin == pytest.approx((73.15, 123.15, 23.15))
    assert given["B"].kelvin == pytest.approx((293.15, 303.15))
    assert given["C"] == pytest.approx(23.15)


@pytest.mark.parametrize(
    ("dependence", "extra", "code"),
    [
        ("TEMPERATURE", "", "ERE_ENVIRONMENT_PROPERTY"),
        ("TIME", ', interpolation = "step-wise"', "ERE_ENVIRONMENT_TABLE_FORM"),
    ],
)
def test_other_properties_are_named(tmp_path: Path, dependence: str, extra: str, code: str) -> None:
    result = read(
        tmp_path,
        _PROPERTY.replace("{dependence}", dependence).replace("{extra}", extra)
        + "GENERATE_ANALYSIS_FILE(analysis_case = A, environment_temperature = env, "
        "environment = 1, inactive = 2);\n",
    )
    assert codes(result) == {code}


def test_a_cyclic_property_keeps_its_own_period(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        _PROPERTY.replace("{dependence}", "TIME_CYCLIC").replace("{extra}", ", period = 300.0")
        + "GENERATE_ANALYSIS_FILE(analysis_case = A, environment_temperature = env, "
        "environment = 1, inactive = 2);\n",
    )
    assert codes(result) == set()
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert isinstance(options.environment_temperature, EnvironmentTable)
    assert options.environment_temperature.period == 300.0


_PLATE = (
    "BEGIN_MODEL M\nOPTICAL black;\nblack = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];\n"
    "BULK al;\nDEFINE_BULK (bulk = al, density = 2700.0, sp_heat = 900.0, "
    'type = "Isotropic", cond = 160.0);\nGEOMETRY P;\n'
    "P = SHELL_RECTANGLE(point1 = [0.0, 0.0, 0.0], point2 = [1.0, 0.0, 0.0], "
    "point4 = [0.0, 1.0, 0.0], nbase1 = {first}, nbase2 = {second}, opt1 = black, "
    "opt2 = black, bulk = al, thick = 1.0e-3, nodes1 = 1, nodes2 = 1);\nM = P;\nEND_MODEL\n"
)


@pytest.mark.parametrize(
    ("first", "given", "nodes"),
    [
        (1, "", (99998, 99999)),
        (99996, "", (99998, 99999)),
        (204310, "", (204312, 204313)),
        (204310, ", inactive = 7, environment = 9", (7, 9)),
        (1, ", inactive = 7", (7, 99999)),
        (1, ", environment = 11", (99998, 11)),
    ],
)
def test_the_default_nodes_lie_above_the_models_own(
    tmp_path: Path, first: int, given: str, nodes: tuple[int, int]
) -> None:
    erg = tmp_path / "m.erg"
    erg.write_text(_PLATE.format(first=first, second=first + 1), encoding="utf-8")
    session, _ = read_erg_session(erg, on_diagnostic=lambda _: None)
    result = read(tmp_path, f"GENERATE_ANALYSIS_FILE(analysis_case = A{given});\n", session=session)
    assert "ERE_DEFAULT_NODE_NUMBER" not in codes(result)
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert (options.inactive_node, options.environment_node) == nodes


def test_a_kelvin_template_leaves_the_environment_unconverted(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "GENERATE_ANALYSIS_FILE(analysis_case = A, environment_temperature = -270.0, "
        "environment = 1, inactive = 2);\n",
        control="      TABS = 0.0;",
    )
    assert codes(result) == {"ERE_ENVIRONMENT_UNCONVERTED"}
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert options.tabs == 0.0
    assert options.tabs_given
    assert options.environment_temperature == pytest.approx(-270.0)


def test_a_file_generated_from_a_later_file_reads_the_same(tmp_path: Path) -> None:
    erg = tmp_path / "m.erg"
    erg.write_text(_PLATE.format(first=204310, second=204311), encoding="utf-8")
    session, _ = read_erg_session(erg, on_diagnostic=lambda _: None)
    read(tmp_path, "", control="      TABS = 0.0;", session=session)
    later = tmp_path / "later.ere"
    later.write_text(
        "BEGIN_MODEL M\nGENERATE_ANALYSIS_FILE(analysis_case = A);\nEND_MODEL\n", encoding="utf-8"
    )
    result = read_esatan_ere(later, session=session, on_diagnostic=lambda _: None)
    assert codes(result) == {"ERE_ENVIRONMENT_UNCONVERTED"}
    options = session.analysis_case("A").generation
    assert options is not None
    assert options.tabs == 0.0
    assert (options.inactive_node, options.environment_node) == (204312, 204313)


def test_without_a_template_the_default_tabs_holds(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "GENERATE_ANALYSIS_FILE(analysis_case = A, environment = 1, inactive = 2);\n",
        control="      TABS = 0.0;",
        template=False,
    )
    options = result.session.analysis_case("A").generation
    assert options is not None
    assert options.tabs == CELSIUS_TABS
    assert not options.tabs_given


def test_tabs_is_read_from_the_control_block_and_its_includes(tmp_path: Path) -> None:
    (tmp_path / "consts.inc").write_text(
        "    $CONTROL\n      TABS = 1.0D0; # K\n", encoding="utf-8"
    )
    tpl = tmp_path / "t.tpl"
    tpl.write_text(
        "$MODEL M\n  $CONSTANTS\n    $INCLUDE 'consts.inc'\n  $INITIAL\n      TABS = 5.0\n"
        "$ENDMODEL M\n",
        encoding="utf-8",
    )
    found = template_tabs(tpl)
    assert (found.value, found.given, found.line) == (1.0, True, 2)
    assert found.source.endswith("consts.inc")
    lost = tmp_path / "lost.tpl"
    lost.write_text(
        "$MODEL M\n  $CONSTANTS\n    $INCLUDE 'gone.inc'\n$ENDMODEL M\n", encoding="utf-8"
    )
    missing = template_tabs(lost)
    assert (missing.value, missing.given, missing.unread) == (CELSIUS_TABS, False, ("gone.inc",))
    ops = tmp_path / "ops.tpl"
    ops.write_text("$MODEL M\n  $INITIAL\n      TABS = 0.0\n$ENDMODEL M\n", encoding="utf-8")
    assert not template_tabs(ops).given
