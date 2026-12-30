"""What an analysis case selects, with each kind's default, and the definitions it selects."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.io.esatan.cases import (
    WorkbenchSession,
    read_erg_session,
    read_esatan_ere,
    read_esatan_erk,
)
from pycanha.io.esatan.cases.analysis import Selections
from pycanha.io.esatan.lang.signatures import Reference

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.cases.erk import CaseFileRead

_CASES = (
    "ANALYSIS_CASE A;\nANALYSIS_CASE B;\nLOGICAL yes = TRUE;\n"
    "DEFINE_ANALYSIS_CASE(analysis_case = A, radiative_case = R);\n"
    "DEFINE_ANALYSIS_CASE(analysis_case = B, radiative_case = R);\n"
)


def read(tmp_path: Path, body: str, *, session: WorkbenchSession | None = None) -> CaseFileRead:
    if session is None:
        session = WorkbenchSession()
    erk = tmp_path / "cases.erk"
    erk.write_text("BEGIN_MODEL M\nRADIATIVE_CASE R;\nEND_MODEL\n", encoding="utf-8")
    read_esatan_erk(erk, session=session, on_diagnostic=lambda _: None)
    path = tmp_path / "cases.ere"
    path.write_text(f"BEGIN_MODEL M\n{_CASES}{body}\nEND_MODEL\n", encoding="utf-8")
    return read_esatan_ere(path, session=session, on_diagnostic=lambda _: None)


def codes(result: CaseFileRead) -> set[str]:
    return result.diagnostics.codes() - {"ERE_CASE_TYPE_DERIVED"}


_DEFINITIONS = (
    "BOUNDARY_CONDITION hot;\n"
    'hot = TEMPERATURE(reference = "plate:face1", value = 40.0);\n'
    "CAPACITANCE_OVERRIDE mass;\n"
    'mass = DEFINE_CAPACITANCE_OVERRIDE(element_list = {"plate"}, '
    'distribution = "volume weighted", value = 90.0);\n'
)


def test_conditions_and_overrides_apply_only_to_the_case_that_selects_them(
    tmp_path: Path,
) -> None:
    result = read(
        tmp_path,
        _DEFINITIONS
        + "SET_BOUNDARY_CONDITION(boundary_condition = hot, applies = yes, analysis_case = A);\n"
        "SET_CAPACITANCE_OVERRIDE(analysis_case = A, capacitance_override = mass, "
        "applies = yes);\n",
    )
    assert codes(result) == set()
    a = result.session.analysis_case("A").selections
    b = result.session.analysis_case("B").selections
    assert a.boundary_conditions == ("hot",)
    assert a.capacitance_overrides == ("mass",)
    assert a.applies("BOUNDARY_CONDITION", "hot")
    assert not b.applies("BOUNDARY_CONDITION", "hot")
    assert not b.applies("CAPACITANCE_OVERRIDE", "mass")
    hot = result.session.condition("hot")
    assert hot is not None
    assert (hot.kind, hot.function, hot.origin) == ("BOUNDARY_CONDITION", "TEMPERATURE", "case")
    assert hot.arguments == {"reference": "plate:face1", "value": 40.0}
    mass = result.session.condition("mass")
    assert mass is not None
    assert mass.arguments["element_list"] == ("plate",)
    assert mass.arguments["distribution"] == "volume weighted"


def test_a_selection_is_taken_back_and_the_last_word_holds(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        _DEFINITIONS
        + "SET_BOUNDARY_CONDITION(boundary_condition = hot, applies = TRUE, analysis_case = A);\n"
        "SET_BOUNDARY_CONDITION(boundary_condition = hot, applies = FALSE, analysis_case = A);\n",
    )
    assert result.session.analysis_case("A").selections.boundary_conditions == ()


def test_zones_and_conductors_apply_unless_excluded(tmp_path: Path) -> None:
    erg = tmp_path / "m.erg"
    erg.write_text(
        "BEGIN_MODEL M\nCONTACT_ZONE z;\nCONDUCTOR u;\n"
        'z = DEFINE_CONTACT_ZONE(source_reference = "a", destination_reference = "b", '
        "conductance = 10.0);\n"
        'u = CONDUCTIVE_CONDUCTOR(source_reference = "a", destination_reference = "b", '
        "value = 1.0);\nEND_MODEL\n",
        encoding="utf-8",
    )
    session, _ = read_erg_session(erg, on_diagnostic=lambda _: None)
    result = read(
        tmp_path,
        "SET_CONTACT_ZONE(contact_zone = z, applies = FALSE, analysis_case = A);\n"
        "SET_USER_DEFINED_CONDUCTOR(conductor = u, applies = FALSE, analysis_case = B);\n"
        "SET_USER_DEFINED_CONDUCTOR(conductor = u, applies = TRUE, analysis_case = B);\n",
        session=session,
    )
    assert codes(result) == set()
    a = result.session.analysis_case("A").selections
    b = result.session.analysis_case("B").selections
    assert a.contact_zones_excluded == ("z",)
    assert not a.applies("CONTACT_ZONE", "z")
    assert a.applies("CONDUCTOR", "u")
    assert b.applies("CONTACT_ZONE", "z")
    assert b.user_conductors_excluded == ()
    zone = result.session.condition("z")
    assert zone is not None
    assert (zone.kind, zone.origin) == ("CONTACT_ZONE", "geometry")


def test_a_condition_and_an_override_of_the_geometry_are_selected_by_name(
    tmp_path: Path,
) -> None:
    erg = tmp_path / "m.erg"
    erg.write_text(
        "BEGIN_MODEL M\nBOUNDARY_CONDITION cold;\n"
        'cold = TEMPERATURE(reference = "p", value = -10.0);\n'
        "CAPACITANCE_OVERRIDE heavy;\n"
        'heavy = DEFINE_CAPACITANCE_OVERRIDE(element_list = {"p", "q"}, '
        'distribution = "volume weighted", value = 50.0);\nEND_MODEL\n',
        encoding="utf-8",
    )
    session, _ = read_erg_session(erg, on_diagnostic=lambda _: None)
    assert session.deferred is not None
    (override,) = session.deferred.capacitance_overrides
    assert override.elements == ("p", "q")
    result = read(
        tmp_path,
        "SET_BOUNDARY_CONDITION(boundary_condition = cold, applies = yes, analysis_case = B);\n"
        "SET_CAPACITANCE_OVERRIDE(analysis_case = B, capacitance_override = heavy, "
        "applies = yes);\n",
        session=session,
    )
    assert codes(result) == set()
    b = result.session.analysis_case("B").selections
    assert (b.boundary_conditions, b.capacitance_overrides) == (("cold",), ("heavy",))
    assert result.session.analysis_case("A").selections == Selections()
    heavy = result.session.condition("heavy")
    assert heavy is not None
    assert (heavy.origin, heavy.arguments["value"]) == ("geometry", 50.0)


def test_a_value_set_on_its_own_replaces_the_definitions(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        _DEFINITIONS + "PROPERTY ramp;\nREAL t[2, 2] = {0.0, 1.0, 10.0, 2.0};\n"
        'ramp = DEFINE_PROPERTY(dependence = "TIME", data = t);\nhot.VALUE = ramp;\n',
    )
    assert codes(result) == set()
    hot = result.session.condition("hot")
    assert hot is not None
    assert hot.arguments["value"] == Reference("PROPERTY", "ramp")


def test_a_condition_changed_for_the_next_case_keeps_its_value_in_the_first(
    tmp_path: Path,
) -> None:
    def written(case: str, *, only_saved: bool = False) -> str:
        return (
            f"SET_BOUNDARY_CONDITION(boundary_condition = wall, applies = yes, "
            f"analysis_case = {case});\n"
            f'GENERATE_ANALYSIS_FILE(analysis_case = {case}, results = "GL", environment = 9, '
            f"inactive = 8{', save_only = TRUE' if only_saved else ''});\n"
        )

    def value(case: str | None) -> object:
        record = result.session.condition("wall", case)
        assert record is not None
        return record.arguments["value"]

    result = read(
        tmp_path,
        'BOUNDARY_CONDITION wall;\nwall = TEMPERATURE(reference = "p", value = 20.0);\n'
        + written("A")
        + "wall.VALUE = 80.0;\n"
        + written("B")
        + 'wall = TEMPERATURE(reference = "p", value = 50.0);\n'
        + written("A", only_saved=True),
    )
    # What the files of A and B hold; the last call writes none.
    assert (value("A"), value("B"), value(None)) == (20.0, 80.0, 50.0)


def test_a_case_keeps_the_property_its_condition_names(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "PROPERTY ramp;\nREAL one[2, 2] = {0.0, 20.0, 10.0, 20.0};\n"
        "REAL two[2, 2] = {0.0, 80.0, 10.0, 80.0};\n"
        'ramp = DEFINE_PROPERTY(dependence = "TIME", data = one);\n'
        'BOUNDARY_CONDITION wall;\nwall = TEMPERATURE(reference = "p", value = ramp);\n'
        "SET_BOUNDARY_CONDITION(boundary_condition = wall, applies = yes, analysis_case = A);\n"
        'GENERATE_ANALYSIS_FILE(analysis_case = A, results = "GL", environment = 9, '
        'inactive = 8);\nramp = DEFINE_PROPERTY(dependence = "TIME", data = two);\n'
        "DELETE wall;\n",
    )
    session = result.session
    assert session.analysis_cases["A"].written_properties["ramp"].data.rows()[0][1] == 20.0
    assert session.properties["ramp"].data.rows()[0][1] == 80.0
    # The case has its condition, though the name has none now.
    assert session.condition("wall") is None
    assert session.condition("wall", "A") is not None
    assert "ERE_SELECTION_UNDEFINED" not in result.diagnostics.counts()


def test_the_deprecated_total_heat_load_is_read_as_its_current_name(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'BOUNDARY_CONDITION old = TOTAL_HEAT_LOAD(reference = "panel", value = 4.0);\n'
        "SET_BOUNDARY_CONDITION(boundary_condition = old, applies = yes, analysis_case = A);\n",
    )
    assert codes(result) == {"ERE_DEPRECATED_PROCEDURE"}
    old = result.session.condition("old")
    assert old is not None
    assert (old.function, old.arguments["value"]) == ("TOTAL_AREA_HEAT_LOAD", 4.0)
    assert result.session.analysis_case("A").selections.boundary_conditions == ("old",)


def test_heat_loads_keep_their_thermostat(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'BOUNDARY_CONDITION heater = HEAT_LOAD_PER_UNIT_AREA(reference = "panel", value = 5.0, '
        'scope = "not in eclipse", heater_control_method = "Thermostat", thermostat_ref = "s", '
        'on_temperature = -5.0, off_temperature = 5.0, initial_state = "Off");\n',
    )
    assert codes(result) == set()
    heater = result.session.condition("heater")
    assert heater is not None
    assert heater.function == "HEAT_LOAD_PER_UNIT_AREA"
    assert heater.arguments["scope"] == "not in eclipse"
    assert heater.arguments["initial_state"] == "Off"


@pytest.mark.parametrize(
    ("body", "code"),
    [
        (
            'BOUNDARY_CONDITION h = TOTAL_AREA_HEAT_LOAD(reference = "p", value = 1.0, '
            'heater_control_method = "Thermostat");\n',
            "ERE_THERMOSTAT_ARGUMENTS",
        ),
        (
            'CAPACITANCE_OVERRIDE c = DEFINE_CAPACITANCE_OVERRIDE(element_list = {"a", "b"}, '
            'distribution = "by factors", factors = {1.0}, value = 2.0);\n',
            "ERE_OVERRIDE_FACTORS",
        ),
        (
            'CAPACITANCE_OVERRIDE c = DEFINE_CAPACITANCE_OVERRIDE(element_list = {"a", "b"}, '
            'distribution = "by factors", factors = {0.5, 0.6}, value = 2.0);\n',
            "ERE_OVERRIDE_FACTORS_KEPT",
        ),
        (
            'CAPACITANCE_OVERRIDE c;\nc = TEMPERATURE(reference = "p", value = 1.0);\n',
            "ERE_CONDITION_TARGET",
        ),
        (
            "BOUNDARY_CONDITION never;\n"
            "SET_BOUNDARY_CONDITION(boundary_condition = never, applies = yes, "
            "analysis_case = A);\n",
            "ERE_SELECTION_UNDEFINED",
        ),
        (
            _DEFINITIONS + "SET_BOUNDARY_CONDITION(boundary_condition = hot, applies = yes);\n",
            "ERE_SELECTION_TARGET",
        ),
        (
            _DEFINITIONS + "SET_BOUNDARY_CONDITION(boundary_condition = hot, applies = yes, "
            "radiative_case = R);\n",
            "ERE_DIRECTED_EMISSION",
        ),
        (
            "SET_BOUNDARY_CONDITION(boundary_condition = nothing, applies = yes, "
            "analysis_case = A);\n",
            "ERE_UNKNOWN_SYMBOL",
        ),
        (
            _DEFINITIONS
            + "SET_CAPACITANCE_OVERRIDE(analysis_case = A, capacitance_override = hot, "
            "applies = yes);\n",
            "ERE_ARGUMENT_TYPE",
        ),
        (
            'UNSET_REAL_PARAMETER_VALUE(analysis_case = A, variable = "x");\n',
            "ERE_PARAMETER_NOT_SET",
        ),
        (
            "REAL v[3];\nSET_REAL_PARAMETER_VALUE(analysis_case = A, variable = v, value = 1.0);\n",
            "ERE_PARAMETER_VARIABLE",
        ),
        (
            'SET_HF_MULTIPLIER(analysis_case = A, reference = "M", hf_types = "Q", value = 2.0);\n',
            "ERE_OPTION_VALUE",
        ),
    ],
)
def test_what_cannot_be_selected_is_named(tmp_path: Path, body: str, code: str) -> None:
    result = read(tmp_path, body)
    assert code in codes(result)


def test_heat_flux_multipliers_accumulate_until_unset(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        'SET_HF_MULTIPLIER(analysis_case = A, reference = "M", hf_types = "s, a, p", '
        "value = 1.2);\n"
        'SET_HF_MULTIPLIER(analysis_case = A, reference = "panel", hf_types = "S", value = 0.5);\n'
        'SET_HF_MULTIPLIER(analysis_case = B, reference = "M", hf_types = "P", value = 2.0);\n'
        "UNSET_HF_MULTIPLIERS(analysis_case = B);\n",
    )
    assert codes(result) == set()
    multipliers = result.session.analysis_case("A").selections.hf_multipliers
    assert [(m.reference, m.hf_types, m.value) for m in multipliers] == [
        ("M", "S,A,P", 1.2),
        ("panel", "S", 0.5),
    ]
    assert result.session.analysis_case("B").selections.hf_multipliers == ()


def test_a_deprecated_flux_multiplier_other_than_one_multiplies_the_whole_model(
    tmp_path: Path,
) -> None:
    result = read(
        tmp_path,
        'GENERATE_ANALYSIS_FILE(analysis_case = A, hf_type = "S,A,P", hf_mf = 2.0, '
        "environment = 9, inactive = 8);\n"
        "GENERATE_ANALYSIS_FILE(analysis_case = B, hf_mf = 1.0, environment = 9, inactive = 8);\n",
    )
    (multiplier,) = result.session.analysis_case("A").selections.hf_multipliers
    assert (multiplier.reference, multiplier.hf_types, multiplier.value) == ("M", "S,A,P", 2.0)
    assert result.session.analysis_case("B").selections.hf_multipliers == ()


def test_a_variable_takes_a_case_value_until_it_is_taken_back(tmp_path: Path) -> None:
    result = read(
        tmp_path,
        "REAL power = 5.0;\nINTEGER mode = 1;\n"
        "SET_REAL_PARAMETER_VALUE(analysis_case = A, variable = power, value = 7.5, "
        "dynamic = TRUE);\n"
        "SET_INTEGER_PARAMETER_VALUE(analysis_case = A, variable = mode, value = 2);\n"
        "SET_REAL_PARAMETER_VALUE(analysis_case = B, variable = power, value = 1.0);\n"
        'UNSET_REAL_PARAMETER_VALUE(analysis_case = B, variable = "power");\n',
    )
    assert codes(result) == set()
    values = result.session.analysis_case("A").selections.parameter_values
    assert values["power"].value == 7.5
    assert values["power"].dynamic is True
    assert (values["mode"].kind, values["mode"].value) == ("INTEGER", 2)
    assert result.session.values.variables["power"] == 5.0
    assert dict(result.session.analysis_case("B").selections.parameter_values) == {}


def test_an_unknown_kind_has_no_default() -> None:
    with pytest.raises(ValueError, match="not a kind"):
        Selections().applies("GROUP", "g")
