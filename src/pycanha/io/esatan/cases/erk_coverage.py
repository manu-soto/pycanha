"""What the radiative-case reader does with every construct of an ``.erk`` file.

One row per procedure, per argument and per option value of the procedures
it runs, per attribute, per statement and per diagnostic it can give, in the
schema of :mod:`pycanha.io.coverage`.  The rows of the procedures' arguments
and option values are made from their signatures, so a parameter added to a
signature has a row at once (read exactly unless an entry below says
otherwise); the rest are written here.  The census test checks the table
against the signatures, the attribute lists and every code the reader can
give.

The statuses say what the reader makes of a construct in the radiative-case
specification.  What a thermal model built from a specification then
approximates (the ray generator, how rays end, criticality) belongs to that
step's rows.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from pycanha.io.coverage import CoverageRow, CoverageTable, Effect, Status

from .erk import (
    ACCURACY_ATTRIBUTES,
    GENERAL_ATTRIBUTES,
    LATER_PROCEDURES,
    ORBIT_ATTRIBUTES,
    PROCEDURES,
)
from .mission import MISSION_ATTRIBUTES

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["erk_rows", "erk_table"]

_EXACT = Status.EXACT
_APPROXIMATED = Status.APPROXIMATED
_RECORDED = Status.RECORDED
_REFUSED = Status.REFUSED
_NA = Status.NOT_APPLICABLE
_RESULTS = Effect.RESULTS
_OUTPUT = Effect.OUTPUT
_NONE = Effect.NONE


def _row(
    group: str,
    construct: str,
    status: Status = _EXACT,
    *codes: str,
    effect: Effect = _NONE,
    consequence: str = "",
    note: str = "",
) -> CoverageRow:
    return CoverageRow(
        file_kind="erk",
        group=group,
        construct=construct,
        status=status,
        codes=codes,
        effect=effect,
        consequence=consequence,
        note=note,
    )


#: Arguments and option values that are not read exactly, by construct.
_OVERRIDES: dict[str, CoverageRow] = {
    row.construct: row
    for row in (
        _row(
            "option",
            'DEFINE_RADIATIVE_CASE(mission_type="SURFACE")',
            _REFUSED,
            "ERK_MISSION_TYPE",
            effect=_RESULTS,
            consequence="a mission on a planet surface is not modelled",
        ),
        _row(
            "argument",
            "DEFINE_RADIATIVE_CASE(configuration)",
            _REFUSED,
            "ERK_CONFIGURATION",
            effect=_RESULTS,
            consequence="the geometry keeps its nominal placement",
        ),
        _row(
            "argument",
            "DEFINE_RADIATIVE_CASE(orbital_modelling)",
            note="deprecated; FALSE is read as an enclosure case, TRUE as an orbital one",
        ),
        _row(
            "option",
            'DEFINE_ACCURACY(control_method="RAY_DENSITY")',
            _REFUSED,
            "ERK_ACCURACY_METHOD",
            effect=_RESULTS,
            consequence="rays are fired as a fixed count per face",
        ),
        _row(
            "option",
            'DEFINE_ACCURACY(control_method="LINE_ACCURACY")',
            _REFUSED,
            "ERK_ACCURACY_METHOD",
            effect=_RESULTS,
            consequence="rays are fired as a fixed count per face",
        ),
        _row(
            "argument",
            "DEFINE_ACCURACY(nbdiv)",
            _NA,
            "ERK_UNUSED_ARGUMENT",
            note="no longer used by the source tool",
        ),
        _row(
            "option",
            'CALCULATE(calc_types="UV_EDF")',
            _REFUSED,
            "ERK_CALC_TYPE",
            effect=_RESULTS,
            consequence="no directed-emission fluxes",
        ),
        _row(
            "option",
            'CALCULATE(calc_types="UV_EAF")',
            _REFUSED,
            "ERK_CALC_TYPE",
            effect=_RESULTS,
            consequence="no directed-emission fluxes",
        ),
        _row(
            "argument",
            "CALCULATE(solar_ray_propagation_data)",
            _RECORDED,
            "ERK_RAY_PROPAGATION_DATA",
            effect=_OUTPUT,
            consequence="no record of ray strikes is made",
        ),
        _row(
            "argument",
            "CALCULATE(error_code)",
            note="given 0, as for a call the source tool accepted; a refusal here is reported",
        ),
        _row(
            "argument",
            "DEFINE_PROPERTY(error_code)",
            note="given 0, as for a call the source tool accepted; a refusal here is reported",
        ),
    )
}


def _refused_option(argument: str, option: str, code: str, consequence: str) -> CoverageRow:
    return _row(
        "option",
        f'DEFINE_MISSION({argument}="{option}")',
        _REFUSED,
        code,
        effect=_RESULTS,
        consequence=consequence,
    )


def _recorded(argument: str, note: str) -> CoverageRow:
    return _row("argument", f"DEFINE_MISSION({argument})", _RECORDED, note=note)


_MOON = "used by a moon-centred mission or intrinsic positioning only, both refused"
_SURFACE = "used by surface missions and orientation ephemerides only, both refused"
_MAPS = "used by a CALCULATED planet only, which is refused"
_SPIN = "used by a spinning craft only, which is refused"

#: The mission's arguments and options that are not read exactly.
_MISSION_OVERRIDES = (
    _row(
        "argument",
        "DEFINE_CAVITY(configuration)",
        _REFUSED,
        "ERK_CONFIGURATION",
        effect=_RESULTS,
        consequence="the cavity takes the nominal placement",
    ),
    _row(
        "argument",
        "DEFINE_CAVITY(external)",
        note="FALSE is read; TRUE (the faces that see the environment) is a cavity found by "
        "rays, refused as such",
    ),
    _row(
        "argument",
        "DEFINE_CAVITY(number_of_rays)",
        _RECORDED,
        note="used by cavities found by rays only",
    ),
    _refused_option("orbit_centre", "SUN", "ERK_ORBIT_CENTRE", "only planet-centred orbits"),
    _refused_option("orbit_centre", "MOON", "ERK_ORBIT_CENTRE", "only planet-centred orbits"),
    _refused_option(
        "celestial_body_positioning",
        "INTRINSIC",
        "ERK_BODY_POSITIONING",
        "the Sun is placed from the mission's own values only",
    ),
    _refused_option(
        "position_method",
        "POSITION_ORIENTATION",
        "ERK_POSITION_METHOD",
        "positions with orientation angles are not read",
    ),
    _refused_option("orientation", "TRANSFER_ORIENTED", "ERK_ORIENTATION", "no transfer frame"),
    _refused_option(
        "primary_direction", "CELESTIAL_BODY", "ERK_POINTING_DIRECTION", "no pointing at a body"
    ),
    _refused_option(
        "second_direction", "CELESTIAL_BODY", "ERK_POINTING_DIRECTION", "no pointing at a body"
    ),
    _refused_option(
        "planet_temperature_method",
        "CALCULATED",
        "ERK_PLANET_MAP",
        "the planet's temperature is read as uniform or as a matrix only",
    ),
    _recorded("start_date", "a date: used by intrinsic positioning and rotating maps only"),
    _recorded("planet_name", "a name"),
    _recorded("celestial_body_image", "the old planet_name; ignored when it names the Sun"),
    _recorded("moon_name", _MOON),
    _recorded("moon_radius", _MOON),
    *(
        _recorded(f"moon_{name}", _MOON)
        for name in (
            "temperature_method",
            "temperature",
            "temperature_distribution",
            "temperature_interpolate",
            "temp_offset_lat",
            "temp_offset_long",
            "temp_num_lat_steps",
            "temp_num_long_steps",
            "solar_absorptivity",
            "temperature_minima",
            "infra_red_emissivity",
            "albedo_method",
            "albedo",
            "albedo_distribution",
            "albedo_interpolate",
            "albedo_offset_lat",
            "albedo_offset_long",
        )
    ),
    *(_recorded(name, _SURFACE) for name in ("latitude", "longitude", "azimuth", "day_period")),
    _recorded("primary_pointing_cel_body_name", "used by pointing at a body only, refused"),
    _recorded("second_pointing_cel_body_name", "used by pointing at a body only, refused"),
    *(
        _recorded(name, _MAPS)
        for name in (
            "planet_num_lat_steps",
            "planet_num_long_steps",
            "planet_solar_absorptivity",
            "planet_minimum_temperatures",
        )
    ),
    *(
        _row(
            "argument",
            f"DEFINE_MISSION({name})",
            note="a longitude offset moves the map east by it; a latitude offset tilts the map so "
            "that its equator crosses the sunward meridian at that latitude, as the source "
            "tool does",
        )
        for name in (
            "planet_temp_offset_lat",
            "planet_temp_offset_long",
            "planet_albedo_offset_lat",
            "planet_albedo_offset_long",
        )
    ),
    _recorded("spin_orientations", _SPIN),
    _recorded("spin", _SPIN),
    _row(
        "argument",
        "DEFINE_MISSION(moving_geometry)",
        _NA,
        "ERK_UNUSED_ARGUMENT",
        note="no longer used by the source tool",
    ),
    _row(
        "argument",
        "DEFINE_MISSION(prop_env)",
        note="sets the case's property environment, the one attribute DEFINE_RADIATIVE_CASE's "
        "sets too: the later call wins, as in the source tool; after a CALCULATE it is for the "
        "next one",
    ),
)
_OVERRIDES.update({row.construct: row for row in _MISSION_OVERRIDES})

#: Rows written by hand: statements, attributes, refusals and diagnostics.
_STATEMENTS = (
    # -- the file as a program
    _row("statement", "INCLUDE", _EXACT, "ERK_INCLUDE_RELOCATED", note="spliced in place"),
    _row("statement", "IF / SWITCH"),
    _row("statement", "FOR / WHILE / REPEAT", note="run until the test ends them"),
    _row("statement", "DELETE"),
    _row(
        "statement",
        "DELETE of a name not declared",
        _NA,
        "ERK_DELETE_UNKNOWN",
        note="the source tool only warns",
    ),
    _row(
        "statement",
        "DELETE of an element",
        _REFUSED,
        "ERK_DELETE_ELEMENT",
        effect=_RESULTS,
        consequence="the element stays",
    ),
    _row("statement", "assignment"),
    _row("statement", "element assignment", note="vectors and matrices, indices from one"),
    _row(
        "statement",
        "element outside the array",
        _REFUSED,
        "ERK_ELEMENT_ASSIGNMENT",
        effect=_RESULTS,
        consequence="the assignment is not read",
    ),
    _row(
        "statement",
        "assignment to an undeclared name",
        _REFUSED,
        "ERK_UNDECLARED",
        effect=_RESULTS,
        consequence="the assignment is not read",
    ),
    _row(
        "statement",
        "assignment to an object",
        _REFUSED,
        "ERK_ASSIGNMENT_TARGET",
        effect=_RESULTS,
        consequence="the object keeps what it had",
    ),
    _row(
        "statement",
        "attribute of an array element",
        _REFUSED,
        "ERK_ELEMENT_ATTRIBUTE",
        effect=_RESULTS,
        consequence="the attribute is not set",
    ),
    _row(
        "statement",
        "user-defined procedure",
        _REFUSED,
        "ERK_USER_PROCEDURE",
        effect=_RESULTS,
        consequence="neither it nor calls to it are run",
    ),
    _row(
        "statement",
        "DEFINE (substitution)",
        _REFUSED,
        "ERK_DEFINE",
        effect=_RESULTS,
        consequence="the symbol is not replaced",
    ),
    _row(
        "statement",
        "geometry statement",
        _REFUSED,
        "ERK_GEOMETRY_STATEMENT",
        effect=_RESULTS,
        consequence="geometry is read from the geometry file only",
    ),
    _row(
        "statement",
        "declaration in a control construct",
        _REFUSED,
        "ERK_DECLARATION_IN_BLOCK",
        effect=_RESULTS,
        consequence="the language does not allow it; it is skipped",
    ),
    _row(
        "statement",
        "test that cannot be evaluated",
        _REFUSED,
        "ERK_TEST_VALUE",
        effect=_RESULTS,
        consequence="the construct is skipped",
    ),
    _row(
        "statement",
        "SWITCH without its arms",
        _REFUSED,
        "ERK_SWITCH_FORM",
        effect=_RESULTS,
        consequence="the SWITCH is skipped",
    ),
    _row(
        "statement",
        "FOR without a test",
        _REFUSED,
        "ERK_LOOP_TEST",
        effect=_RESULTS,
        consequence="the loop is skipped",
    ),
    _row(
        "statement",
        "loop over the iteration limit",
        _REFUSED,
        "ERK_LOOP_LIMIT",
        effect=_RESULTS,
        consequence="the loop is stopped",
    ),
    _row(
        "statement",
        "comment closed twice",
        _REFUSED,
        "ERK_STRAY_COMMENT_END",
        note="the stray terminator is ignored",
    ),
    # -- header
    _row(
        "header",
        "WORKBENCH_V1 header",
        note="values bound to their expressions: a case follows a later value of a variable "
        "declared before the file, and a variable of the file a case uses is not assigned again",
    ),
    _row(
        "header",
        "variable a bound case uses, assigned again in its file",
        _EXACT,
        "ERK_BOUND_VARIABLE",
        note="refused, as the source tool refuses it",
    ),
    _row(
        "header",
        "variable a bound case uses, assigned again from before the file",
        _EXACT,
        "ERK_REBOUND",
        note="the case follows the new value, as in the source tool",
    ),
    _row(
        "procedure",
        "mission changed after a calculation",
        _EXACT,
        "ERK_MISSION_CHANGED_AFTER_CALCULATE",
        note="the case keeps the results made so far and their mission, as in the source tool",
    ),
    _row(
        "procedure",
        "calculation after the mission changed",
        _EXACT,
        "ERK_CALCULATE_REFUSED",
        note="refused, as the source tool refuses it",
    ),
    _row(
        "header",
        "file for another model",
        _APPROXIMATED,
        "ERK_MODEL_NAME",
        note="read onto the session's model",
    ),
    # -- declarations
    *(
        _row("declaration", f"{kind} declaration")
        for kind in ("REAL", "INTEGER", "LOGICAL", "STRING", "POINT", "COORDINATE")
    ),
    _row("declaration", "RADIATIVE_CASE declaration", note="starts from the defaults"),
    _row("declaration", "PROPERTY declaration"),
    _row("declaration", "CAVITY declaration", note="the name only; its faces need DEFINE_CAVITY"),
    _row("declaration", "CONFIGURATION declaration", note="the name only"),
    _row("declaration", "SPIN declaration", note="the name only"),
    _row("declaration", "BOUNDARY_CONDITION declaration", note="the name only"),
    _row(
        "declaration",
        "declaration of another kind",
        _REFUSED,
        "ERK_DECLARATION_KIND",
        effect=_RESULTS,
        consequence="what uses the symbol is not read",
    ),
    _row(
        "declaration",
        "object given a value in its declaration",
        _REFUSED,
        "ERK_DECLARATION_VALUE",
        effect=_RESULTS,
        consequence="the value is not read",
    ),
    _row(
        "declaration",
        "declaration of a declared name",
        _EXACT,
        "ERK_REDECLARED",
        note="refused, as the source tool refuses it; the first declaration is kept",
    ),
    # -- values and expressions
    _row(
        "expression",
        "value never given",
        _REFUSED,
        "ERK_UNASSIGNED_VALUE",
        effect=_RESULTS,
        consequence="what reads it is not read",
    ),
    _row(
        "expression",
        "expression that cannot be evaluated",
        _REFUSED,
        "ERK_UNRESOLVED_VALUE",
        effect=_RESULTS,
        consequence="what uses it is not read",
    ),
    _row(
        "expression",
        "value of the wrong type",
        _REFUSED,
        "ERK_VALUE_TYPE",
        effect=_RESULTS,
        consequence="the variable keeps what it had",
    ),
    _row(
        "expression",
        "value out of its range",
        _REFUSED,
        "ERK_VALUE_RANGE",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "expression",
        "IN_ECLIPSE",
        note="from the case's orbit, the shadow of the Sun's centre",
    ),
    _row(
        "expression",
        "unknown function",
        _REFUSED,
        "ERK_UNKNOWN_FUNCTION",
        effect=_RESULTS,
        consequence="what uses it is not read",
    ),
    # -- attributes
    *(
        _row("attribute", f"attribute {name}", note="as the argument")
        for name in GENERAL_ATTRIBUTES
    ),
    *(_row("attribute", f"read {name}") for name in GENERAL_ATTRIBUTES),
    *(
        _row("attribute", f"attribute {name}", note=f"as {ACCURACY_ATTRIBUTES[name]}")
        for name in ACCURACY_ATTRIBUTES
    ),
    *(_row("attribute", f"read {name}") for name in ACCURACY_ATTRIBUTES),
    _row(
        "attribute",
        "attribute the source tool refuses",
        _EXACT,
        "ERK_ATTRIBUTE_REFUSED",
        note="refused, as the source tool refuses it (it has no such attribute)",
    ),
    *(
        _row("attribute", f"read {name}", note="from the case's orbit, as the source tool has it")
        for name in ORBIT_ATTRIBUTES
    ),
    *(
        _row(
            "attribute",
            f"read {name}",
            _EXACT,
            "ERK_ATTRIBUTE_REFUSED",
            note="refused, as the source tool refuses it",
        )
        for name in ("ORBIT_POSITIONS", "ORBIT_TIMES", "ORBIT_ANGLES")
    ),
    _row(
        "attribute",
        "orbit value of a case without a mission",
        _REFUSED,
        "ERK_NO_MISSION",
        effect=_RESULTS,
        consequence="what uses it is not read",
    ),
    _row(
        "attribute",
        "attribute assignment",
        _REFUSED,
        "ERK_ATTRIBUTE_NOT_READ",
        effect=_RESULTS,
        consequence="the attribute keeps what it had",
    ),
    _row(
        "attribute",
        "attribute read",
        _REFUSED,
        "ERK_ATTRIBUTE_NOT_READ",
        effect=_RESULTS,
        consequence="what uses it is not read",
    ),
    _row(
        "attribute",
        "result written by assignment",
        _REFUSED,
        "ERK_RESULT_WRITE",
        effect=_RESULTS,
        consequence="the case keeps the results of its calculations",
    ),
    # -- the mission
    *(
        _row("attribute", f"attribute {name}", note="as the argument")
        for name in MISSION_ATTRIBUTES
    ),
    *(_row("attribute", f"read {name}") for name in MISSION_ATTRIBUTES),
    _row(
        "mission",
        "spinning or rotating craft",
        _REFUSED,
        "ERK_SPIN",
        effect=_RESULTS,
        consequence="the case has no mission to build",
    ),
    _row(
        "mission",
        "planet map turning with the planet",
        _REFUSED,
        "ERK_ROTATING_MAP",
        effect=_RESULTS,
        consequence="the case has no mission to build",
    ),
    _row(
        "mission",
        "finite Sun",
        _APPROXIMATED,
        "ERK_FINITE_SUN",
        effect=_RESULTS,
        consequence="a point Sun: no penumbra from the Sun's size in the fluxes",
    ),
    _row(
        "mission",
        "values outside the ranges the source tool gives them",
        _APPROXIMATED,
        "ERK_MISSION_RANGE",
        effect=_RESULTS,
        consequence="used as given; whether the source tool takes them is not established",
    ),
    _row(
        "mission",
        "pointing vectors without an orientation",
        _APPROXIMATED,
        "ERK_ORIENTATION_DEFAULT",
        effect=_RESULTS,
        consequence="the default local orbital frame is kept and the vectors are not used; "
        "whether the source tool does the same is not established",
    ),
    _row(
        "mission",
        "Euler angle from a property without a table",
        _REFUSED,
        "ERK_PROPERTY_UNDEFINED",
        effect=_RESULTS,
        consequence="the angle keeps its value",
    ),
    _row(
        "mission",
        "Euler angle from a property not over time",
        _REFUSED,
        "ERK_PROPERTY_DEPENDENCE",
        effect=_RESULTS,
        consequence="the angle keeps its value",
    ),
    # -- cavities
    _row(
        "cavity",
        "cavity found by rays",
        _REFUSED,
        "ERK_CAVITY_BY_RAYS",
        effect=_RESULTS,
        consequence="the cavity has no faces until a visibility pass exists",
    ),
    _row(
        "cavity",
        "cavity with no element list",
        _REFUSED,
        "ERK_CAVITY_EMPTY",
        effect=_RESULTS,
        consequence="the cavity has no faces",
    ),
    _row(
        "cavity",
        "cavity element the geometry does not hold",
        _REFUSED,
        "ERK_CAVITY_ELEMENT",
        effect=_RESULTS,
        consequence="the element is left out of the cavity",
    ),
    # -- procedures not read, and their failures
    *(
        _row(
            "procedure",
            name,
            _REFUSED,
            "ERK_PROCEDURE_NOT_READ",
            effect=_RESULTS,
            consequence=consequence,
        )
        for name, consequence in LATER_PROCEDURES.items()
    ),
    _row("procedure", "REPORT_*", _NA, "ERK_REPORT_NOT_RUN", note="a text report"),
    _row(
        "procedure",
        "unknown procedure",
        _REFUSED,
        "ERK_UNKNOWN_PROCEDURE",
        effect=_RESULTS,
        consequence="whatever it sets is missing",
    ),
    _row(
        "procedure",
        "orbital calculation on an enclosure case",
        _REFUSED,
        "ERK_ENCLOSURE_CALC_TYPE",
        effect=_RESULTS,
        consequence="the request is not recorded",
    ),
    _row(
        "procedure",
        "albedo flux without its planet flux",
        _EXACT,
        "ERK_ALBEDO_WITHOUT_PLANET",
        note="refused, as the format allows ALBEDO_PDF / ALBEDO_PAF only with PDF / PAF",
    ),
    _row(
        "procedure",
        "validation run",
        _REFUSED,
        "ERK_VALIDATION_RUN",
        effect=_RESULTS,
        consequence="results are made with the case's ray counts, not one ray per face",
    ),
    _row(
        "procedure",
        "cavity selection without a cavity",
        _REFUSED,
        "ERK_CAVITY_SELECTION",
        effect=_RESULTS,
        consequence="the case selects no faces",
    ),
    _row(
        "procedure",
        "property not given to a PROPERTY",
        _REFUSED,
        "ERK_PROPERTY_TARGET",
        effect=_RESULTS,
        consequence="the table is not kept",
    ),
    _row(
        "procedure",
        "property table of the wrong width",
        _REFUSED,
        "ERK_PROPERTY_DATA",
        effect=_RESULTS,
        consequence="the table is not kept",
    ),
    _row(
        "procedure",
        "cyclic property without a period",
        _REFUSED,
        "ERK_PROPERTY_PERIOD",
        effect=_RESULTS,
        consequence="the table is not kept",
    ),
    # -- arguments as bound
    _row(
        "binding",
        "unknown argument",
        _REFUSED,
        "ERK_UNKNOWN_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "missing mandatory argument",
        _REFUSED,
        "ERK_MISSING_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "repeated argument",
        _REFUSED,
        "ERK_REPEATED_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "unnamed argument",
        _REFUSED,
        "ERK_POSITIONAL_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "argument of the wrong type",
        _REFUSED,
        "ERK_ARGUMENT_TYPE",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "option value not in the list",
        _REFUSED,
        "ERK_OPTION_VALUE",
        effect=_RESULTS,
        consequence="the argument is not read; the rest of the call applies",
    ),
    _row(
        "binding",
        "undeclared symbol as argument",
        _REFUSED,
        "ERK_UNKNOWN_SYMBOL",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "argument that cannot be evaluated",
        _REFUSED,
        "ERK_UNEVALUATED_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row("binding", "deprecated argument spelling", _EXACT, "ERK_DEPRECATED_ARGUMENT"),
    _row("binding", "deprecated option value", _EXACT, "ERK_DEPRECATED_OPTION"),
    _row(
        "binding",
        "INTEGER given for a REAL",
        _EXACT,
        "ERK_INTEGER_FOR_REAL",
        note="the whole call is refused, as the source tool refuses it (measured on "
        "DEFINE_MISSION; the same rule is applied to every procedure)",
    ),
)


def _procedure_rows() -> Iterator[CoverageRow]:
    """A row per procedure, argument and option value, made from the signatures."""
    for name, procedure in PROCEDURES.items():
        yield _row("procedure", name)
        for param in procedure.signature.params:
            construct = f"{name}({param.name})"
            yield _OVERRIDES.get(construct) or _row("argument", construct)
            for choice in param.choices:
                construct = f'{name}({param.name}="{choice}")'
                yield _OVERRIDES.get(construct) or _row("option", construct)


def erk_rows() -> list[CoverageRow]:
    """Every row of the radiative-case table, procedures first."""
    return [*_procedure_rows(), *_STATEMENTS]


@lru_cache(maxsize=1)
def erk_table() -> CoverageTable:
    """The radiative-case table, built once."""
    return CoverageTable(erk_rows())
