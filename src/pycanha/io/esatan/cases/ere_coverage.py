"""What the analysis-case reader does with every construct of an ``.ere`` file.

One row per procedure, per argument and per option value of the procedures
it runs, per attribute, per statement and per diagnostic it can give, in the
schema of :mod:`pycanha.io.coverage`.  The rows of the procedures' arguments
and option values are made from their signatures (and, for the options
matched without regard to spaces, from the reader's lists), so a parameter
added to a signature has a row at once; the rest are written here.  The census
test checks the table against the signatures, the attribute lists and every
code the reader can give.

The statuses say what the reader makes of a construct in the analysis-case
specification.  What a thermal model built from the specification then does
with it (a user library, a global file) belongs to that step's rows.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from pycanha.io.coverage import CoverageRow, CoverageTable, Effect, Status

from .ere import (
    ACD_CONTENTS,
    ANALYSIS_ATTRIBUTES,
    FILE_PROCEDURES,
    HF_TYPES,
    PROCEDURES,
    RUN_OPTIONS,
)
from .selections import CONDITION_PROCEDURES, HEAT_LOADS

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

__all__ = ["HAND_OPTIONS", "ere_rows", "ere_table"]

_EXACT = Status.EXACT
_APPROXIMATED = Status.APPROXIMATED
_RECORDED = Status.RECORDED
_REFUSED = Status.REFUSED
_NA = Status.NOT_APPLICABLE
_RESULTS = Effect.RESULTS
_OUTPUT = Effect.OUTPUT
_NONE = Effect.NONE

#: Options the reader matches itself, without regard to case or spaces, by argument.
HAND_OPTIONS: Mapping[str, tuple[str, ...]] = {
    "RUN_ANALYSIS(options)": RUN_OPTIONS,
    "GENERATE_ANALYSIS_FILE(hf_type)": HF_TYPES,
    "GENERATE_ANALYSIS_FILE(acd_file_contents)": ACD_CONTENTS,
    "SET_HF_MULTIPLIER(hf_types)": HF_TYPES,
}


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
        file_kind="ere",
        group=group,
        construct=construct,
        status=status,
        codes=codes,
        effect=effect,
        consequence=consequence,
        note=note,
    )


_STATUS_NOTE = "given 0, as for a call the source tool accepted; a refusal here is reported"

#: Arguments and option values that are not read exactly, by construct.
_OVERRIDES: dict[str, CoverageRow] = {
    row.construct: row
    for row in (
        _row(
            "option",
            'DEFINE_ANALYSIS_CASE(solver="SINDA-G")',
            _REFUSED,
            "ERE_SOLVER",
            effect=_RESULTS,
            consequence="only analysis files for the ESATAN solver are made",
        ),
        _row(
            "option",
            'DEFINE_ANALYSIS_CASE(analysis_case_type="Chained Radiative Cases")',
            _RECORDED,
            "ERE_CASE_TYPE",
            effect=_RESULTS,
            consequence="no products are made from more than one radiative case",
        ),
        _row(
            "option",
            'DEFINE_ANALYSIS_CASE(analysis_case_type="Multiple Radiative Cases")',
            _RECORDED,
            "ERE_CASE_TYPE",
            effect=_RESULTS,
            consequence="no products are made from more than one radiative case",
        ),
        _row(
            "option",
            'DEFINE_ANALYSIS_CASE(analysis_case_type="Wavelength Dependent")',
            _REFUSED,
            "ERE_CASE_TYPE",
            effect=_RESULTS,
            consequence="grey bands are not modelled; the case has no products",
        ),
        _row(
            "argument",
            "DEFINE_ANALYSIS_CASE(thermal_model)",
            _REFUSED,
            "ERE_THERMAL_MODEL",
            effect=_RESULTS,
            consequence="the legacy node mapping is not applied",
        ),
        _row(
            "argument",
            "DEFINE_ANALYSIS_CASE(working_directory)",
            note="absolute as written; relative to the case file's folder",
        ),
        _row(
            "argument",
            "DEFINE_ANALYSIS_CASE(template_file)",
            note="a relative path is taken from the working directory only, as the source "
            "tool does",
        ),
        _row("argument", "DEFINE_ANALYSIS_CASE(initial_condition_time)", note="default 0.0"),
        _row("argument", "DEFINE_ANALYSIS_CASE(error_code)", note=_STATUS_NOTE),
        _row("argument", "DEFINE_PROPERTY(error_code)", note=_STATUS_NOTE),
        _row("argument", "RUN_ANALYSIS(error_code)", note=_STATUS_NOTE),
        _row("argument", "RUN_ANALYSIS(options)", note='default "PreProcess,Solve"'),
        _row("argument", "GENERATE_TEMPLATE(error_code)", note=_STATUS_NOTE),
        _row("argument", "IMPORT_ANALYSIS_CASE_FILE(error_code)", note=_STATUS_NOTE),
        _row("argument", "COPY_FILE(error_code)", note=_STATUS_NOTE),
        _row("argument", "DELETE_FILE(error_code)", note=_STATUS_NOTE),
        _row("argument", "EXPORT_FE_TEMPERATURES(error_code)", note=_STATUS_NOTE),
        _row("argument", "GENERATE_ANALYSIS_FILE(error_code)", note=_STATUS_NOTE),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(title)",
            note="default <model>_<case>, also when DEFINE_ANALYSIS_CASE gives a title of its "
            "own (a run of the source tool); it names the analysis file's model",
        ),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(results)",
            note="not given, none: the analysis file then holds the nodes only, as the source "
            "tool writes it",
        ),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(acd_file)",
            note="default TRUE, as the source tool stores it: the analysis file then keeps "
            "part of the model in the ACD file",
        ),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(hf_type)",
            note='default "S,A,P"; "E" when the one radiative case is an enclosure; "S+A+P" '
            "for SINDA-G",
        ),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(ref_deviation)",
            note="default 0.005 (the stored default of a run)",
        ),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(hf_deviation)",
            note="default 0.005 (the stored default of a run)",
        ),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(environment_temperature)",
            note="default -270.0, in the template's unit; kelvin = as written + the template's "
            "TABS; a time PROPERTY becomes a table in kelvin",
        ),
        _row("argument", "GENERATE_ANALYSIS_FILE(ref_minimum)", note="deprecated; kept"),
        _row("argument", "GENERATE_ANALYSIS_FILE(vf_minimum)", note="deprecated; kept"),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(hf_mf)",
            note="deprecated; kept as the model-wide heat-flux multiplier it stands for",
        ),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(deep_space)",
            note="deprecated; read as environment when that is not given",
        ),
        _row(
            "argument",
            "GENERATE_ANALYSIS_FILE(save_only)",
            note="stores the options without asking for the file",
        ),
    )
}

#: Procedures that are recorded on their case (or on the session), not done.
_PROCEDURE_ROWS: dict[str, CoverageRow] = {
    "RUN_ANALYSIS": _row(
        "procedure", "RUN_ANALYSIS", _RECORDED, note="the analysis is not run by reading"
    ),
    "GENERATE_TEMPLATE": _row(
        "procedure",
        "GENERATE_TEMPLATE",
        _RECORDED,
        effect=_OUTPUT,
        consequence="no template is written; the one at the template path is the one used",
    ),
    "VALIDATE_TEMPLATE": _row(
        "procedure", "VALIDATE_TEMPLATE", _NA, "ERE_NOT_APPLICABLE", note="a check, recorded"
    ),
    "EXPORT_FE_TEMPERATURES": _row(
        "procedure",
        "EXPORT_FE_TEMPERATURES",
        _NA,
        "ERE_NOT_APPLICABLE",
        note="post-processing of results, recorded",
    ),
    "CALCULATE_CONDUCTORS": _row(
        "procedure",
        "CALCULATE_CONDUCTORS",
        _NA,
        "ERE_NOT_APPLICABLE",
        note="conductors are made with the products",
    ),
    **{
        name: _row(
            "procedure",
            name,
            _RECORDED,
            "ERE_FILE_ACTION_NOT_DONE",
            effect=_OUTPUT,
            consequence="the file operation is not done",
        )
        for name in FILE_PROCEDURES
    },
    **{
        name: _row(
            "procedure",
            name,
            _RECORDED,
            note="kept with its arguments for the cases that select it; applied when a "
            "thermal model is built",
        )
        for name in CONDITION_PROCEDURES
    },
}

#: Arguments of the definitions and selections that need a word.
_SELECTION_NOTES: dict[str, CoverageRow] = {
    row.construct: row
    for row in (
        *(
            _row("argument", f"{name}(error_code)", note=_STATUS_NOTE)
            for name in ("TEMPERATURE", "INITIAL_TEMPERATURE", *HEAT_LOADS)
        ),
        *(
            _row("argument", f"{name}(thermostat_type)", note="deprecated; kept")
            for name in HEAT_LOADS
        ),
        _row(
            "argument",
            "SET_BOUNDARY_CONDITION(radiative_case)",
            _REFUSED,
            "ERE_DIRECTED_EMISSION",
            effect=_RESULTS,
            consequence="directed emission is not read",
        ),
        _row(
            "argument",
            "SET_REAL_PARAMETER_VALUE(dynamic)",
            note="recorded; whether the solution may change it is the solver's concern",
        ),
        _row(
            "argument",
            "SET_INTEGER_PARAMETER_VALUE(dynamic)",
            note="recorded; whether the solution may change it is the solver's concern",
        ),
    )
}
_OVERRIDES.update(_SELECTION_NOTES)


#: Rows written by hand: statements, attributes, refusals and diagnostics.
_STATEMENTS = (
    # -- the file as a program
    _row("statement", "INCLUDE", _EXACT, "ERE_INCLUDE_RELOCATED", note="spliced in place"),
    _row("statement", "IF / SWITCH"),
    _row("statement", "FOR / WHILE / REPEAT", note="run until the test ends them"),
    _row("statement", "DELETE"),
    _row(
        "statement",
        "DELETE of a name not declared",
        _NA,
        "ERE_DELETE_UNKNOWN",
        note="the source tool only warns",
    ),
    _row(
        "statement",
        "DELETE of an element",
        _REFUSED,
        "ERE_DELETE_ELEMENT",
        effect=_RESULTS,
        consequence="the element stays",
    ),
    _row("statement", "assignment"),
    _row("statement", "element assignment", note="vectors and matrices, indices from one"),
    _row(
        "statement",
        "element outside the array",
        _REFUSED,
        "ERE_ELEMENT_ASSIGNMENT",
        effect=_RESULTS,
        consequence="the assignment is not read",
    ),
    _row(
        "statement",
        "assignment to an undeclared name",
        _REFUSED,
        "ERE_UNDECLARED",
        effect=_RESULTS,
        consequence="the assignment is not read",
    ),
    _row(
        "statement",
        "assignment to an object",
        _REFUSED,
        "ERE_ASSIGNMENT_TARGET",
        effect=_RESULTS,
        consequence="the object keeps what it had",
    ),
    _row(
        "statement",
        "attribute of an array element",
        _REFUSED,
        "ERE_ELEMENT_ATTRIBUTE",
        effect=_RESULTS,
        consequence="the attribute is not set",
    ),
    _row(
        "statement",
        "user-defined procedure",
        _REFUSED,
        "ERE_USER_PROCEDURE",
        effect=_RESULTS,
        consequence="neither it nor calls to it are run",
    ),
    _row(
        "statement",
        "DEFINE (substitution)",
        _REFUSED,
        "ERE_DEFINE",
        effect=_RESULTS,
        consequence="the symbol is not replaced",
    ),
    _row(
        "statement",
        "geometry statement",
        _REFUSED,
        "ERE_GEOMETRY_STATEMENT",
        effect=_RESULTS,
        consequence="geometry is read from the geometry file only",
    ),
    _row(
        "statement",
        "declaration in a control construct",
        _REFUSED,
        "ERE_DECLARATION_IN_BLOCK",
        effect=_RESULTS,
        consequence="the language does not allow it; it is skipped",
    ),
    _row(
        "statement",
        "test that cannot be evaluated",
        _REFUSED,
        "ERE_TEST_VALUE",
        effect=_RESULTS,
        consequence="the construct is skipped",
    ),
    _row(
        "statement",
        "SWITCH without its arms",
        _REFUSED,
        "ERE_SWITCH_FORM",
        effect=_RESULTS,
        consequence="the SWITCH is skipped",
    ),
    _row(
        "statement",
        "FOR without a test",
        _REFUSED,
        "ERE_LOOP_TEST",
        effect=_RESULTS,
        consequence="the loop is skipped",
    ),
    _row(
        "statement",
        "loop over the iteration limit",
        _REFUSED,
        "ERE_LOOP_LIMIT",
        effect=_RESULTS,
        consequence="the loop is stopped",
    ),
    _row(
        "statement",
        "comment closed twice",
        _REFUSED,
        "ERE_STRAY_COMMENT_END",
        note="the stray terminator is ignored",
    ),
    # -- header
    _row(
        "header",
        "WORKBENCH_V1 header",
        _APPROXIMATED,
        "ERE_DYNAMIC_BINDING",
        effect=_RESULTS,
        consequence="a case keeps the values its variables had at the call, where the source "
        "tool follows later changes",
    ),
    _row(
        "header",
        "file for another model",
        _APPROXIMATED,
        "ERE_MODEL_NAME",
        note="read onto the session's model",
    ),
    # -- declarations
    *(
        _row("declaration", f"{kind} declaration")
        for kind in ("REAL", "INTEGER", "LOGICAL", "STRING", "POINT", "COORDINATE")
    ),
    _row("declaration", "ANALYSIS_CASE declaration", note="starts from the defaults"),
    _row("declaration", "PROPERTY declaration"),
    _row("declaration", "BOUNDARY_CONDITION declaration", note="the name only"),
    _row("declaration", "CAPACITANCE_OVERRIDE declaration", note="the name only"),
    _row("declaration", "CONTACT_ZONE declaration", note="the name only"),
    _row("declaration", "CONDUCTOR declaration", note="the name only"),
    _row(
        "declaration",
        "declaration of another kind",
        _REFUSED,
        "ERE_DECLARATION_KIND",
        effect=_RESULTS,
        consequence="what uses the symbol is not read",
    ),
    _row(
        "declaration",
        "object given a value in its declaration",
        _REFUSED,
        "ERE_DECLARATION_VALUE",
        effect=_RESULTS,
        consequence="the value is not read",
    ),
    _row(
        "declaration",
        "declaration of a declared name",
        _EXACT,
        "ERE_REDECLARED",
        note="refused, the first declaration kept, as the source tool refuses a second "
        "declaration of a radiative case (not measured for an analysis case)",
    ),
    # -- values and expressions
    _row(
        "expression",
        "value never given",
        _REFUSED,
        "ERE_UNASSIGNED_VALUE",
        effect=_RESULTS,
        consequence="what reads it is not read",
    ),
    _row(
        "expression",
        "expression that cannot be evaluated",
        _REFUSED,
        "ERE_UNRESOLVED_VALUE",
        effect=_RESULTS,
        consequence="what uses it is not read",
    ),
    _row(
        "expression",
        "value of the wrong type",
        _REFUSED,
        "ERE_VALUE_TYPE",
        effect=_RESULTS,
        consequence="the variable keeps what it had",
    ),
    _row(
        "expression",
        "value out of its range",
        _REFUSED,
        "ERE_VALUE_RANGE",
        effect=_RESULTS,
        consequence="the argument is not read",
    ),
    _row(
        "expression",
        "VALIDATE_TEMPLATE as a value",
        _REFUSED,
        "ERE_FUNCTION_NOT_READ",
        effect=_RESULTS,
        consequence="what uses the check's answer is not read",
    ),
    _row(
        "expression",
        "unknown function",
        _REFUSED,
        "ERE_UNKNOWN_FUNCTION",
        effect=_RESULTS,
        consequence="what uses it is not read",
    ),
    # -- attributes
    *(
        _row("attribute", f"attribute {name}", note="as the argument")
        for name in ANALYSIS_ATTRIBUTES
    ),
    *(_row("attribute", f"read {name}") for name in ANALYSIS_ATTRIBUTES),
    _row(
        "attribute",
        "attribute assignment",
        _REFUSED,
        "ERE_ATTRIBUTE_NOT_READ",
        effect=_RESULTS,
        consequence="the attribute keeps what it had",
    ),
    _row(
        "attribute",
        "attribute read",
        _REFUSED,
        "ERE_ATTRIBUTE_NOT_READ",
        effect=_RESULTS,
        consequence="what uses it is not read",
    ),
    # -- the case's type and files
    _row(
        "case",
        "case type worked out",
        _APPROXIMATED,
        "ERE_CASE_TYPE_DERIVED",
        note="one radiative case: single; a list: chained with cycles, wavelength-dependent "
        "with a waveband array, multiple otherwise -- how the source tool works out a list "
        "is not established",
    ),
    _row(
        "case",
        "case type without its radiative cases",
        _REFUSED,
        "ERE_CASE_TYPE_ARGUMENTS",
        effect=_RESULTS,
        consequence="the case has no radiative results",
    ),
    _row(
        "case",
        "file not found",
        _RECORDED,
        "ERE_FILE_NOT_FOUND",
        effect=_RESULTS,
        consequence="what reads the file later has nothing",
    ),
    _row(
        "case",
        "files under another root",
        _EXACT,
        "ERE_FILE_RELOCATED",
        note="with relocate_includes: one old-root / new-root pair for the read",
    ),
    _row(
        "case",
        "relative initial-condition file",
        _APPROXIMATED,
        "ERE_RELATIVE_PATH",
        note="looked for in the working directory; the source tool asks for an absolute path",
    ),
    # -- generation options
    _row(
        "generation",
        "results not allowed together",
        _REFUSED,
        "ERE_RESULTS",
        effect=_RESULTS,
        consequence="the case keeps the results it had",
    ),
    _row(
        "generation",
        "ref_averaged FALSE with a positive deviation",
        _EXACT,
        "ERE_DEVIATION_AVERAGE",
        note="read as TRUE, as the source tool does; only a deviation of 0 gives arrays",
    ),
    _row(
        "generation",
        "hf_averaged FALSE",
        _EXACT,
        "ERE_HF_AVERAGED",
        note="read as TRUE: the source tool writes the same file either way",
    ),
    _row(
        "generation",
        "ACD contents with acd_file FALSE",
        _APPROXIMATED,
        "ERE_ACD_CONTENTS",
        note="the contents are kept; no ACD file is expected",
    ),
    _row(
        "generation",
        "deep_space with environment",
        _NA,
        "ERE_DEEP_SPACE",
        note="environment is read",
    ),
    _row(
        "generation",
        "default environment or inactive node",
        _APPROXIMATED,
        "ERE_DEFAULT_NODE_NUMBER",
        note="no geometry read: 99998 / 99999 assumed; with one, the inactive node is the "
        "highest node number plus one (99998 at least) and the environment the next, as the "
        "source tool does; one of the two given alone leaves the other at its default (a run "
        "of the source tool, on a model below 99998)",
    ),
    _row(
        "generation",
        "template TABS not found",
        _APPROXIMATED,
        "ERE_TABS_ASSUMED",
        note="an include of the template's constants was not found; 273.15 assumed",
    ),
    _row(
        "generation",
        "environment under a template TABS other than 273.15",
        _EXACT,
        "ERE_ENVIRONMENT_UNCONVERTED",
        note="written unconverted, as the source tool does; warned, since the case most likely "
        "meant degrees Celsius",
    ),
    _row(
        "generation",
        "environment property without a time table",
        _REFUSED,
        "ERE_ENVIRONMENT_PROPERTY",
        effect=_RESULTS,
        consequence="the case has no environment temperature",
    ),
    _row(
        "generation",
        "environment property step-wise",
        _APPROXIMATED,
        "ERE_ENVIRONMENT_TABLE_FORM",
        effect=_RESULTS,
        consequence="kept as a table; how the source tool writes a step-wise one is not "
        "established (a cyclic one is a table over its own period, as written)",
    ),
    # -- definitions a case selects, and the selections
    _row(
        "selection",
        "BOUNDARY_CONDITION defined in its declaration",
        note="as an assignment after the declaration",
    ),
    _row(
        "selection",
        "CAPACITANCE_OVERRIDE defined in its declaration",
        note="as an assignment after the declaration",
    ),
    _row("selection", "attribute VALUE of a condition", note="the definition's value replaced"),
    _row(
        "selection",
        "deprecated name of a definition",
        _EXACT,
        "ERE_DEPRECATED_PROCEDURE",
        note="TOTAL_HEAT_LOAD, read as TOTAL_AREA_HEAT_LOAD",
    ),
    _row(
        "selection",
        "definition not given to its kind",
        _REFUSED,
        "ERE_CONDITION_TARGET",
        effect=_RESULTS,
        consequence="the definition is not kept",
    ),
    _row(
        "selection",
        "thermostat without its arguments",
        _REFUSED,
        "ERE_THERMOSTAT_ARGUMENTS",
        effect=_RESULTS,
        consequence="the heat load is not kept",
    ),
    _row(
        "selection",
        "override by factors without one factor per element",
        _REFUSED,
        "ERE_OVERRIDE_FACTORS",
        effect=_RESULTS,
        consequence="the override is not kept",
    ),
    _row(
        "selection",
        "override factors unused or not adding up to one",
        _APPROXIMATED,
        "ERE_OVERRIDE_FACTORS_KEPT",
        note="kept as given",
    ),
    _row(
        "selection",
        "selection without one case",
        _REFUSED,
        "ERE_SELECTION_TARGET",
        effect=_RESULTS,
        consequence="nothing is selected, or it is read for the analysis case",
    ),
    _row(
        "selection",
        "selected definition never defined",
        _REFUSED,
        "ERE_SELECTION_UNDEFINED",
        effect=_RESULTS,
        consequence="the case has nothing to apply",
    ),
    _row(
        "selection",
        "case value for a vector or a matrix",
        _REFUSED,
        "ERE_PARAMETER_VARIABLE",
        effect=_RESULTS,
        consequence="the variable keeps its model value in the case",
    ),
    _row(
        "selection",
        "case value taken back that was never given",
        _REFUSED,
        "ERE_PARAMETER_NOT_SET",
        note="nothing changes",
    ),
    # -- loading a case (load_case)
    _row(
        "load",
        "property environment applied to the geometry",
        _EXACT,
        "ERE_PROP_ENV_APPLIED",
        note="the opticals with a row of the radiative case's prop_env take it",
    ),
    _row(
        "load",
        "property environment not applied",
        _APPROXIMATED,
        "ERE_PROP_ENV_NOT_APPLIED",
        effect=_RESULTS,
        consequence="the geometry keeps its default optical rows",
    ),
    # -- the analysis file the source tool generated (products="esatan")
    _row(
        "products",
        "analysis file differing from the case",
        _APPROXIMATED,
        "ERE_DECK_DIFFERS",
        effect=_RESULTS,
        consequence="the thermal model is the file's, generated from another state of the case",
    ),
    _row(
        "products",
        "analysis file check not made",
        _NA,
        "ERE_DECK_NOT_CHECKED",
        note="the file is read as it is; what cannot be compared yet is named",
    ),
    # -- procedures not read, and their failures
    _row(
        "procedure",
        "legacy thermal-model procedure",
        _REFUSED,
        "ERE_LEGACY_PROCEDURE",
        effect=_RESULTS,
        consequence="what it sets is missing",
    ),
    _row(
        "procedure",
        "fluid boundary condition",
        _REFUSED,
        "ERE_FLUID_CONDITION",
        effect=_RESULTS,
        consequence="fluid networks are not modelled",
    ),
    _row("procedure", "REPORT_*", _NA, "ERE_REPORT_NOT_RUN", note="a text report"),
    _row(
        "procedure",
        "unknown procedure",
        _REFUSED,
        "ERE_UNKNOWN_PROCEDURE",
        effect=_RESULTS,
        consequence="whatever it sets is missing",
    ),
    _row(
        "procedure",
        "run option not in the list",
        _REFUSED,
        "ERE_RUN_OPTION",
        effect=_OUTPUT,
        consequence="the run is not recorded",
    ),
    _row(
        "procedure",
        "property not given to a PROPERTY",
        _REFUSED,
        "ERE_PROPERTY_TARGET",
        effect=_RESULTS,
        consequence="the table is not kept",
    ),
    _row(
        "procedure",
        "property table of the wrong width",
        _REFUSED,
        "ERE_PROPERTY_DATA",
        effect=_RESULTS,
        consequence="the table is not kept",
    ),
    _row(
        "procedure",
        "cyclic property without a period",
        _REFUSED,
        "ERE_PROPERTY_PERIOD",
        effect=_RESULTS,
        consequence="the table is not kept",
    ),
    # -- arguments as bound
    _row(
        "binding",
        "unknown argument",
        _REFUSED,
        "ERE_UNKNOWN_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "missing mandatory argument",
        _REFUSED,
        "ERE_MISSING_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "repeated argument",
        _REFUSED,
        "ERE_REPEATED_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "unnamed argument",
        _REFUSED,
        "ERE_POSITIONAL_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "argument of the wrong type",
        _REFUSED,
        "ERE_ARGUMENT_TYPE",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "option value not in the list",
        _REFUSED,
        "ERE_OPTION_VALUE",
        effect=_RESULTS,
        consequence="the argument is not read; the rest of the call applies",
    ),
    _row(
        "binding",
        "undeclared symbol as argument",
        _REFUSED,
        "ERE_UNKNOWN_SYMBOL",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row(
        "binding",
        "argument that cannot be evaluated",
        _REFUSED,
        "ERE_UNEVALUATED_ARGUMENT",
        effect=_RESULTS,
        consequence="the call is not applied",
    ),
    _row("binding", "deprecated argument spelling", _EXACT, "ERE_DEPRECATED_ARGUMENT"),
    _row("binding", "deprecated option value", _EXACT, "ERE_DEPRECATED_OPTION"),
    _row(
        "binding",
        "INTEGER given for a REAL",
        _EXACT,
        "ERE_INTEGER_FOR_REAL",
        note="the whole call is refused, as the source tool refuses it in a radiative-case "
        "file; not measured in an analysis-case file",
    ),
)


def _procedure_rows() -> Iterator[CoverageRow]:
    """A row per procedure, argument and option value, made from the signatures."""
    for name, procedure in PROCEDURES.items():
        yield _PROCEDURE_ROWS.get(name) or _row("procedure", name)
        for param in procedure.signature.params:
            construct = f"{name}({param.name})"
            yield _OVERRIDES.get(construct) or _row("argument", construct)
            options = param.choices or HAND_OPTIONS.get(construct, ())
            for choice in options:
                construct = f'{name}({param.name}="{choice}")'
                yield _OVERRIDES.get(construct) or _row("option", construct)


def ere_rows() -> list[CoverageRow]:
    """Every row of the analysis-case table, procedures first."""
    return [*_procedure_rows(), *_STATEMENTS]


@lru_cache(maxsize=1)
def ere_table() -> CoverageTable:
    """The analysis-case table, built once."""
    return CoverageTable(ere_rows())
