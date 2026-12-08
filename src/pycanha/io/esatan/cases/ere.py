"""Read an ESATAN analysis-case file (``.ere``) onto a model's session.

An analysis-case file declares analysis cases and sets them up: which
radiative cases their results come from, which template and working folder
they use, then what the source tool is asked to do with them -- generate the
analysis file, run the analysis.  The file is a program like the radiative-case
file: a status variable guards what follows, and a case is deleted before it
is defined again.  It is run as written, through the language interpreter, on
the :class:`~.session.WorkbenchSession` the model's geometry and radiative-case
files were read onto, so a case names its radiative case by symbol.

Each analysis case is an attribute store over its defaults
(:mod:`.analysis`): a procedure sets the attributes it is given and leaves the
rest, and an attribute set on its own (``ac.TEMPLATE_FILE = ...``) is the same
as giving it to the procedure.  When the read ends, the files each case names
are looked for (:mod:`.files`).  What the file asks the source tool to do --
run the analysis, write a template, copy a file -- is recorded, never done.

The coverage table (:mod:`.ere_coverage`) lists each construct with what is
done with it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pycanha.io.coverage import CoverageTally

from ..includes import IncludeResolver
from ..lang import ast
from ..lang.diagnostics import DiagnosticCollector
from ..lang.interpreter import Interpreter
from ..lang.parser import INCLUDE_SUFFIXES, parse_file
from ..lang.signatures import ArgType, Binding, Param, Reference, Signature, bind
from .analysis import CASE_TYPES, AnalysisCaseState, RecordedAction
from .erk import PROCEDURES as ERK_PROCEDURES
from .executor import CaseExecutor, Procedure, ReportedError, tally_structure
from .files import FileLocator, case_files, written_paths
from .session import CaseFileRead, WorkbenchSession

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from pycanha.io.diagnostics import Diagnostic

    from ..lang.evaluate import Value
    from .analysis import CaseFile

__all__ = [
    "ANALYSIS_ATTRIBUTES",
    "FILE_PROCEDURES",
    "LATER_PROCEDURES",
    "LEGACY_PROCEDURES",
    "PROCEDURES",
    "RUN_OPTIONS",
    "read_esatan_ere",
]

_STRING = ArgType.STRING
_INTEGER = ArgType.INTEGER
_REAL = ArgType.REAL
_LOGICAL = ArgType.LOGICAL

_CASE = Param(name="analysis_case", type=ArgType.SYMBOL, required=True, kinds=("ANALYSIS_CASE",))
_STATUS = Param(name="error_code", type=ArgType.OUT_INTEGER)

DEFINE_ANALYSIS_CASE = Signature(
    "DEFINE_ANALYSIS_CASE",
    (
        _CASE,
        Param(name="title", type=_STRING),
        Param(name="description", type=_STRING),
        Param(name="solver", type=_STRING, choices=("ESATAN", "SINDA-G")),
        Param(name="analysis_case_type", type=_STRING, choices=CASE_TYPES),
        Param(name="radiative_case", type=ArgType.SYMBOL, kinds=("RADIATIVE_CASE",)),
        Param(name="radiative_cases", type=ArgType.SYMBOL_LIST, kinds=("RADIATIVE_CASE",)),
        Param(name="wavebandarray", type=ArgType.REALS),
        Param(name="cycles", type=ArgType.INTEGER_LIST),
        Param(name="end_point_results", type=ArgType.LOGICAL_LIST),
        Param(name="thermal_model", type=_STRING),
        Param(name="working_directory", type=_STRING),
        Param(name="template_file", type=_STRING),
        Param(name="analysis_file", type=_STRING),
        Param(name="global_file", type=_STRING),
        Param(name="elemuser_file", type=_STRING, deprecated=True),
        Param(name="usrlib_file", type=_STRING, deprecated=True),
        Param(name="link_libs", type=ArgType.NAMES),
        Param(name="usrnod_file", type=_STRING, deprecated=True),
        Param(name="user_files", type=ArgType.NAMES),
        Param(name="fluid_property_lib", type=_STRING),
        Param(name="initial_condition_file", type=_STRING),
        Param(name="initial_condition_time", type=_REAL),
        _STATUS,
    ),
)

#: What ``RUN_ANALYSIS`` may be asked to do, in the spelling the language uses;
#: matched without regard to case or spaces.
RUN_OPTIONS = (
    "PreProcess,Solve",
    "PreProcess",
    "Solve",
    "GenerateFortran",
    "Compile&Link",
    "RunSolution",
    "RunParametricSolution",
    "ExpandInclude",
)

RUN_ANALYSIS = Signature(
    "RUN_ANALYSIS",
    (
        _CASE,
        Param(name="options", type=_STRING),
        Param(name="file", type=_STRING),
        _STATUS,
    ),
)

GENERATE_TEMPLATE = Signature(
    "GENERATE_TEMPLATE",
    (
        _CASE,
        Param(name="submodel_files", type=_LOGICAL),
        Param(name="maxmin", type=_LOGICAL),
        Param(name="execution_file", type=_STRING, deprecated=True),
        Param(name="execution_block", type=_STRING),
        Param(name="output_block", type=_STRING),
        _STATUS,
    ),
)

VALIDATE_TEMPLATE = Signature("VALIDATE_TEMPLATE", (_CASE,))

IMPORT_ANALYSIS_CASE_FILE = Signature(
    "IMPORT_ANALYSIS_CASE_FILE",
    (
        _CASE,
        Param(name="source_file_path", type=_STRING, required=True),
        Param(name="destination_file_name", type=_STRING),
        _STATUS,
    ),
)

COPY_FILE = Signature(
    "COPY_FILE",
    (
        Param(name="source", type=_STRING, required=True),
        Param(name="destination", type=_STRING, required=True),
        _STATUS,
    ),
)

DELETE_FILE = Signature("DELETE_FILE", (Param(name="file", type=_STRING, required=True), _STATUS))

EXPORT_FE_TEMPERATURES = Signature(
    "EXPORT_FE_TEMPERATURES",
    (
        Param(name="esatan_results_file", type=_STRING, required=True),
        Param(name="fe_results_file", type=_STRING, required=True),
        Param(name="fe_model", type=ArgType.SYMBOL, required=True, kinds=("GEOMETRY",)),
        Param(name="time_step", type=_REAL),
        Param(name="start_time", type=_REAL),
        Param(name="end_time", type=_REAL),
        _STATUS,
    ),
)

CALCULATE_CONDUCTORS = Signature("CALCULATE_CONDUCTORS", ())

#: Attributes of an analysis case that may be set or read on their own, and
#: the argument of DEFINE_ANALYSIS_CASE each one is.
ANALYSIS_ATTRIBUTES: Mapping[str, str] = {
    "TITLE": "title",
    "DESCRIPTION": "description",
    "SOLVER": "solver",
    "RAD_CASE": "radiative_case",
    "RADIATIVE_CASES": "radiative_cases",
    "CYCLES": "cycles",
    "END_POINT_RESULT": "end_point_results",
    "THERMAL_MODEL": "thermal_model",
    "WORKING_DIRECTORY": "working_directory",
    "TEMPLATE_FILE": "template_file",
    "GLOBAL_FILE": "global_file",
    "USER_FILES": "user_files",
    "FLUID_PROPERTY_LIB": "fluid_property_lib",
    "ANALYSIS_FILE": "analysis_file",
    "ELEMUSER_FILE": "elemuser_file",
    "USRLIB_FILE": "usrlib_file",
    "USRNOD_FILE": "usrnod_file",
}

#: Procedures of an analysis-case file that are named but not read yet, with
#: what is missing without them.
LATER_PROCEDURES: Mapping[str, str] = {
    "GENERATE_ANALYSIS_FILE": "the case has no options for its analysis file",
    "SET_BOUNDARY_CONDITION": "the boundary condition is not tied to the case",
    "SET_CAPACITANCE_OVERRIDE": "the capacitance override is not tied to the case",
    "SET_CONTACT_ZONE": "the contact zone keeps its default inclusion",
    "SET_USER_DEFINED_CONDUCTOR": "the conductor keeps its default inclusion",
    "SET_HF_MULTIPLIER": "the case's heat fluxes are not scaled",
    "UNSET_HF_MULTIPLIERS": "the case's heat-flux multipliers are not cleared",
    "SET_REAL_PARAMETER_VALUE": "the variable keeps its model value in the case",
    "SET_INTEGER_PARAMETER_VALUE": "the variable keeps its model value in the case",
    "UNSET_REAL_PARAMETER_VALUE": "the case's value of the variable is not cleared",
    "UNSET_INTEGER_PARAMETER_VALUE": "the case's value of the variable is not cleared",
}

#: Procedures of the legacy thermal-model interface and of outputs made
#: without an analysis case, which this reader does not read.
LEGACY_PROCEDURES = frozenset(
    {
        "BEGIN_THERMAL_MODEL",
        "END_THERMAL_MODEL",
        "DELETE_THERMAL_MODEL",
        "MERGE_NODES",
        "MERGE_NODES_TO_PRIMITIVE",
        "DEFINE_SUBMODEL",
        "ESATAN_OUTPUT",
        "RUN_ESATAN",
        "DEFINE_HF_OUTPUT",
        "DEFINE_REF_OUTPUT",
        "DEFINE_TRANS_HF_OUTPUT",
        "DEFINE_TRANS_REF_OUTPUT",
        "DEFINE_VF_OUTPUT",
        "OUTPUT_MODEL",
    }
)

#: Boundary conditions on fluid networks, which this reader does not read.
FLUID_PROCEDURES = frozenset(
    {"PRESSURE", "INITIAL_PRESSURE", "VAPOUR_QUALITY", "INITIAL_VAPOUR_QUALITY", "MASS_SOURCE"}
)


class _EreExecutor(CaseExecutor):
    """The analysis-case file's statements, on a session."""

    object_kinds = frozenset(
        {
            "ANALYSIS_CASE",
            "PROPERTY",
            "BOUNDARY_CONDITION",
            "CAPACITANCE_OVERRIDE",
            "CONTACT_ZONE",
            "CONDUCTOR",
        }
    )

    def __init__(
        self,
        session: WorkbenchSession,
        diagnostics: DiagnosticCollector,
        tally: CoverageTally,
        *,
        prefix: str,
        procedures: Mapping[str, Procedure],
    ) -> None:
        super().__init__(session, diagnostics, tally, prefix=prefix, procedures=procedures)
        self.touched: dict[str, None] = {}
        """The analysis cases this read defined or changed, in order."""

    def declare_object(self, statement: ast.Declaration) -> None:
        name = statement.name
        if statement.kind.upper() == "ANALYSIS_CASE":
            self.session.analysis_cases[name] = AnalysisCaseState(
                name, source=statement.source, line=statement.line
            )
            self.touched[name] = None
        if statement.init is not None:
            self.unsupported(
                "DECLARATION_VALUE",
                f"{statement.kind} {name} is given a value in its declaration, which is not read",
                statement.line,
            )

    def delete_object(self, name: str) -> None:
        self.session.analysis_cases.pop(name, None)
        self.session.properties.pop(name, None)
        self.touched.pop(name, None)

    # -- attributes ------------------------------------------------------------

    def write_attribute(self, statement: ast.Assignment) -> None:
        target = statement.target
        line = statement.line
        state = self.session.analysis_cases.get(target.name)
        attribute = ".".join(target.path[1:]).upper()
        param = ANALYSIS_ATTRIBUTES.get(attribute)
        if state is None or param is None or target.subscript:
            super().write_attribute(statement)
            return
        self.met(f"attribute {attribute}", line)
        call = ast.Call(
            DEFINE_ANALYSIS_CASE.name,
            {
                "analysis_case": ast.Ref((target.name,), line=line, source=statement.source),
                param: statement.value,
            },
            line=line,
            source=statement.source,
        )
        binding = bind(DEFINE_ANALYSIS_CASE, call, self, self.diagnostics, prefix=self.prefix)
        if binding.complete:
            _define_analysis_case(self, binding, call, None)

    def read_attribute(self, ref: ast.Ref, line: int) -> Value:
        state = self.session.analysis_cases.get(ref.name)
        attribute = ".".join(ref.path[1:]).upper()
        param = ANALYSIS_ATTRIBUTES.get(attribute)
        if state is not None and param is not None:
            self.met(f"read {attribute}", line)
            value = state.value(param.upper())
            if isinstance(value, str | int | float | bool):
                return value
            if isinstance(value, tuple) and all(isinstance(item, str) for item in value):
                return tuple(item for item in value if isinstance(item, str))
            self.unsupported(
                "ATTRIBUTE_NOT_READ",
                f"{'.'.join(ref.path)} names symbols or has no value, which an expression "
                "cannot hold; what uses it is not read",
                line,
            )
            raise ReportedError(".".join(ref.path))
        return super().read_attribute(ref, line)

    def call_function(self, call: ast.Call, line: int) -> Value:
        if call.name.upper() == "VALIDATE_TEMPLATE":
            self.met("VALIDATE_TEMPLATE as a value", line)
            self.unsupported(
                "FUNCTION_NOT_READ",
                "VALIDATE_TEMPLATE is not evaluated: the template's tags are not checked; what "
                "uses its answer is not read",
                line,
            )
            raise ReportedError(call.name)
        return super().call_function(call, line)

    def unknown_procedure(self, call: ast.Call) -> None:
        name = call.name.upper()
        if name in LATER_PROCEDURES:
            self.met(name, call.line)
            self.unsupported(
                "PROCEDURE_NOT_READ",
                f"{call.name} is not read; {LATER_PROCEDURES[name]}",
                call.line,
            )
        elif name in LEGACY_PROCEDURES:
            self.met("legacy thermal-model procedure", call.line)
            self.unsupported(
                "LEGACY_PROCEDURE",
                f"{call.name} belongs to the legacy thermal-model interface, which is not read; "
                "what it sets is missing",
                call.line,
            )
        elif name in FLUID_PROCEDURES:
            self.met("fluid boundary condition", call.line)
            self.unsupported(
                "FLUID_CONDITION",
                f"{call.name} is a boundary condition on a fluid network, which is not read",
                call.line,
            )
        elif name.startswith("REPORT_"):
            self.met("REPORT_*", call.line)
            self.info(
                "REPORT_NOT_RUN", f"{call.name} writes a report, which is not made", call.line
            )
        else:
            super().unknown_procedure(call)


def _case(executor: CaseExecutor, binding: Binding) -> AnalysisCaseState | None:
    """The analysis case a bound call names; None (reported) when it was not declared here."""
    named = binding.get("analysis_case")
    if not isinstance(named, Reference):
        return None
    return executor.session.analysis_cases.get(named.name)


def _touch(executor: CaseExecutor, name: str) -> None:
    if isinstance(executor, _EreExecutor):
        executor.touched[name] = None


# -- procedure handlers -----------------------------------------------------------


def _define_analysis_case(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    state = _case(executor, binding)
    if state is None:
        return
    line = call.line
    time = binding.get("initial_condition_time")
    if isinstance(time, float) and time < 0.0:
        executor.error(
            "VALUE_RANGE",
            f"initial_condition_time = {time} is negative; it is not read",
            line,
        )
        del binding.arguments["initial_condition_time"]
    for name, argument in binding.arguments.items():
        if name in ("analysis_case", "error_code"):
            continue
        state.set(name.upper(), argument.value, expr=argument.expr, source=call.source, line=line)
    _touch(executor, state.name)
    if binding.get("solver") == "SINDA-G":
        executor.unsupported(
            "SOLVER",
            'solver = "SINDA-G" is read, but only analysis files for the ESATAN solver are '
            "made; the case has no products",
            line,
        )
    if "thermal_model" in binding:
        executor.unsupported(
            "THERMAL_MODEL",
            "thermal_model names a legacy node and sub-model mapping, which is not read; the "
            "nodes keep the numbers the geometry gives",
            line,
        )
    _check_case_type(executor, state, line)


def _check_case_type(executor: CaseExecutor, state: AnalysisCaseState, line: int) -> None:
    """Report a case type the reader cannot make, or one the case's attributes contradict."""
    case_type, given = state.case_type()
    if not given and state.get("RADIATIVE_CASE") is not None:
        executor.info(
            "CASE_TYPE_DERIVED",
            f'analysis_case_type is not given; read as "{case_type}" from the arguments given',
            line,
        )
    elif not given and state.get("RADIATIVE_CASES") is not None:
        executor.warning(
            "CASE_TYPE_DERIVED",
            f'analysis_case_type is not given; read as "{case_type}" from the arguments given '
            "(how the source tool works it out is not established)",
            line,
        )
    if case_type == "Single Radiative Case" and state.get("RADIATIVE_CASE") is None:
        executor.error(
            "CASE_TYPE_ARGUMENTS",
            "a single-radiative-case analysis names no radiative_case; it has no radiative results",
            line,
        )
    elif case_type in ("Chained Radiative Cases", "Multiple Radiative Cases"):
        if state.get("RADIATIVE_CASES") is None:
            executor.error(
                "CASE_TYPE_ARGUMENTS",
                f'"{case_type}" names no radiative_cases; it has no radiative results',
                line,
            )
        executor.unsupported(
            "CASE_TYPE",
            f'analysis_case_type = "{case_type}" is recorded with its radiative cases, but no '
            "products are made from more than one radiative case",
            line,
        )
    elif case_type == "Wavelength Dependent":
        executor.unsupported(
            "CASE_TYPE",
            'analysis_case_type = "Wavelength Dependent" is not read: grey bands are not '
            "modelled; the case has no products",
            line,
        )


def _record(executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None) -> None:
    """Record what the call asks to be done with a case."""
    state = _case(executor, binding)
    arguments = {
        name: argument.value
        for name, argument in binding.arguments.items()
        if name not in ("analysis_case", "error_code")
    }
    action = RecordedAction(
        procedure=call.name.upper(),
        arguments=arguments,
        analysis_case=state.name if state is not None else None,
        version=state.version if state is not None else 0,
        source=call.source,
        line=call.line,
    )
    if state is not None:
        state.record(action)
    else:
        executor.session.actions.append(action)


def _run_analysis(
    executor: CaseExecutor, binding: Binding, call: ast.Call, target: str | None
) -> None:
    options = binding.get("options")
    if isinstance(options, str):
        chosen = _run_option(options)
        if chosen is None:
            executor.error(
                "RUN_OPTION",
                f'RUN_ANALYSIS: options = "{options}" is not one of '
                + ", ".join(f'"{option}"' for option in RUN_OPTIONS)
                + "; the run is not recorded",
                call.line,
            )
            return
        executor.met(f'RUN_ANALYSIS(options="{chosen}")', call.line)
        binding.arguments["options"] = replace(binding.arguments["options"], value=chosen)
    _record(executor, binding, call, target)


def _run_option(written: str) -> str | None:
    key = "".join(written.split()).upper()
    return next((option for option in RUN_OPTIONS if option.upper() == key), None)


def _file_action(
    executor: CaseExecutor, binding: Binding, call: ast.Call, target: str | None
) -> None:
    executor.info(
        "FILE_ACTION_NOT_DONE",
        f"{call.name} is recorded, not done: no file is copied, imported or deleted",
        call.line,
    )
    _record(executor, binding, call, target)


def _not_applicable(
    executor: CaseExecutor, binding: Binding, call: ast.Call, target: str | None
) -> None:
    executor.info(
        "NOT_APPLICABLE",
        f"{call.name} has nothing to do in a read: it is recorded only",
        call.line,
    )
    _record(executor, binding, call, target)


#: The procedures this reader runs.
PROCEDURES: Mapping[str, Procedure] = {
    "DEFINE_ANALYSIS_CASE": Procedure(DEFINE_ANALYSIS_CASE, _define_analysis_case),
    "DEFINE_PROPERTY": ERK_PROCEDURES["DEFINE_PROPERTY"],
    "RUN_ANALYSIS": Procedure(RUN_ANALYSIS, _run_analysis),
    "GENERATE_TEMPLATE": Procedure(GENERATE_TEMPLATE, _record),
    "VALIDATE_TEMPLATE": Procedure(VALIDATE_TEMPLATE, _not_applicable),
    "IMPORT_ANALYSIS_CASE_FILE": Procedure(IMPORT_ANALYSIS_CASE_FILE, _file_action),
    "COPY_FILE": Procedure(COPY_FILE, _file_action),
    "DELETE_FILE": Procedure(DELETE_FILE, _file_action),
    "EXPORT_FE_TEMPERATURES": Procedure(EXPORT_FE_TEMPERATURES, _not_applicable),
    "CALCULATE_CONDUCTORS": Procedure(CALCULATE_CONDUCTORS, _not_applicable),
}

#: The procedures that are recorded, not done, and what is lost by that.
FILE_PROCEDURES = frozenset({"IMPORT_ANALYSIS_CASE_FILE", "COPY_FILE", "DELETE_FILE"})


def read_esatan_ere(
    path: str | Path,
    *,
    session: WorkbenchSession | None = None,
    strict: bool = False,
    on_diagnostic: Callable[[Diagnostic], None] | None = None,
    relocate_includes: bool = False,
) -> CaseFileRead:
    """Read an analysis-case file onto *session* (a new, empty one when None).

    Read the model's geometry and radiative cases first
    (:func:`~.session.read_erg_session`, :func:`~.erk.read_esatan_erk`):
    an analysis case names its radiative case by symbol.  With
    *relocate_includes*, the includes and the files the analysis cases name
    are looked for under the folder of this file when they are not where
    they say (:mod:`.files`).  With *strict*, the first construct this reader
    refuses, or reads wrongly, raises; otherwise every one is reported and the
    read goes on.  The tally counts every construct met, for the coverage
    report.
    """
    from .ere_coverage import ere_table  # noqa: PLC0415 -- the table imports this module

    if session is None:
        session = WorkbenchSession()
    collector = DiagnosticCollector(
        source=str(path),
        strict=strict,
        operation="Read ESATAN analysis cases",
        on_diagnostic=on_diagnostic,
    )
    tally = CoverageTally(ere_table(), "ere")

    def relocated(old: str, new: Path) -> None:
        collector.info("ERE_INCLUDE_RELOCATED", f"includes under '{old}' are read from '{new}'")

    resolver = IncludeResolver(
        path, relocate=relocate_includes, suffixes=INCLUDE_SUFFIXES, on_relocated=relocated
    )
    parsed = parse_file(path, collector=collector, resolver=resolver, prefix="ERE")
    executor = _EreExecutor(session, collector, tally, prefix="ERE", procedures=PROCEDURES)
    _check_header(parsed, session, executor)
    tally_structure(parsed.statements, executor)
    Interpreter(executor, collector, prefix="ERE").run(parsed.statements)
    collector.current_source = None
    _find_files(executor, path, relocate=relocate_includes)
    session.files.append(str(path))
    collector.report()
    return CaseFileRead(session, collector, tally)


def _find_files(executor: _EreExecutor, path: str | Path, *, relocate: bool) -> None:
    """Look for the files of every analysis case the read defined or changed."""
    states = [
        executor.session.analysis_cases[name]
        for name in executor.touched
        if name in executor.session.analysis_cases
    ]
    written = [raw for state in states for raw in written_paths(state)]
    locator = FileLocator(path, relocate=relocate, written=written)
    if locator.pair is not None:
        executor.info(
            "FILE_RELOCATED",
            f"the files the analysis cases name under '{locator.label}' are looked for under "
            f"'{locator.pair[1]}'",
            0,
        )

    def missing(item: CaseFile) -> None:
        executor.diagnostics.warning(
            "ERE_FILE_NOT_FOUND",
            f"{item.role} '{item.written}' is not found"
            + (
                f" (looked for at '{item.path}')"
                if item.path is not None
                else " (a relative path in the source tool's own working folder, not looked up)"
            )
            + "; what reads it later has nothing",
            line=item.line,
            source=item.source or None,
        )

    def relative(item: CaseFile) -> None:
        executor.diagnostics.warning(
            "ERE_RELATIVE_PATH",
            f"initial_condition_file '{item.written}' is not an absolute path, which the source "
            "tool asks for; it is looked for in the working directory",
            line=item.line,
            source=item.source or None,
        )

    for state in states:
        state.files = case_files(state, locator, missing=missing, relative=relative)


def _check_header(parsed: ast.ModelFile, session: WorkbenchSession, executor: CaseExecutor) -> None:
    """The model the file belongs to, and how its values bind."""
    if not session.model_name:
        session.model_name = parsed.name
    elif parsed.name and parsed.name != session.model_name:
        executor.warning(
            "MODEL_NAME",
            f"the file is for model '{parsed.name}' and is read onto '{session.model_name}'",
            parsed.line,
        )
    if "WORKBENCH_V1" in (marker.upper() for marker in parsed.markers):
        executor.met("WORKBENCH_V1 header", parsed.line)
        executor.warning(
            "DYNAMIC_BINDING",
            "the header asks for bound values (WORKBENCH_V1): a case follows later changes of "
            "the variables it was given; here it keeps their values at the call",
            parsed.line,
        )
