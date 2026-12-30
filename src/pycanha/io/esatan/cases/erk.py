"""Read an ESATAN radiative-case file (``.erk``) onto a model's session.

A radiative-case file declares radiative cases and sets them up with
procedures -- the case's general settings, its accuracy, its mission -- or
attribute by attribute (``rc.TITLE = "..."``), then asks for calculations.
The file is a program: a loop over the orbit positions asks for the fluxes
of each, and a status variable guards what follows.  It is run as written,
through the language interpreter, on a :class:`~.session.WorkbenchSession`
that may already hold the model's geometry, so a case can use a matrix or a
property the geometry file declared.

This reader keeps each case as an attribute store over the defaults
(:mod:`.specs`): a procedure sets the attributes it is given and leaves the
rest, so several calls accumulate, and setting an attribute on its own is the
same as giving it to its procedure.  The calculations asked for are recorded
with the case's attribute version, not run.

Read here: radiative-case and property declarations, ``DEFINE_RADIATIVE_CASE``,
``DEFINE_ACCURACY``, ``DEFINE_PROPERTY``, ``CALCULATE``, the general
attributes, values and control flow.  The mission, cavities and the
attributes and functions an orbit answers (the number of positions, the
eclipse test) are named and refused, as is everything else the file holds
that this reader does not read; the coverage table
(:mod:`.erk_coverage`) lists each construct with what is done with it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pycanha.io.coverage import CoverageTable, CoverageTally

from ..includes import IncludeResolver
from ..lang import ast
from ..lang.diagnostics import DiagnosticCollector
from ..lang.interpreter import Interpreter
from ..lang.parser import INCLUDE_SUFFIXES, parse_file
from ..lang.signatures import (
    ArgType,
    Binding,
    BoundArgument,
    Matrix,
    Param,
    Reference,
    Signature,
    bind,
)
from .cavities import DEFINE_CAVITY, GEOMETRY_REFERENCE_KINDS, CavitySpec, reference_base
from .executor import CaseExecutor, Procedure, ReportedError, names_read, tally_structure
from .mission import DEFINE_MISSION, MISSION_ATTRIBUTES, MissionNotReadError
from .session import CaseFileRead, WorkbenchSession
from .specs import CalculationRequest, PropertySpec, RadiativeCaseState

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from pycanha import orbit as orb
    from pycanha.io.diagnostics import Diagnostic

    from ..lang.evaluate import Value
    from ..lang.signatures import Bound
    from .mission import MissionSpec

__all__ = [
    "ACCURACY_ATTRIBUTES",
    "CALC_TYPES",
    "GENERAL_ATTRIBUTES",
    "LATER_PROCEDURES",
    "ORBIT_ATTRIBUTES",
    "PROCEDURES",
    "REFUSED_ATTRIBUTES",
    "RESULT_ATTRIBUTES",
    "read_esatan_erk",
]

_STRING = ArgType.STRING
_INTEGER = ArgType.INTEGER
_REAL = ArgType.REAL
_LOGICAL = ArgType.LOGICAL

#: The calculations CALCULATE may ask for.
CALC_TYPES = (
    "VF",
    "REF",
    "PDF",
    "ALBEDO_PDF",
    "SDF",
    "UV_EDF",
    "PAF",
    "ALBEDO_PAF",
    "SAF",
    "UV_EAF",
)

#: Calculations an enclosure case may ask for.
_ENCLOSURE_CALC_TYPES = frozenset({"VF", "REF", "UV_EDF", "UV_EAF"})

#: Calculations of directed emission, which needs emitters this reader does not read.
_EMISSION_CALC_TYPES = frozenset({"UV_EDF", "UV_EAF"})

_CASE = Param(name="radiative_case", type=ArgType.SYMBOL, required=True, kinds=("RADIATIVE_CASE",))
_STATUS = Param(name="error_code", type=ArgType.OUT_INTEGER)


def _by_criticality(stem: str, kind: ArgType) -> tuple[Param, ...]:
    return tuple(
        Param(name=f"{stem}_{criticality}", type=kind)
        for criticality in ("normal", "critical", "non_critical")
    )


DEFINE_RADIATIVE_CASE = Signature(
    "DEFINE_RADIATIVE_CASE",
    (
        _CASE,
        Param(name="title", type=_STRING),
        Param(name="description", type=_STRING),
        Param(
            name="mission_type",
            type=_STRING,
            choices=("ORBITAL", "SURFACE", "ENCLOSURE"),
            synonyms={"PLANET_SURFACE": "SURFACE"},
        ),
        Param(name="prop_env", type=_STRING),
        Param(name="init_time", type=_REAL),
        Param(
            name="geometry",
            type=_STRING,
            choices=("Whole Model", "Not in Cavity", "Single Cavity", "Multiple Cavities"),
        ),
        Param(name="cavity", type=ArgType.SYMBOL, kinds=("CAVITY",)),
        Param(name="cavities", type=ArgType.SYMBOL_LIST, kinds=("CAVITY",)),
        Param(name="environment", type=_LOGICAL),
        Param(name="configuration", type=ArgType.SYMBOL, kinds=("CONFIGURATION",)),
        Param(name="orbital_modelling", type=_LOGICAL, deprecated=True),
    ),
)

DEFINE_ACCURACY = Signature(
    "DEFINE_ACCURACY",
    (
        _CASE,
        Param(
            name="control_method",
            type=_STRING,
            choices=("FIXED_RAYS", "RAY_DENSITY", "LINE_ACCURACY"),
            synonyms={"UNDEFINED": "FIXED_RAYS"},
        ),
        *_by_criticality("coupling_min_rays", _INTEGER),
        *_by_criticality("hf_min_rays", _INTEGER),
        *_by_criticality("ray_density", _INTEGER),
        *_by_criticality("line_accuracy", _REAL),
        *_by_criticality("line_confidence", _REAL),
        Param(name="ray_total_cutoff", type=_REAL),
        Param(name="seed", type=_INTEGER),
        Param(name="nbdiv", type=_INTEGER, deprecated=True),
        Param(name="extinct", type=_REAL),
    ),
)

DEFINE_PROPERTY = Signature(
    "DEFINE_PROPERTY",
    (
        Param(
            name="dependence",
            type=_STRING,
            required=True,
            choices=(
                "TIME",
                "TIME_CYCLIC",
                "TEMPERATURE",
                "TIME_&_TEMPERATURE",
                "ANGLE",
                "X_&_Y",
                "X_&_Y_&_Z",
            ),
        ),
        Param(name="description", type=_STRING),
        Param(name="period", type=_REAL),
        Param(name="interpolation", type=_STRING, choices=("linear", "step-wise")),
        Param(name="data", type=ArgType.MATRIX, required=True),
        _STATUS,
    ),
)

CALCULATE = Signature(
    "CALCULATE",
    (
        _CASE,
        Param(name="calc_types", type=ArgType.STRING_LIST, required=True, choices=CALC_TYPES),
        Param(name="pos_index", type=_INTEGER),
        Param(name="eclipse_check", type=_LOGICAL),
        Param(name="validation", type=_LOGICAL),
        Param(name="solar_ray_propagation_data", type=_STRING),
        _STATUS,
    ),
)

#: Properties tabulated against one variable: their data has two columns.
_TWO_COLUMN_DEPENDENCES = frozenset({"TIME", "TIME_CYCLIC", "TEMPERATURE", "ANGLE"})

#: Attributes of a radiative case that may be set on their own, and the
#: argument of DEFINE_RADIATIVE_CASE each one is.
GENERAL_ATTRIBUTES: Mapping[str, str] = {
    "TITLE": "title",
    "DESCRIPTION": "description",
    "ORBITAL_MODELLING": "orbital_modelling",
    "PROP_ENV": "prop_env",
    "INIT_TIME": "init_time",
}

#: Accuracy settings the source tool takes as attributes of a case, and the
#: argument of DEFINE_ACCURACY each one is (``HF_MIN_RAYS`` is the normal count).
ACCURACY_ATTRIBUTES: Mapping[str, str] = {
    "CONTROL_METHOD": "control_method",
    "COUPLING_MIN_RAYS_CRITICAL": "coupling_min_rays_critical",
    "HF_MIN_RAYS": "hf_min_rays_normal",
    "HF_MIN_RAYS_CRITICAL": "hf_min_rays_critical",
    "LINE_ACCURACY_NORMAL": "line_accuracy_normal",
    "LINE_CONFIDENCE_NORMAL": "line_confidence_normal",
    "RAY_TOTAL_CUTOFF": "ray_total_cutoff",
    "SEED": "seed",
    "NBDIV": "nbdiv",
    "EXTINCT": "extinct",
}

#: Attribute names the source tool refuses on a case (its language has no such
#: attribute), though the arguments of the same names exist.
REFUSED_ATTRIBUTES = frozenset(
    {
        "COUPLING_MIN_RAYS_NORMAL",
        "COUPLING_MIN_RAYS_NON_CRITICAL",
        "HF_MIN_RAYS_NORMAL",
        "HF_MIN_RAYS_NON_CRITICAL",
        "RAY_DENSITY_NORMAL",
        "C_MIN_RAYS",
        "ACCURACY.SEED",
    }
)

#: Attributes an orbit answers once the mission is read.
ORBIT_ATTRIBUTES = (
    "NUM_ORBIT_POSITIONS",
    "ORBIT.ORBIT_PERIOD",
    "ORBIT.SOLAR_CONST",
    "ORBIT.ECLIPSE_ENTRY",
    "ORBIT.ECLIPSE_EXIT",
)

#: Attributes of the orbit the source tool cannot read in its language.
UNREADABLE_ATTRIBUTES = frozenset(
    {
        "ORBIT_POSITIONS",
        "ORBIT_TIMES",
        "ORBIT_ANGLES",
        "ORBIT.ORBIT_POSITIONS",
        "ORBIT.ORBIT_TIMES",
        "ORBIT.ORBIT_ANGLES",
    }
)

#: IN_ECLIPSE's arguments.
IN_ECLIPSE = Signature(
    "IN_ECLIPSE",
    (
        Param(name="radiative_case", type=ArgType.SYMBOL, required=True, kinds=("RADIATIVE_CASE",)),
        Param(name="pos_index", type=ArgType.INTEGER, required=True),
    ),
)

#: Attributes holding a case's results, written only by the calculations.
RESULT_ATTRIBUTES = frozenset(
    {
        "IR_VF",
        "UV_VF",
        "IR_REF",
        "UV_REF",
        "SDF",
        "SAF",
        "IR_PDF",
        "IR_PAF",
        "ALBEDO_PDF",
        "ALBEDO_PAF",
        "UV_EDF",
        "UV_EAF",
    }
)

#: Procedures of a radiative-case file that are named but not read yet, with
#: what is missing without them.
LATER_PROCEDURES: Mapping[str, str] = {
    "DIRECTED_EMISSION": "the case has no directed emitters",
    "SET_BOUNDARY_CONDITION": "the boundary condition is not tied to the case",
}


class _ErkExecutor(CaseExecutor):
    """The radiative-case file's statements, on a session."""

    object_kinds = frozenset(
        {"RADIATIVE_CASE", "PROPERTY", "CAVITY", "CONFIGURATION", "SPIN", "BOUNDARY_CONDITION"}
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.bound = False
        """The file's header asks for bound values (WORKBENCH_V1)."""
        # The states themselves are held: a case deleted and declared again is a new
        # one, whose count of changes starts again.
        self._orbits: dict[str, tuple[RadiativeCaseState, int, orb.Timeline]] = {}

    # -- the orbit a case answers from ----------------------------------------

    def timeline(self, state: RadiativeCaseState, what: str, line: int) -> orb.Timeline:
        """The case's positions as the source tool computes them; reported and raised if none."""
        found = self._timeline(state)
        if not isinstance(found, str):
            return found
        self.unsupported(
            "NO_MISSION", f"{what} has no value: {found}; what uses it is not read", line
        )
        raise ReportedError(what)

    def number_of_positions(self, state: RadiativeCaseState) -> int | None:
        """How many positions the case has; None when it has no mission to build."""
        found = self._timeline(state)
        return None if isinstance(found, str) else len(found)

    def _timeline(self, state: RadiativeCaseState) -> orb.Timeline | str:
        """The case's positions, or why it has none."""
        cached = self._orbits.get(state.name)
        if cached is not None and cached[0] is state and cached[1] == state.version:
            return cached[2]
        spec = state.spec().mission
        if spec is None:
            return "the case has no mission"
        try:
            mission, positions = spec.to_mission("esatan")
            timeline = positions.timeline(mission)
        except (MissionNotReadError, ValueError, TypeError) as exc:
            return f"its mission cannot be built ({exc})"
        self._orbits[state.name] = (state, state.version, timeline)
        return timeline

    def orbit_value(self, state: RadiativeCaseState, attribute: str, line: int) -> Value:
        """An attribute the orbit answers: positions, period, solar constant, eclipse anomalies."""
        timeline = self.timeline(state, f"{state.name}.{attribute}", line)
        mission = state.spec().mission
        if attribute == "NUM_ORBIT_POSITIONS":
            return len(timeline)
        if attribute == "ORBIT.ORBIT_PERIOD":
            return float(timeline.time[-1] - timeline.time[0])
        if attribute == "ORBIT.SOLAR_CONST":
            override = None if mission is None else mission.value("solar_const_override")
            if isinstance(override, float) and override > 0.0:
                return 0.0
            # The mean over the case's positions, as the source tool stores it.
            return float(sum(timeline.solar_constant) / len(timeline))
        kind = "eclipse_entry" if attribute == "ORBIT.ECLIPSE_ENTRY" else "eclipse_exit"
        found = [event.anomaly for event in timeline.events if event.kind == kind]
        return float(found[0]) if found and found[0] == found[0] else 0.0

    # -- bound values (WORKBENCH_V1) ------------------------------------------

    def _dependents(self, name: str) -> list[tuple[RadiativeCaseState, str]]:
        return [
            (state, key)
            for state in self.session.radiative_cases.values()
            for key, given in state.attributes.items()
            if given.expr is not None and name in names_read(given.expr)
        ]

    def before_assign(self, name: str, line: int) -> bool:
        if not self.bound or name not in self.declared_here or not self._dependents(name):
            return True
        self.error(
            "BOUND_VARIABLE",
            f"'{name}' is not assigned again: a radiative case is bound to it, and the source "
            "tool refuses a change that would alter its dependants",
            line,
        )
        return False

    def after_assign(self, name: str, line: int) -> None:
        if not self.bound:
            return
        for state, key in self._dependents(name):
            given = state.attributes[key]
            procedure_name, param = _procedure_of(key)
            procedure = PROCEDURES[procedure_name]
            assert given.expr is not None  # noqa: S101 -- _dependents keeps only these
            call = ast.Call(
                procedure_name,
                {
                    "radiative_case": ast.Ref((state.name,), line=line, source=given.source),
                    param: given.expr,
                },
                line=given.line,
                source=given.source,
            )
            binding = bind(procedure.signature, call, self, self.diagnostics, prefix=self.prefix)
            if binding.complete:
                procedure.handler(self, binding, call, None)
            self.info(
                "REBOUND",
                f"{state.name} follows the new value of '{name}' in {key.lower()}",
                line,
            )

    def declare_object(self, statement: ast.Declaration) -> None:
        name = statement.name
        if statement.kind.upper() == "RADIATIVE_CASE":
            self.session.radiative_cases[name] = RadiativeCaseState(
                name, source=statement.source, line=statement.line
            )
        if statement.init is not None:
            self.unsupported(
                "DECLARATION_VALUE",
                f"{statement.kind} {name} is given a value in its declaration, which is not read",
                statement.line,
            )

    def delete_object(self, name: str) -> None:
        self.session.radiative_cases.pop(name, None)
        self.session.properties.pop(name, None)
        self.session.cavities.pop(name, None)

    # -- attributes ------------------------------------------------------------

    def write_attribute(self, statement: ast.Assignment) -> None:
        target = statement.target
        line = statement.line
        state = self.session.radiative_cases.get(target.name)
        if state is None:
            super().write_attribute(statement)
            return
        attribute = ".".join(target.path[1:]).upper()
        if attribute in RESULT_ATTRIBUTES:
            self.met("result written by assignment", line)
            self.unsupported(
                "RESULT_WRITE",
                f"{'.'.join(target.path)} is a result of the case; writing it is not read, so the "
                "case keeps what its calculations give",
                line,
            )
            return
        if attribute in REFUSED_ATTRIBUTES:
            self.met("attribute the source tool refuses", line)
            self.error(
                "ATTRIBUTE_REFUSED",
                f"{'.'.join(target.path)}: the source tool has no such attribute and refuses the "
                "assignment; nothing is set",
                line,
            )
            return
        procedure = None
        param = GENERAL_ATTRIBUTES.get(attribute)
        if param is not None:
            procedure = PROCEDURES["DEFINE_RADIATIVE_CASE"]
        elif attribute in ACCURACY_ATTRIBUTES:
            param = ACCURACY_ATTRIBUTES[attribute]
            procedure = PROCEDURES["DEFINE_ACCURACY"]
        elif attribute in MISSION_ATTRIBUTES:
            param = MISSION_ATTRIBUTES[attribute]
            procedure = PROCEDURES["DEFINE_MISSION"]
        if procedure is None or param is None or target.subscript:
            self.met("attribute assignment", line)
            self.unsupported(
                "ATTRIBUTE_NOT_READ",
                f"{'.'.join(target.path)} is not set: this attribute is not read",
                line,
            )
            return
        self.met(f"attribute {attribute}", line)
        call = ast.Call(
            procedure.signature.name,
            {
                "radiative_case": ast.Ref((target.name,), line=line, source=statement.source),
                param: statement.value,
            },
            line=line,
            source=statement.source,
        )
        binding = bind(procedure.signature, call, self, self.diagnostics, prefix=self.prefix)
        if binding.complete:
            procedure.handler(self, binding, call, None)

    def read_attribute(self, ref: ast.Ref, line: int) -> Value:
        state = self.session.radiative_cases.get(ref.name)
        attribute = ".".join(ref.path[1:]).upper()
        if state is not None and attribute in ACCURACY_ATTRIBUTES:
            self.met(f"read {attribute}", line)
            found = state.get(f"ACCURACY.{ACCURACY_ATTRIBUTES[attribute].upper()}")
            value = None if found is None else found.value
            if isinstance(value, str | int | float | bool):
                return value
        if state is not None and attribute in GENERAL_ATTRIBUTES:
            self.met(f"read {attribute}", line)
            found = state.get(attribute)
            value = None if found is None else found.value
            if isinstance(value, str | int | float | bool):
                return value
        if state is not None and attribute in MISSION_ATTRIBUTES:
            self.met(f"read {attribute}", line)
            mission = state.frozen_mission or state.given_mission()
            value = None if mission is None else mission.value(MISSION_ATTRIBUTES[attribute])
            if isinstance(value, str | int | float | bool | tuple) and not isinstance(
                value, Reference
            ):
                return (
                    tuple(item for item in value if isinstance(item, int | float))
                    if isinstance(value, tuple)
                    else value
                )
        if state is not None and attribute in ORBIT_ATTRIBUTES:
            self.met(f"read {attribute}", line)
            return self.orbit_value(state, attribute, line)
        if state is not None and attribute in UNREADABLE_ATTRIBUTES:
            self.met(f"read {attribute.removeprefix('ORBIT.')}", line)
            self.error(
                "ATTRIBUTE_REFUSED",
                f"{'.'.join(ref.path)} cannot be read in the language: the source tool refuses "
                "it, and so does this reader",
                line,
            )
            raise ReportedError(".".join(ref.path))
        return super().read_attribute(ref, line)

    def call_function(self, call: ast.Call, line: int) -> Value:
        if call.name.upper() == "IN_ECLIPSE":
            self.met("IN_ECLIPSE", line)
            binding = bind(IN_ECLIPSE, call, self, self.diagnostics, prefix=self.prefix)
            state = _case(self, binding)
            position = binding.get("pos_index")
            if not binding.complete or state is None or not isinstance(position, int):
                raise ReportedError(call.name)
            timeline = self.timeline(state, f"IN_ECLIPSE({state.name})", line)
            if not 1 <= position <= len(timeline):
                self.error(
                    "VALUE_RANGE",
                    f"IN_ECLIPSE: pos_index = {position} is outside the case's "
                    f"{len(timeline)} positions",
                    line,
                )
                raise ReportedError(call.name)
            return bool(timeline.sunlit_fraction[position - 1] < 0.5)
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
        elif name.startswith("REPORT_"):
            self.met("REPORT_*", call.line)
            self.info(
                "REPORT_NOT_RUN", f"{call.name} writes a report, which is not made", call.line
            )
        else:
            super().unknown_procedure(call)


def _case(executor: CaseExecutor, binding: Binding) -> RadiativeCaseState | None:
    """The radiative case a bound call names."""
    named = binding.get("radiative_case")
    if not isinstance(named, Reference):
        return None
    return executor.session.radiative_cases.get(named.name)


# -- procedure handlers -----------------------------------------------------------


def _set_all(
    state: RadiativeCaseState,
    binding: Binding,
    call: ast.Call,
    *,
    namespace: str = "",
) -> None:
    for name, argument in binding.arguments.items():
        if name in ("radiative_case", "error_code"):
            continue
        state.set(
            f"{namespace}{name.upper()}",
            argument.value,
            expr=argument.expr,
            source=call.source,
            line=call.line,
        )


def _define_radiative_case(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    state = _case(executor, binding)
    if state is None:
        return
    line = call.line
    time = binding.get("init_time")
    if isinstance(time, float) and time < 0.0:
        executor.error(
            "VALUE_RANGE", f"init_time = {time} is negative; it is not read (it must not be)", line
        )
        del binding.arguments["init_time"]
    modelling = binding.arguments.get("orbital_modelling")
    if modelling is not None and "mission_type" not in binding:
        executor.met("DEFINE_RADIATIVE_CASE(orbital_modelling)", line)
        state.set(
            "MISSION_TYPE",
            "ORBITAL" if modelling.value else "ENCLOSURE",
            expr=modelling.expr,
            source=call.source,
            line=line,
        )
    _set_all(state, binding, call)
    mission = binding.get("mission_type")
    if mission == "SURFACE":
        executor.unsupported(
            "MISSION_TYPE",
            'mission_type = "SURFACE" is read, but a mission on a planet surface is not modelled; '
            "the case has no surface mission",
            line,
        )
    if "configuration" in binding:
        executor.unsupported(
            "CONFIGURATION",
            "configuration is read by name, but configurations are not applied; the geometry "
            "keeps its nominal placement",
            line,
        )
    geometry = state.get("GEOMETRY")
    method = None if geometry is None else geometry.value
    named = {"Single Cavity": "CAVITY", "Multiple Cavities": "CAVITIES"}.get(str(method))
    if named is not None and state.get(named) is None:
        executor.error(
            "CAVITY_SELECTION",
            f'geometry = "{method}" names no {named.lower()}; the case selects no faces',
            line,
        )


def _define_accuracy(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    state = _case(executor, binding)
    if state is None:
        return
    line = call.line
    if binding.arguments.pop("nbdiv", None) is not None:
        executor.info(
            "UNUSED_ARGUMENT", "nbdiv is no longer used by the source tool; ignored", line
        )
    cutoff = binding.get("ray_total_cutoff")
    if isinstance(cutoff, float) and not 0.0 <= cutoff < 1.0:
        executor.error(
            "VALUE_RANGE", f"ray_total_cutoff = {cutoff} is not a fraction; it is not read", line
        )
        del binding.arguments["ray_total_cutoff"]
    _set_all(state, binding, call, namespace="ACCURACY.")
    method = binding.get("control_method")
    if method in ("RAY_DENSITY", "LINE_ACCURACY"):
        executor.unsupported(
            "ACCURACY_METHOD",
            f'control_method = "{method}" is read, but rays are fired as a fixed count per face; '
            "the factors carry another ray noise",
            line,
        )


def _define_property(
    executor: CaseExecutor, binding: Binding, call: ast.Call, target: str | None
) -> None:
    line = call.line
    if target is None or executor.kind_of(target) != "PROPERTY":
        executor.error(
            "PROPERTY_TARGET",
            "DEFINE_PROPERTY is not given to a declared PROPERTY; the table is not kept",
            line,
        )
        return
    dependence = str(binding.get("dependence"))
    data = binding.get("data")
    if not isinstance(data, Matrix):
        return
    if dependence in _TWO_COLUMN_DEPENDENCES and data.shape[1] != 2:
        executor.error(
            "PROPERTY_DATA",
            f"a {dependence} property needs a table of two columns, and this one has "
            f"{data.shape[1]}; it is not kept",
            line,
        )
        return
    period = binding.get("period")
    if dependence == "TIME_CYCLIC" and not (isinstance(period, float) and period > 0.0):
        executor.error(
            "PROPERTY_PERIOD",
            "a TIME_CYCLIC property needs a positive period; it is not kept",
            line,
        )
        return
    executor.session.properties[target] = PropertySpec(
        name=target,
        dependence=dependence,
        data=data,
        interpolation=str(binding.get("interpolation") or "linear"),
        period=period if isinstance(period, float) else None,
        description=str(binding.get("description") or ""),
        source=call.source,
        line=line,
    )


def _calculate(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    state = _case(executor, binding)
    if state is None:
        return
    line = call.line
    if state.frozen_mission is not None:
        executor.error(
            "CALCULATE_REFUSED",
            f"CALCULATE on {state.name} is refused, as the source tool refuses it: the mission "
            "changed after the case's earlier results; the case keeps those",
            line,
        )
        return
    types = tuple(str(binding.get("calc_types")).split(", "))
    position = binding.get("pos_index")
    if isinstance(position, int) and position < 1:
        executor.error("VALUE_RANGE", f"pos_index = {position}: positions count from 1", line)
        return
    if isinstance(position, int) and position > 1:
        last = executor.number_of_positions(state) if isinstance(executor, _ErkExecutor) else None
        if last is not None and position > last:
            executor.error(
                "VALUE_RANGE",
                f"pos_index = {position}: {state.name} has {last} positions; the request is not "
                "recorded",
                line,
            )
            return
    found = state.get("MISSION_TYPE")
    if found is not None and found.value == "ENCLOSURE":
        orbital = [kind for kind in types if kind not in _ENCLOSURE_CALC_TYPES]
        if orbital:
            executor.error(
                "ENCLOSURE_CALC_TYPE",
                f"{', '.join(orbital)} cannot be calculated for an enclosure case; the request is "
                "not recorded",
                line,
            )
            return
    lonely = [
        kind
        for kind, needed in (("ALBEDO_PDF", "PDF"), ("ALBEDO_PAF", "PAF"))
        if kind in types
        and needed not in types
        and not any(needed in done.calc_types for done in state.calculations)
    ]
    if lonely:
        executor.error(
            "ALBEDO_WITHOUT_PLANET",
            f"{', '.join(lonely)} needs the planet flux it is part of ("
            + ", ".join(kind.removeprefix("ALBEDO_") for kind in lonely)
            + ") in the call or before it; the request is not recorded",
            line,
        )
        return
    emission = [kind for kind in types if kind in _EMISSION_CALC_TYPES]
    if emission:
        executor.unsupported(
            "CALC_TYPE",
            f"{', '.join(emission)} needs directed emission, which is not read; those results "
            "are not made",
            line,
        )
    if binding.get("validation") is True:
        executor.unsupported(
            "VALIDATION_RUN",
            "validation = TRUE asks for one ray per face; it is recorded, and results are made "
            "with the case's ray counts",
            line,
        )
    if "solar_ray_propagation_data" in binding:
        executor.info(
            "RAY_PROPAGATION_DATA",
            "solar_ray_propagation_data asks for a record of ray strikes, which is not made",
            line,
        )
    check = binding.get("eclipse_check")
    state.calculate(
        CalculationRequest(
            calc_types=types,
            positions=(position if isinstance(position, int) else 1,),
            eclipse_check=check if isinstance(check, bool) else True,
            validation=binding.get("validation") is True,
            version=state.version,
            source=call.source,
            line=line,
        )
    )


#: Arguments of DEFINE_MISSION that point the craft; given without an
#: orientation, the case keeps its default local orbital frame.
_POINTING_ARGUMENTS = frozenset(
    {
        "primary_vector",
        "primary_direction",
        "primary_gen_vector",
        "second_vector",
        "second_direction",
        "second_gen_vector",
    }
)


def _special_mission_argument(
    executor: CaseExecutor, state: RadiativeCaseState, argument: BoundArgument, call: ast.Call
) -> bool:
    """Apply an argument of DEFINE_MISSION that is not a mission attribute; False for the others."""
    name, value, line = argument.param.name, argument.value, call.line
    if name == "celestial_body_image":
        # The old name of planet_name, ignored when it names the Sun.
        if isinstance(value, str) and value.strip().upper() != "SUN":
            state.set(
                "MISSION.PLANET_NAME", value, expr=argument.expr, source=call.source, line=line
            )
        return True
    if name == "moving_geometry":
        executor.info(
            "UNUSED_ARGUMENT", "moving_geometry is no longer used by the source tool", line
        )
        return True
    if name == "prop_env":
        # One attribute of the case, which DEFINE_RADIATIVE_CASE sets too: the later call wins.
        state.set("PROP_ENV", value, expr=argument.expr, source=call.source, line=line)
        return True
    return False


def _report_mission_values(
    executor: CaseExecutor, mission: MissionSpec, given: Mapping[str, Bound], line: int
) -> None:
    """Record the values given to a mission that are not read or are out of range."""
    for code, name, reason in mission.refused(given):
        executor.unsupported(
            code,
            f"{name} = {mission.value(name)!r} is not read ({reason}); the case has no mission to "
            "build",
            line,
        )
    for name, value, values in mission.out_of_range(given):
        executor.warning(
            "MISSION_RANGE",
            f"{name} = {value:g} is outside the range the source tool gives it, {values}; the "
            "value is kept",
            line,
        )


def _define_mission(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    state = _case(executor, binding)
    if state is None:
        return
    line = call.line
    if state.calculations and state.frozen_mission is None and len(binding.arguments) > 1:
        state.frozen_mission = state.given_mission()
        executor.warning(
            "MISSION_CHANGED_AFTER_CALCULATE",
            f"the mission of {state.name} changes after it was calculated: as in the source tool "
            "the case keeps the results made so far, with the mission they were made with, and "
            "every later CALCULATE on it is refused",
            line,
        )
    state.mission_defined = True
    given: dict[str, Bound] = {}
    for name, argument in binding.arguments.items():
        value = argument.value
        if name == "radiative_case" or _special_mission_argument(executor, state, argument, call):
            continue
        if isinstance(value, Reference) and value.kind == "PROPERTY":
            table = executor.session.property_table(value.name)
            if table is None:
                executor.error(
                    "PROPERTY_UNDEFINED",
                    f"{name} names the PROPERTY {value.name}, which has no table against time; it "
                    "is not read",
                    line,
                )
                continue
            if table.dependence not in ("TIME", "TIME_CYCLIC"):
                executor.error(
                    "PROPERTY_DEPENDENCE",
                    f"{name} names the {table.dependence} property {value.name}; an angle needs "
                    "a TIME or TIME_CYCLIC one; it is not read",
                    line,
                )
                continue
            if table.dependence == "TIME_CYCLIC" and not (table.period or 0.0) > 0.0:
                executor.error(
                    "PROPERTY_PERIOD",
                    f"{name} names the TIME_CYCLIC property {value.name}, which has no positive "
                    "period; it is not read",
                    line,
                )
                continue
            state.tables[value.name] = table
        state.set(
            f"MISSION.{name.upper()}", value, expr=argument.expr, source=call.source, line=line
        )
        given[name] = value
    mission = state.given_mission()
    if mission is not None:
        _report_mission_values(executor, mission, given, line)
    if given.get("sun_size_finite") is True:
        executor.warning(
            "FINITE_SUN",
            "sun_size_finite = TRUE: the Sun is read as a point, its rays parallel from one "
            "point; no penumbra from its size in the fluxes",
            line,
        )
    if _POINTING_ARGUMENTS & set(given) and "MISSION.ORIENTATION" not in state.attributes:
        executor.warning(
            "ORIENTATION_DEFAULT",
            "pointing vectors are given but no orientation: the case keeps the default local "
            "orbital frame and does not use them (the source tool's choice here is not "
            "established)",
            line,
        )


def _define_cavity(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    named = binding.get("cavity")
    if not isinstance(named, Reference):
        return
    line = call.line
    origin = binding.get("from") or binding.get("fromsurface")
    if origin is None and binding.get("external") is True:
        origin = "the environment"
    if origin is not None:
        executor.unsupported(
            "CAVITY_BY_RAYS",
            f"cavity {named.name} is found by tracing rays from {origin!r}, which needs a "
            "visibility pass first; it has no faces here",
            line,
        )
        return
    if "element_list" not in binding:
        executor.error(
            "CAVITY_EMPTY",
            f"cavity {named.name} is given neither an element list nor a way to find its faces; "
            "it has none",
            line,
        )
    if "configuration" in binding:
        executor.unsupported(
            "CONFIGURATION",
            "configuration is read by name, but configurations are not applied; the cavity "
            "takes the nominal placement",
            line,
        )
    elements = binding.get("element_list")
    names = (
        tuple(item for item in elements if isinstance(item, str))
        if isinstance(elements, tuple)
        else ()
    )
    if executor.session.geometry is not None:
        unknown = [
            name
            for name in names
            if executor.session.kind_of(reference_base(name)) not in GEOMETRY_REFERENCE_KINDS
        ]
        if unknown:
            executor.error(
                "CAVITY_ELEMENT",
                f"cavity {named.name} names {', '.join(unknown)}, which the geometry does not "
                "hold; those elements are left out",
                line,
            )
            names = tuple(name for name in names if name not in unknown)
    executor.session.cavities[named.name] = CavitySpec(
        name=named.name,
        elements=names,
        description=str(binding.get("description") or ""),
        source=call.source,
        line=line,
    )


def _procedure_of(key: str) -> tuple[str, str]:
    """The procedure and argument that set the attribute *key* of a case."""
    if key.startswith("MISSION."):
        return "DEFINE_MISSION", key.removeprefix("MISSION.").lower()
    if key.startswith("ACCURACY."):
        return "DEFINE_ACCURACY", key.removeprefix("ACCURACY.").lower()
    return "DEFINE_RADIATIVE_CASE", key.lower()


#: The procedures this reader runs.
PROCEDURES: Mapping[str, Procedure] = {
    "DEFINE_RADIATIVE_CASE": Procedure(DEFINE_RADIATIVE_CASE, _define_radiative_case),
    "DEFINE_ACCURACY": Procedure(DEFINE_ACCURACY, _define_accuracy),
    "DEFINE_PROPERTY": Procedure(DEFINE_PROPERTY, _define_property, assigned=True),
    "DEFINE_MISSION": Procedure(DEFINE_MISSION, _define_mission),
    "DEFINE_CAVITY": Procedure(DEFINE_CAVITY, _define_cavity),
    "CALCULATE": Procedure(CALCULATE, _calculate),
}


def read_esatan_erk(
    path: str | Path,
    *,
    session: WorkbenchSession | None = None,
    strict: bool = False,
    on_diagnostic: Callable[[Diagnostic], None] | None = None,
    relocate_includes: bool = False,
    table: CoverageTable | None = None,
) -> CaseFileRead:
    """Read a radiative-case file onto *session* (a new, empty one when None).

    Run the model's geometry first (:func:`~..geometry.read_erg_session`) when
    the cases use what it declares.  With *strict*, the first construct this
    reader refuses, or reads wrongly, raises; otherwise every one is reported
    and the read goes on.  The tally counts every construct met against
    *table* (the reader's own coverage table when None), for the coverage
    report.
    """
    from .erk_coverage import erk_table  # noqa: PLC0415 -- the table imports this module

    if session is None:
        session = WorkbenchSession()
    collector = DiagnosticCollector(
        source=str(path),
        strict=strict,
        operation="Read ESATAN radiative cases",
        on_diagnostic=on_diagnostic,
    )
    tally = CoverageTally(table if table is not None else erk_table(), "erk")

    def relocated(old: str, new: Path) -> None:
        collector.info("ERK_INCLUDE_RELOCATED", f"includes under '{old}' are read from '{new}'")

    resolver = IncludeResolver(
        path, relocate=relocate_includes, suffixes=INCLUDE_SUFFIXES, on_relocated=relocated
    )
    parsed = parse_file(path, collector=collector, resolver=resolver, prefix="ERK")
    executor = _ErkExecutor(session, collector, tally, prefix="ERK", procedures=PROCEDURES)
    _check_header(parsed, session, executor)
    tally_structure(parsed.statements, executor)
    Interpreter(executor, collector, prefix="ERK").run(parsed.statements)
    collector.current_source = None
    session.files.append(str(path))
    collector.report()
    return CaseFileRead(session, collector, tally)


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
        if isinstance(executor, _ErkExecutor):
            executor.bound = True
