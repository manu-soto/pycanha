"""What an analysis case selects: boundary conditions, overrides, zones, multipliers, values.

A model holds definitions an analysis case may take or leave: boundary
conditions (temperatures, initial temperatures, heat loads), capacitance
overrides, contact zones and user-defined conductors.  They are defined in
the geometry file or in a case file, and each case says which of them apply
with the ``SET_*`` procedures.  The default differs by kind: a boundary
condition or a capacitance override applies only to a case that selects it;
a contact zone or a user conductor applies to every case that does not
exclude it.  A case may also scale its heat fluxes over part of the model and
give variables a value of its own.

The definitions are kept as :class:`~.analysis.ConditionRecord` with their
arguments, and the selections on each case; neither is applied to a thermal
model here.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from ..lang.signatures import ArgType, Binding, Param, Reference, Signature
from .analysis import HF_TYPES, AnalysisCaseState, ConditionRecord, HfMultiplier, ParameterValue
from .executor import Procedure

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..lang import ast
    from .executor import CaseExecutor

__all__ = [
    "CONDITION_PROCEDURES",
    "DEPRECATED_CONDITIONS",
    "HEAT_LOADS",
    "SELECTION_PROCEDURES",
    "option_from_list",
]

_STRING = ArgType.STRING
_REAL = ArgType.REAL
_LOGICAL = ArgType.LOGICAL
_STATUS = Param(name="error_code", type=ArgType.OUT_INTEGER)
_CASE = Param(name="analysis_case", type=ArgType.SYMBOL, required=True, kinds=("ANALYSIS_CASE",))
_APPLIES = Param(name="applies", type=_LOGICAL, required=True)

#: Deprecated names of definitions, and the one each is read as.
DEPRECATED_CONDITIONS: Mapping[str, str] = {"TOTAL_HEAT_LOAD": "TOTAL_AREA_HEAT_LOAD"}

#: The heat loads, each spread over its reference in its own way.
HEAT_LOADS = (
    "HEAT_LOAD_PER_FACE",
    "HEAT_LOAD_PER_UNIT_AREA",
    "HEAT_LOAD_PER_VOLUME",
    "HEAT_LOAD_PER_UNIT_VOLUME",
    "TOTAL_AREA_HEAT_LOAD",
    "TOTAL_VOLUME_HEAT_LOAD",
)

_TEMPERATURE_PARAMS = (
    Param(name="reference", type=_STRING, required=True),
    Param(name="value", type=ArgType.REAL_OR_PROPERTY, required=True),
    Param(name="description", type=_STRING),
    _STATUS,
)

_HEAT_LOAD_PARAMS = (
    Param(name="reference", type=_STRING, required=True),
    Param(name="value", type=ArgType.REAL_OR_PROPERTY, required=True),
    Param(name="description", type=_STRING),
    Param(name="multiplier", type=_REAL),
    Param(name="output_as_qr", type=_LOGICAL),
    Param(name="scope", type=_STRING, choices=("throughout", "in eclipse", "not in eclipse")),
    Param(name="heater_control_method", type=_STRING, choices=("Always on", "Thermostat")),
    Param(name="thermostat_ref", type=_STRING),
    Param(
        name="measurement_method",
        type=_STRING,
        choices=("Single", "Average", "Minimum", "Maximum"),
    ),
    Param(name="thermostat_type", type=_STRING, deprecated=True),
    Param(name="on_temperature", type=_REAL),
    Param(name="off_temperature", type=_REAL),
    Param(name="mode_transient", type=_STRING, choices=("On/Off", "Proportional")),
    Param(name="initial_state", type=_STRING, choices=("On", "Off")),
    Param(name="integer_initial_state", type=ArgType.INTEGER),
    Param(name="mode_steady_state", type=_STRING, choices=("Fixed", "Proportional", "Set-Point")),
    Param(name="load_fraction_ss", type=_REAL),
    Param(name="load_damping_ss", type=_REAL),
    _STATUS,
)

DEFINE_CAPACITANCE_OVERRIDE = Signature(
    "DEFINE_CAPACITANCE_OVERRIDE",
    (
        Param(name="element_list", type=ArgType.NAMES, required=True),
        Param(
            name="distribution",
            type=_STRING,
            required=True,
            choices=("volume weighted", "by factors"),
        ),
        Param(name="factors", type=ArgType.REALS),
        Param(name="value", type=ArgType.REAL_OR_PROPERTY, required=True),
    ),
)

SET_BOUNDARY_CONDITION = Signature(
    "SET_BOUNDARY_CONDITION",
    (
        Param(
            name="boundary_condition",
            type=ArgType.SYMBOL,
            required=True,
            kinds=("BOUNDARY_CONDITION",),
        ),
        _APPLIES,
        Param(name="analysis_case", type=ArgType.SYMBOL, kinds=("ANALYSIS_CASE",)),
        Param(name="radiative_case", type=ArgType.SYMBOL, kinds=("RADIATIVE_CASE",)),
    ),
)

SET_CAPACITANCE_OVERRIDE = Signature(
    "SET_CAPACITANCE_OVERRIDE",
    (
        _CASE,
        Param(
            name="capacitance_override",
            type=ArgType.SYMBOL,
            required=True,
            kinds=("CAPACITANCE_OVERRIDE",),
        ),
        _APPLIES,
    ),
)

SET_CONTACT_ZONE = Signature(
    "SET_CONTACT_ZONE",
    (
        Param(name="contact_zone", type=ArgType.SYMBOL, required=True, kinds=("CONTACT_ZONE",)),
        _APPLIES,
        _CASE,
    ),
)

SET_USER_DEFINED_CONDUCTOR = Signature(
    "SET_USER_DEFINED_CONDUCTOR",
    (
        Param(name="conductor", type=ArgType.SYMBOL, required=True, kinds=("CONDUCTOR",)),
        _APPLIES,
        _CASE,
    ),
)

SET_HF_MULTIPLIER = Signature(
    "SET_HF_MULTIPLIER",
    (
        _CASE,
        Param(name="reference", type=_STRING, required=True),
        Param(name="hf_types", type=_STRING, required=True),
        Param(name="value", type=_REAL, required=True),
    ),
)

UNSET_HF_MULTIPLIERS = Signature("UNSET_HF_MULTIPLIERS", (_CASE,))


def _parameter_signature(name: str, kind: str, value: ArgType) -> Signature:
    return Signature(
        name,
        (
            _CASE,
            Param(name="variable", type=ArgType.SYMBOL, required=True, kinds=(kind,)),
            Param(name="value", type=value, required=True),
            Param(name="dynamic", type=_LOGICAL),
        ),
    )


SET_REAL_PARAMETER_VALUE = _parameter_signature("SET_REAL_PARAMETER_VALUE", "REAL", _REAL)
SET_INTEGER_PARAMETER_VALUE = _parameter_signature(
    "SET_INTEGER_PARAMETER_VALUE", "INTEGER", ArgType.INTEGER
)
UNSET_REAL_PARAMETER_VALUE = Signature(
    "UNSET_REAL_PARAMETER_VALUE",
    (_CASE, Param(name="variable", type=_STRING, required=True)),
)
UNSET_INTEGER_PARAMETER_VALUE = Signature(
    "UNSET_INTEGER_PARAMETER_VALUE",
    (_CASE, Param(name="variable", type=_STRING, required=True)),
)


def option_from_list(
    executor: CaseExecutor, binding: Binding, name: str, options: tuple[str, ...], line: int
) -> None:
    """Match a STRING option without regard to case or spaces, as its canonical spelling.

    An option outside *options* is refused (the argument is dropped); one in
    it is counted under its canonical spelling.
    """
    argument = binding.arguments.get(name)
    if argument is None or not isinstance(argument.value, str):
        return
    key = "".join(argument.value.split()).upper()
    chosen = next((option for option in options if option.upper() == key), None)
    if chosen is None:
        executor.error(
            "OPTION_VALUE",
            f'{binding.signature.name}: {name} = "{argument.value}" is not one of '
            + ", ".join(f'"{option}"' for option in options)
            + "; the argument was not read",
            line,
        )
        del binding.arguments[name]
        return
    executor.met(f'{binding.signature.name}({name}="{chosen}")', line)
    binding.arguments[name] = replace(argument, value=chosen)


def _case(executor: CaseExecutor, binding: Binding) -> AnalysisCaseState | None:
    named = binding.get("analysis_case")
    if not isinstance(named, Reference):
        return None
    return executor.session.analysis_cases.get(named.name)


# -- definitions -------------------------------------------------------------------


def _define_condition(
    executor: CaseExecutor, binding: Binding, call: ast.Call, target: str | None
) -> None:
    """A boundary condition: kept with its arguments under the name it is given to."""
    line = call.line
    function = call.name.upper()
    if function in DEPRECATED_CONDITIONS:
        function = DEPRECATED_CONDITIONS[function]
        executor.info(
            "DEPRECATED_PROCEDURE",
            f"{call.name} is a deprecated spelling of {function}; read as {function}",
            line,
        )
    kind = (
        "CAPACITANCE_OVERRIDE"
        if function == "DEFINE_CAPACITANCE_OVERRIDE"
        else ("BOUNDARY_CONDITION")
    )
    if target is None or executor.kind_of(target) != kind:
        executor.error(
            "CONDITION_TARGET",
            f"{call.name} is not given to a declared {kind}; the definition is not kept",
            line,
        )
        return
    if function in HEAT_LOADS and not _heater_complete(executor, binding, line):
        return
    if function == "DEFINE_CAPACITANCE_OVERRIDE" and not _factors_usable(executor, binding, line):
        return
    executor.session.conditions[target] = ConditionRecord(
        name=target,
        kind=kind,
        function=function,
        arguments={
            name: argument.value
            for name, argument in binding.arguments.items()
            if name != "error_code"
        },
        origin="case",
        source=call.source,
        line=line,
    )


def _heater_complete(executor: CaseExecutor, binding: Binding, line: int) -> bool:
    """A thermostat needs its reference and its two temperatures; one initial state at most."""
    why = ""
    if binding.get("heater_control_method") == "Thermostat":
        missing = [
            name
            for name in ("thermostat_ref", "on_temperature", "off_temperature")
            if name not in binding
        ]
        if missing:
            why = f"a thermostat needs {', '.join(missing)}"
    if "initial_state" in binding and "integer_initial_state" in binding:
        why = "initial_state and integer_initial_state are both given, where one is allowed"
    if why:
        executor.error("THERMOSTAT_ARGUMENTS", f"{why}; the heat load is not kept", line)
    return not why


def _factors_usable(executor: CaseExecutor, binding: Binding, line: int) -> bool:
    """Factors go with "by factors": one per element, adding up to one."""
    factors = binding.get("factors")
    elements = binding.get("element_list")
    count = len(elements) if isinstance(elements, tuple) else 1
    if binding.get("distribution") != "by factors":
        if factors is not None:
            executor.warning(
                "OVERRIDE_FACTORS_KEPT",
                "factors are given with a volume-weighted distribution, which does not use "
                "them; they are kept",
                line,
            )
        return True
    if not isinstance(factors, tuple) or len(factors) != count:
        executor.error(
            "OVERRIDE_FACTORS",
            f'"by factors" needs one factor per element ({count}); the override is not kept',
            line,
        )
        return False
    total = sum(item for item in factors if isinstance(item, float))
    if abs(total - 1.0) > 1e-9:
        executor.warning(
            "OVERRIDE_FACTORS_KEPT",
            f"the factors add up to {total}, not 1; they are kept as given",
            line,
        )
    return True


# -- selections -------------------------------------------------------------------


def _select(kind: str, argument: str) -> Procedure:
    """A procedure that applies a definition of *kind* to a case or removes it."""

    def handler(
        executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
    ) -> None:
        named = binding.get(argument)
        applies = binding.get("applies")
        if not isinstance(named, Reference) or not isinstance(applies, bool):
            return
        state = _case(executor, binding)
        if state is None:
            if kind == "BOUNDARY_CONDITION" and "radiative_case" in binding:
                executor.unsupported(
                    "DIRECTED_EMISSION",
                    "a boundary condition set on a radiative case is directed emission, which "
                    "is not read; the radiative case has no emitters",
                    call.line,
                )
            elif kind == "BOUNDARY_CONDITION":
                executor.error(
                    "SELECTION_TARGET",
                    f"{call.name} names neither an analysis case nor a radiative case; nothing "
                    "is selected",
                    call.line,
                )
            return
        if kind == "BOUNDARY_CONDITION" and "radiative_case" in binding:
            executor.error(
                "SELECTION_TARGET",
                f"{call.name} names both an analysis case and a radiative case; it is read for "
                "the analysis case",
                call.line,
            )
        state.select(kind, named.name, applies=applies)

    signature = {
        "BOUNDARY_CONDITION": SET_BOUNDARY_CONDITION,
        "CAPACITANCE_OVERRIDE": SET_CAPACITANCE_OVERRIDE,
        "CONTACT_ZONE": SET_CONTACT_ZONE,
        "CONDUCTOR": SET_USER_DEFINED_CONDUCTOR,
    }[kind]
    return Procedure(signature, handler)


def _set_hf_multiplier(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    option_from_list(executor, binding, "hf_types", HF_TYPES, call.line)
    state = _case(executor, binding)
    types = binding.get("hf_types")
    value = binding.get("value")
    reference = binding.get("reference")
    if state is None or not isinstance(types, str) or not isinstance(value, float):
        return
    state.add_multiplier(
        HfMultiplier(
            reference=str(reference),
            hf_types=types,
            value=value,
            source=call.source,
            line=call.line,
        )
    )


def _unset_hf_multipliers(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    del call
    state = _case(executor, binding)
    if state is not None:
        state.add_multiplier(None)


def _set_parameter(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    state = _case(executor, binding)
    variable = binding.get("variable")
    value = binding.get("value")
    if state is None or not isinstance(variable, Reference):
        return
    if executor.session.values.shapes.get(variable.name):
        executor.error(
            "PARAMETER_VARIABLE",
            f"'{variable.name}' is a vector or a matrix; only a single value can be given a "
            "case value; it is not set",
            call.line,
        )
        return
    if not isinstance(value, int | float) or isinstance(value, bool):
        return
    state.set_parameter(
        variable.name,
        ParameterValue(
            variable=variable.name,
            kind=variable.kind,
            value=value,
            dynamic=binding.get("dynamic") is True,
            source=call.source,
            line=call.line,
        ),
    )


def _unset_parameter(
    executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None
) -> None:
    state = _case(executor, binding)
    variable = binding.get("variable")
    if state is None or not isinstance(variable, str):
        return
    kind = "REAL" if call.name.upper() == "UNSET_REAL_PARAMETER_VALUE" else "INTEGER"
    current = state.parameters.get(variable)
    if current is None or current.kind != kind:
        executor.error(
            "PARAMETER_NOT_SET",
            f"{call.name}: '{variable}' has no {kind} case value to take back; nothing changes",
            call.line,
        )
        return
    state.set_parameter(variable, None)


#: Procedures that define what a case may select; called as the value of an assignment.
CONDITION_PROCEDURES: Mapping[str, Procedure] = {
    "TEMPERATURE": Procedure(
        Signature("TEMPERATURE", _TEMPERATURE_PARAMS), _define_condition, assigned=True
    ),
    "INITIAL_TEMPERATURE": Procedure(
        Signature("INITIAL_TEMPERATURE", _TEMPERATURE_PARAMS), _define_condition, assigned=True
    ),
    **{
        name: Procedure(Signature(name, _HEAT_LOAD_PARAMS), _define_condition, assigned=True)
        for name in (*HEAT_LOADS, *DEPRECATED_CONDITIONS)
    },
    "DEFINE_CAPACITANCE_OVERRIDE": Procedure(
        DEFINE_CAPACITANCE_OVERRIDE, _define_condition, assigned=True
    ),
}

#: Procedures that select what applies to a case.
SELECTION_PROCEDURES: Mapping[str, Procedure] = {
    "SET_BOUNDARY_CONDITION": _select("BOUNDARY_CONDITION", "boundary_condition"),
    "SET_CAPACITANCE_OVERRIDE": _select("CAPACITANCE_OVERRIDE", "capacitance_override"),
    "SET_CONTACT_ZONE": _select("CONTACT_ZONE", "contact_zone"),
    "SET_USER_DEFINED_CONDUCTOR": _select("CONDUCTOR", "conductor"),
    "SET_HF_MULTIPLIER": Procedure(SET_HF_MULTIPLIER, _set_hf_multiplier),
    "UNSET_HF_MULTIPLIERS": Procedure(UNSET_HF_MULTIPLIERS, _unset_hf_multipliers),
    "SET_REAL_PARAMETER_VALUE": Procedure(SET_REAL_PARAMETER_VALUE, _set_parameter),
    "SET_INTEGER_PARAMETER_VALUE": Procedure(SET_INTEGER_PARAMETER_VALUE, _set_parameter),
    "UNSET_REAL_PARAMETER_VALUE": Procedure(UNSET_REAL_PARAMETER_VALUE, _unset_parameter),
    "UNSET_INTEGER_PARAMETER_VALUE": Procedure(UNSET_INTEGER_PARAMETER_VALUE, _unset_parameter),
}
