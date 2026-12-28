"""Parameters and formulas subpackage."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .entity import Entity, EntityType
    from .formula import (
        CallableFormula,
        DerivativeParameterRegistry,
        ExpressionFormula,
        FailedFormula,
        Formula,
        FormulaDependencies,
        FormulaIterator,
        FormulaKind,
        FormulaTemplate,
        GeneralFormula,
        GeneratedFormula,
        GenerationReport,
        NodeSlot,
        NumberSlot,
    )
    from .formulas import Formulas
    from .origin import Origin, OriginRank, may_overwrite, rank
    from .parameters import Parameters, Table, TableGeneration, TableRange

__all__ = [
    "CallableFormula",
    "DerivativeParameterRegistry",
    "Entity",
    "EntityType",
    "ExpressionFormula",
    "FailedFormula",
    "Formula",
    "FormulaDependencies",
    "FormulaIterator",
    "FormulaKind",
    "FormulaTemplate",
    "Formulas",
    "GeneralFormula",
    "GeneratedFormula",
    "GenerationReport",
    "NodeSlot",
    "NumberSlot",
    "Origin",
    "OriginRank",
    "Parameters",
    "Table",
    "TableGeneration",
    "TableRange",
    "may_overwrite",
    "rank",
]


# Formula types of pycanha-core 0.24 and what replaces them.
_REMOVED = {
    "ParameterFormula": "Formulas.add_formula(target, parameter_name)",
    "ValueFormula": "Formulas.add_formula(target, value)",
}


def __getattr__(name: str) -> Any:
    # Re-export on demand so importing formulas does not immediately import tmm,
    # which would otherwise create a package initialization cycle.
    module_exports = {
        "CallableFormula": (".formula", "CallableFormula"),
        "DerivativeParameterRegistry": (".formula", "DerivativeParameterRegistry"),
        "Entity": (".entity", "Entity"),
        "EntityType": (".entity", "EntityType"),
        "ExpressionFormula": (".formula", "ExpressionFormula"),
        "FailedFormula": (".formula", "FailedFormula"),
        "Formula": (".formula", "Formula"),
        "FormulaDependencies": (".formula", "FormulaDependencies"),
        "FormulaIterator": (".formula", "FormulaIterator"),
        "FormulaKind": (".formula", "FormulaKind"),
        "FormulaTemplate": (".formula", "FormulaTemplate"),
        "Formulas": (".formulas", "Formulas"),
        "GeneralFormula": (".formula", "GeneralFormula"),
        "GeneratedFormula": (".formula", "GeneratedFormula"),
        "GenerationReport": (".formula", "GenerationReport"),
        "NodeSlot": (".formula", "NodeSlot"),
        "NumberSlot": (".formula", "NumberSlot"),
        "Origin": (".origin", "Origin"),
        "OriginRank": (".origin", "OriginRank"),
        "Parameters": (".parameters", "Parameters"),
        "Table": (".parameters", "Table"),
        "TableGeneration": (".parameters", "TableGeneration"),
        "TableRange": (".parameters", "TableRange"),
        "may_overwrite": (".origin", "may_overwrite"),
        "rank": (".origin", "rank"),
    }

    if name in _REMOVED:
        msg = f"{name} was removed with pycanha-core 0.25: use {_REMOVED[name]}"
        raise AttributeError(msg)
    if name not in module_exports:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)

    module_name, attr_name = module_exports[name]
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
