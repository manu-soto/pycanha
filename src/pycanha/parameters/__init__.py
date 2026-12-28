"""Parameters and formulas subpackage."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .entity import Entity, EntityType
    from .formula import (
        CallableFormula,
        DerivativeParameterRegistry,
        ExpressionFormula,
        Formula,
        GeneralFormula,
    )
    from .formulas import Formulas
    from .parameters import Parameters

__all__ = [
    "CallableFormula",
    "DerivativeParameterRegistry",
    "Entity",
    "EntityType",
    "ExpressionFormula",
    "Formula",
    "Formulas",
    "GeneralFormula",
    "Parameters",
]


def __getattr__(name: str) -> Any:
    # Re-export on demand so importing formulas does not immediately import tmm,
    # which would otherwise create a package initialization cycle.
    module_exports = {
        "CallableFormula": (".formula", "CallableFormula"),
        "DerivativeParameterRegistry": (".formula", "DerivativeParameterRegistry"),
        "Entity": (".entity", "Entity"),
        "EntityType": (".entity", "EntityType"),
        "ExpressionFormula": (".formula", "ExpressionFormula"),
        "Formula": (".formula", "Formula"),
        "Formulas": (".formulas", "Formulas"),
        "GeneralFormula": (".formula", "GeneralFormula"),
        "Parameters": (".parameters", "Parameters"),
    }

    if name not in module_exports:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)

    module_name, attr_name = module_exports[name]
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
