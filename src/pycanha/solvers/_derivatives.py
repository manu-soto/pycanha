"""What the analyses that ask pycanha-core for derivatives share."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pycanha.parameters import CallableFormula

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from ..thermalmodel import ThermalModel

__all__ = ["accepted", "python_code", "select"]

_CALLBACKS = ("solver_loop", "time_change", "after_timestep")


def python_code(model: ThermalModel) -> str:
    """The first formula or callback of the model written in Python, in words; "" for none.

    To the core, what Python code writes is a constant. That code may read any
    parameter, and the core's derivative would leave that part out.
    """
    for formula in model.tmm.formulas:
        if isinstance(formula, CallableFormula):
            return f"the formula of {formula.entity.string_representation()}"
    callbacks = model.callbacks
    if callbacks.active:
        return next((f"the callback {c}" for c in _CALLBACKS if getattr(callbacks, c)), "")
    return ""


def select(model: ThermalModel, names: Iterable[str]) -> None:
    """Select the parameters the core derives, in place of those selected before."""
    registry = model.tmm.formulas.parameters_with_derivatives
    for name in list(registry.parameter_names):
        registry.remove_parameter(name)
    for name in names:
        registry.add_parameter(name)


def accepted(
    model: ThermalModel, names: Sequence[str], probe: Callable[[Sequence[str]], bool]
) -> list[str]:
    """The parameters the core derives whole, from ``probe`` (True when it accepts a set).

    Not one that a table is looked up at to publish its value as another
    parameter: the core takes that value as a constant, and says nothing when a
    formula reads the parameter too.
    """
    store = model.parameters
    arguments = {store.table(table).evaluated_at.casefold() for table in store.table_names()}
    names = [name for name in names if name.casefold() not in arguments]
    if not names:
        return []
    if probe(names):
        return list(names)
    return [name for name in names if probe([name])]
