"""Formula types linking parameters to thermal entities."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import pycanha_core as pcc

if TYPE_CHECKING:
    from collections.abc import Callable

DerivativeParameterRegistry = pcc.parameters.DerivativeParameterRegistry
Formula = pcc.parameters.Formula

# These add nothing on top of the pycanha-core versions, so they are
# re-exported rather than subclassed, like Formula above: an object handed back
# by the core is then already an instance of the ``pycanha.parameters`` name,
# which an empty subclass would not be.
CallableFormula = pcc.parameters.CallableFormula
ExpressionFormula = pcc.parameters.ExpressionFormula
FailedFormula = pcc.parameters.FailedFormula
FormulaDependencies = pcc.parameters.FormulaDependencies
FormulaIterator = pcc.parameters.FormulaIterator
FormulaKind = pcc.parameters.FormulaKind
FormulaTemplate = pcc.parameters.FormulaTemplate
GeneratedFormula = pcc.parameters.GeneratedFormula
GenerationReport = pcc.parameters.GenerationReport
NodeSlot = pcc.parameters.NodeSlot
NumberSlot = pcc.parameters.NumberSlot


class GeneralFormula:
    """A formula written as a Python function of the model.

    :meth:`Formulas.add_general_formula` makes it and stores it in the model as
    a :class:`CallableFormula`, so it runs with the other formulas, at its
    position in the insertion order, and also during a solve. ``update``
    receives the model and returns the value of the target.
    """

    def __init__(
        self,
        entity: pcc.parameters.Entity,
        update: Callable[[Any], float],
        context_getter: Callable[[], object],
        name: str | None = None,
    ) -> None:
        self._entity = entity
        self._update = update
        self._context_getter = context_getter
        self._value = math.nan
        self.name = name if name is not None else entity.string_representation()

    def __call__(self) -> float:
        """Run ``update`` and return its value; the collection writes it to the target."""
        self._value = float(self._update(self._context_getter()))
        return self._value

    @property
    def entity(self) -> pcc.parameters.Entity:
        return self._entity

    @property
    def parameter_dependencies(self) -> list[str]:
        return []

    def calculate_derivatives(self) -> None:
        return None

    def get_derivative_values(self) -> None:
        return None

    def get_value(self) -> float:
        """The last value given to the target."""
        return self._value

    def set_value(self, value: float) -> None:
        """Write a value to the target. The next time the formulas are applied replaces it."""
        self._value = float(value)
        if not self._entity.set_value(self._value):
            msg = f"{self._entity.string_representation()} cannot be written"
            raise RuntimeError(msg)

    def apply_formula(self) -> None:
        """Run ``update`` and write its value to the target, without the other formulas."""
        self.set_value(self())

    def __repr__(self) -> str:
        entity = self.entity.string_representation()
        return f"<GeneralFormula {self.name} -> {entity}>"
