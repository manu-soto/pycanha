"""Formula types linking parameters to thermal entities."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import pycanha_core as pcc

if TYPE_CHECKING:
    from collections.abc import Callable

DerivativeParameterRegistry = pcc.parameters.DerivativeParameterRegistry
Formula = pcc.parameters.Formula
FormulaDependencies = pcc.parameters.FormulaDependencies
FormulaIterator = pcc.parameters.FormulaIterator
FormulaKind = pcc.parameters.FormulaKind

# What a generator (a reader, the conduction builder, the orbit loads) hands
# to Formulas.add_generated_formulas and what it reports back.
FailedFormula = pcc.parameters.FailedFormula
FormulaTemplate = pcc.parameters.FormulaTemplate
GeneratedFormula = pcc.parameters.GeneratedFormula
GenerationReport = pcc.parameters.GenerationReport
NodeSlot = pcc.parameters.NodeSlot
NumberSlot = pcc.parameters.NumberSlot

# These add nothing on top of the pycanha-core versions, so they are
# re-exported rather than subclassed, like Formula above: an object handed back
# by the core is then already an instance of the ``pycanha.parameters`` name,
# which an empty subclass would not be.
CallableFormula = pcc.parameters.CallableFormula
ExpressionFormula = pcc.parameters.ExpressionFormula


def _deprecated(old: str, new: str) -> None:
    warnings.warn(
        f"{old} is deprecated since pycanha-core 0.25: use {new}",
        DeprecationWarning,
        stacklevel=3,
    )


class GeneralFormula:
    """A formula written as a Python function of the model.

    It is stored in the model's formulas as a callable formula: the collection
    calls it with the other formulas, also in every solver callback, and
    writes the value it returns to the target. ``update`` receives the model
    the formulas are bound to. With ``last`` it runs after every other
    formula (pycanha 0.24's order), otherwise at its place in the insertion
    order.
    """

    def __init__(
        self,
        entity: pcc.parameters.Entity,
        update: Callable[[Any], float],
        context_getter: Callable[[], object],
        name: str | None = None,
        last: bool = True,
    ) -> None:
        self._entity = entity
        self._update = update
        self._context_getter = context_getter
        self._value = math.nan
        self.name = name if name is not None else entity.string_representation()
        self.last = last

    def __call__(self) -> float:
        """Evaluate ``update`` and return the value; the collection writes it."""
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
        """The last value written to the target, NaN before the first."""
        return self._value

    def set_value(self, value: float) -> None:
        """Write ``value`` to the target now; the next apply overwrites it."""
        self._value = float(value)
        self._entity.set_value(self._value)

    def apply_formula(self) -> None:
        """Evaluate the formula and write the value to the target now."""
        self._entity.set_value(self())

    # Names of pycanha 0.24, kept for scripts written against it.

    def compile_formula(self) -> None:
        _deprecated("GeneralFormula.compile_formula", "nothing: formulas compile when applied")

    def apply_compiled_formula(self) -> None:
        _deprecated("GeneralFormula.apply_compiled_formula", "GeneralFormula.apply_formula()")
        self.apply_formula()

    @property
    def backing_formula(self) -> None:
        msg = (
            "GeneralFormula.backing_formula was removed with pycanha-core 0.25: the formula is "
            "a callable formula of the collection, formulas.find(formula.entity)"
        )
        raise AttributeError(msg)

    def __repr__(self) -> str:
        entity = self.entity.string_representation()
        return f"<GeneralFormula {self.name} -> {entity}>"
