"""Formula collection managed by a thermal model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pycanha_core as pcc

from .formula import CallableFormula, GeneralFormula

if TYPE_CHECKING:
    from collections.abc import Callable


class Formulas(pcc.parameters.Formulas):
    def __init__(
        self,
        network: pcc.tmm.ThermalNetwork | None = None,
        parameters: pcc.parameters.Parameters | None = None,
    ) -> None:
        if (network is None) != (parameters is None):
            msg = "network and parameters must be provided together"
            raise ValueError(msg)

        if network is None:
            super().__init__()
        elif parameters is None:
            msg = "network and parameters must be provided together"
            raise ValueError(msg)
        else:
            super().__init__(network, parameters)

        self._context: object | None = None

    def _bind_model(self, context: object) -> None:
        """Set the model that the general formulas receive."""
        self._context = context

    def _get_context(self) -> object:
        if self._context is None:
            msg = "formulas are not bound to a model"
            raise RuntimeError(msg)
        return self._context

    def _entity(self, entity: pcc.parameters.Entity | str) -> pcc.parameters.Entity:
        if not isinstance(entity, str):
            return entity
        network = self.network
        if network is None:
            msg = "formulas are not associated with a network"
            raise RuntimeError(msg)
        found = pcc.parameters.Entity.from_string(network, entity)
        if found is None:
            msg = f"Unknown formula target {entity!r}"
            raise ValueError(msg)
        return found

    @property
    def general_formulas(self) -> list[GeneralFormula]:
        """The general formulas, in the order they run."""
        functions = [formula.function for formula in self if isinstance(formula, CallableFormula)]
        return [function for function in functions if isinstance(function, GeneralFormula)]

    def add_general_formula(
        self,
        entity: pcc.parameters.Entity | str,
        *,
        update: Callable[[Any], float],
        initial_value: float = 0.0,
        name: str | None = None,
    ) -> GeneralFormula:
        """Add a formula that writes ``update(model)`` to ``entity``.

        The target takes ``initial_value`` now. Like every formula it runs after
        the ones added before it, so it reads their results; to read those of
        formulas added later, move it with ``move_formula_to_end``.
        """
        target = self._entity(entity)
        if not target.exists():
            msg = f"{target.string_representation()} is not in the network"
            raise RuntimeError(msg)
        value = float(initial_value)
        general_formula = GeneralFormula(target, update, self._get_context, name=name)
        self.add_callable_formula(target, general_formula)
        general_formula.set_value(value)
        return general_formula
