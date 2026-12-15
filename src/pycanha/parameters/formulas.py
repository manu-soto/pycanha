"""Formula collection managed by a thermal model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pycanha_core as pcc

from .formula import GeneralFormula, _deprecated

if TYPE_CHECKING:
    from collections.abc import Callable


class Formulas(pcc.parameters.Formulas):
    """The formulas of a model.

    General formulas (``add_general_formula``) run after every other formula,
    as in pycanha 0.24, unless they are added with ``last=False``: a formula
    added through this collection goes in front of them, and a move keeps
    them at the end. Formulas added from C++ (a reader of the core, say) are
    not seen: call ``keep_general_formulas_last()`` after them.
    """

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

        self._general_formulas: list[GeneralFormula] = []
        self._tmm: pcc.tmm.ThermalMathematicalModel | None = None
        self._context: object | None = None

    def _bind_model(
        self,
        tmm: pcc.tmm.ThermalMathematicalModel,
        context: object | None = None,
    ) -> None:
        self._tmm = tmm
        self._context = tmm if context is None else context

    def _get_context(self) -> object:
        if self._context is None:
            msg = "formulas are not bound to a model"
            raise RuntimeError(msg)
        return self._context

    def _entity(self, entity: pcc.parameters.Entity | str) -> pcc.parameters.Entity:
        if not isinstance(entity, str):
            return entity
        if self._tmm is None:
            msg = "formulas are not bound to a model"
            raise RuntimeError(msg)
        return self._tmm.entity(entity)

    @staticmethod
    def _entity_key(entity: pcc.parameters.Entity | str) -> str:
        if isinstance(entity, str):
            return entity
        return entity.string_representation()

    @property
    def general_formulas(self) -> list[GeneralFormula]:
        return list(self._general_formulas)

    def _last_general_formulas(self) -> list[GeneralFormula]:
        return [formula for formula in self._general_formulas if formula.last]

    def keep_general_formulas_last(self) -> None:
        """Move the general formulas added with ``last=True`` to the end, in their order."""
        for formula in self._last_general_formulas():
            super().move_formula_to_end(formula.entity)

    def _in_front_of_general_formulas(self, target: pcc.parameters.Entity | str) -> None:
        # One move, not one per general formula: the general formulas stay at
        # the end, in their order, with the new formula just before them.
        last = self._last_general_formulas()
        if last:
            super().move_formula(self._entity_key(target), last[0].entity.string_representation())

    @staticmethod
    def _target_of(args: tuple[Any, ...], kwargs: dict[str, Any]) -> pcc.parameters.Entity | str:
        first: object = args[0] if args else kwargs.get("entity", kwargs.get("formula"))
        if isinstance(first, pcc.parameters.Formula):
            return first.entity
        if isinstance(first, (pcc.parameters.Entity, str)):
            return first
        msg = f"a formula needs a target (an Entity or a string), not {first!r}"
        raise TypeError(msg)

    def add_general_formula(
        self,
        entity: pcc.parameters.Entity | str,
        *,
        update: Callable[[object], float],
        initial_value: float = 0.0,
        name: str | None = None,
        last: bool = True,
    ) -> GeneralFormula:
        """Add a formula that writes ``update(model)`` to ``entity``.

        The target takes ``initial_value`` now. With ``last`` (the default)
        the formula runs after every other formula, as in pycanha 0.24, so it
        reads their values of the same apply. With ``last=False`` it runs at
        its place in the insertion order, like any formula of the core: a
        formula added after it reads its result, and ``move_formula`` places
        it elsewhere.
        """
        target = self._entity(entity)
        general_formula = GeneralFormula(target, update, self._get_context, name=name, last=last)
        super().add_callable_formula(target, general_formula)
        general_formula.set_value(float(initial_value))
        self._general_formulas.append(general_formula)
        if not last:
            self.keep_general_formulas_last()
        return general_formula

    def add_formula(self, *args: Any, **kwargs: Any) -> None:
        super().add_formula(*args, **kwargs)
        self._in_front_of_general_formulas(self._target_of(args, kwargs))

    def add_callable_formula(self, *args: Any, **kwargs: Any) -> None:
        super().add_callable_formula(*args, **kwargs)
        self._in_front_of_general_formulas(self._target_of(args, kwargs))

    def move_formula(self, *args: Any, **kwargs: Any) -> bool:
        moved = bool(super().move_formula(*args, **kwargs))
        if moved:
            self.keep_general_formulas_last()
        return moved

    def move_formula_to_end(self, *args: Any, **kwargs: Any) -> bool:
        moved = bool(super().move_formula_to_end(*args, **kwargs))
        if moved:
            self.keep_general_formulas_last()
        return moved

    def add_formulas(self, *args: Any, **kwargs: Any) -> None:
        super().add_formulas(*args, **kwargs)
        self.keep_general_formulas_last()

    def add_generated_formulas(self, *args: Any, **kwargs: Any) -> pcc.parameters.GenerationReport:
        report = super().add_generated_formulas(*args, **kwargs)
        self.keep_general_formulas_last()
        return report

    def remove_formula(self, entity: pcc.parameters.Entity | str) -> bool:
        removed = super().remove_formula(entity)
        if removed:
            entity_key = self._entity_key(entity)
            self._general_formulas = [
                formula
                for formula in self._general_formulas
                if formula.entity.string_representation() != entity_key
            ]
        return removed

    # Names of pycanha-core 0.24, kept for scripts written against it.

    def add_parameter_formula(
        self, entity: pcc.parameters.Entity | str, parameter: str
    ) -> pcc.parameters.Formula | None:
        _deprecated("Formulas.add_parameter_formula", "Formulas.add_formula(target, name)")
        self.add_formula(entity, parameter)
        return self.find(entity)

    def add_value_formula(
        self, entity: pcc.parameters.Entity | str, value: float
    ) -> pcc.parameters.Formula | None:
        _deprecated("Formulas.add_value_formula", "Formulas.add_formula(target, value)")
        self.add_formula(entity, float(value))
        return self.find(entity)

    def add_expression_formula(
        self, entity: pcc.parameters.Entity | str, expression: str
    ) -> pcc.parameters.Formula | None:
        _deprecated("Formulas.add_expression_formula", "Formulas.add_formula(target, expression)")
        self.add_formula(entity, expression)
        return self.find(entity)

    def create_parameter_formula(
        self, entity: pcc.parameters.Entity, parameter: str
    ) -> pcc.parameters.Formula:
        _deprecated("Formulas.create_parameter_formula", "Formulas.create_formula(entity, name)")
        return self.create_formula(entity, parameter)

    def apply_compiled_formulas(self) -> None:
        _deprecated("Formulas.apply_compiled_formulas", "Formulas.apply_formulas()")
        self.apply_formulas()
