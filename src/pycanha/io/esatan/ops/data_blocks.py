"""The statements ESATAN writes from the expressions of ``$NODES`` and ``$CONDUCTORS``.

An entity given by an expression (``QI = QLOAD * 2.0;``, ``GL(1, 2) = K1 * T1;``)
is computed again during the solution.  ESATAN's preprocessor writes the
assignment into the ``$VARIABLES1`` of the model that defines the entity, after
the user's statements or where they say ``GENMOR``, and a submodel's
``$VARIABLES1`` runs before that of the model above it.  So the expression has
the last word over a value the ``$VARIABLES1`` of its own model assigns, and not
over one assigned after ``GENMOR`` or by a model above.

What the user's statements read of such an entity is what the ``$VARIABLES1``
before left in it, at the temperatures of then.

pycanha's solvers evaluate all of these formulas before each ``$VARIABLES1``.
:class:`DataBlockFormulas` does what is left: it is told of the values the blocks
give to an entity with an expression, or to what an expression reads, and
evaluates again those that ESATAN would.  An expression whose data change after
its statement has run keeps its value until the next ``$VARIABLES1``.  A value
that stays is given again when the solver has evaluated the formulas without a
``$VARIABLES1`` after them, and so is, before the user's statements, the old
value of an entity they read.

The temperature of a node that is not a boundary one is an initial value: its
expression is computed with the first of those statements, unless a block has
already given the node a temperature.  Which of the two an expression of ``T``
is follows the status of the node, when a block changes it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pycanha_core as pcc

from pycanha.tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    from .entities import Place, ThermalModelView

__all__ = ["DataBlockFormulas"]


class DataBlockFormulas:
    """The data blocks' expressions of the model of ``view``, evaluated when ESATAN does.

    ``fixed`` gives the entities whose expression is a number for the whole run
    (it names INTEGER constants only), with that number: the model has no
    formula for them.  ``initial`` computes the initial temperatures [K] given
    by an expression, by node key, leaving out the nodes it is given, and
    ``temperature`` that of one of those nodes with the values of now.
    ``evaluate`` evaluates every formula; by default the model's own.
    ``models`` gives the submodel that defines a conductor between nodes of
    others (``"MID:LEAF"``, or ``""`` for the main model).
    ``read`` holds the entities the ``$VARIABLES1`` may read, and the kind alone
    (``("QI",)``) of those it may read any of.
    """

    def __init__(
        self,
        view: ThermalModelView,
        *,
        fixed: Mapping[Place, float] | None = None,
        initial: Callable[[Collection[int]], Mapping[int, float]] | None = None,
        temperature: Callable[[int], float] | None = None,
        evaluate: Callable[[], None] | None = None,
        models: Mapping[Place, str] | None = None,
        read: Collection[Place] = (),
    ) -> None:
        self._view = view
        self._fixed = dict(fixed or {})
        self._initial = initial
        self._compute = evaluate
        self._models = {place: _core_name(model) for place, model in (models or {}).items()}
        self._formulas: dict[Place, Any] = {}
        # What an expression reads -> the entities it gives.
        self._readers: dict[Place, list[Place]] = {}
        for formula in getattr(getattr(view.tmm, "formulas", None), "formulas", ()):
            place = _place(formula.entity)
            self._formulas[place] = formula
            names = [("", name.upper()) for name in formula.parameter_dependencies]
            for read_place in {*names, *map(_place, formula.entity_dependencies)}:
                self._readers.setdefault(read_place, []).append(place)
        self._followers: dict[Place, dict[str, list[Place]]] = {}
        # Of each model, the data that changed since its statements last ran.
        self._late: dict[str, set[Place]] = {}
        self._waiting = set(initial(())) if initial is not None else set()
        self._starting = frozenset(self._waiting)
        self._temperature = temperature
        # The nodes of those that a block has made a boundary, and the
        # expressions of the boundary nodes that one has made diffusive.
        self._bounded: set[int] = set()
        self._changed: set[int] = set()
        self._set_aside: dict[Place, Any] = {}
        self._settled: set[int] = set()
        self._assigned: set[Place] = set()
        self._stale = False
        self._kept: dict[Place, float] = {}
        # Of the entities they give, those a statement reads, or another expression.
        self._read = [
            p for p in self._formulas if p in read or (p[0],) in read or p in self._readers
        ]
        self._order = list(self._formulas)
        self._left: dict[Place, float] = {}
        self._on_temperatures = any(place[0] == "T" for place in self._readers)
        temperatures = {("T", key) for key in self._waiting}
        given = {*self._formulas, *self._fixed}
        statuses = {("STATUS", place[1]) for place in (*given, *temperatures) if place[0] == "T"}
        followed = {*given, *self._readers, *temperatures, *statuses}
        view.follow(followed, self._note, expressions=given)

    def _note(self, place: Place) -> None:
        """A block gave ``place`` a value, or the node of ``("STATUS", key)`` a status."""
        if place[0] == "STATUS":
            self._note_status(int(place[1]))
            return
        if place in self._formulas or place in self._fixed:
            self._assigned.add(place)
        if place in self._readers:
            for model in self._followers_of(place):
                self._late.setdefault(model, set()).add(place)
        if place in self._left:
            self._left[place] = self._value(place)
        if place[0] == "T" and place[1] in self._waiting:
            self._settled.add(int(place[1]))

    def _note_status(self, key: int) -> None:
        if key not in self._starting:
            self._changed.add(key)
        elif self._view.node_status(key) == "B":
            self._bounded.add(key)
        else:
            self._bounded.discard(key)

    # -- when ESATAN evaluates them ----------------------------------------------

    def follow_statuses(self) -> None:
        """Before a solver starts: only a boundary node's temperature is its expression."""
        for key in self._changed:
            place = ("T", key)
            if self._view.node_status(key) == "B":
                self._take_back(place)
            else:
                self._leave_out(place)
        self._changed.clear()

    def evaluate_all(self) -> None:
        """Every expression, whatever the blocks assigned before."""
        self.follow_statuses()
        self._set_bounded()
        self._evaluate()
        self._give(self._fixed)
        self._stale = False
        self._late.clear()
        self._assigned.clear()
        self._kept.clear()
        self._left = self._values_to_read()
        self._set_initial()

    def temperatures_moved(self) -> None:
        """The temperatures are others than those the solver evaluated the formulas at."""
        self._stale = self._stale or self._on_temperatures

    def begin(self) -> None:
        """Before a round of ``$VARIABLES1``: what the one before left is there to read."""
        self._kept.clear()
        self._give(self._left)
        self._assigned.update(self._left)

    def statements_of(self, submodel: str) -> None:
        """The statements of one model, ``"MID:LEAF"`` or ``""`` for the main one."""
        model = _core_name(submodel)
        mine = {place for place in self._assigned if self._model(place) == model}
        self._assigned -= mine
        self._set_bounded(model)
        if self._late.pop(model, None) or self._stale:
            others = self._values_that_stay()
            self._evaluate()
            self._give(others)
            self._stale = False
        else:
            self._give({p: self._formulas[p].get_value() for p in mine if p in self._formulas})
        self._give({place: self._fixed[place] for place in mine if place in self._fixed})

    def statements_now(self, submodel: str) -> None:
        """The statements of one model where a block of it says ``GENMOR``."""
        self._stale = True
        self.statements_of(submodel)
        self._set_initial(_core_name(submodel))

    def end(self) -> None:
        """After a round of ``$VARIABLES1``: what is not the value of its expression stays."""
        self._set_initial()
        self._waiting.clear()
        self._kept = self._values_that_stay()
        self._left = self._values_to_read()

    def hold(self) -> None:
        """Give again the values that stay, once the solver has evaluated the formulas."""
        self._give(self._kept)

    # -- helpers -------------------------------------------------------------------

    def _evaluate(self) -> None:
        """Every formula, also while a solver keeps them from being evaluated."""
        formulas: Any = getattr(self._view.tmm, "formulas", None)
        active = getattr(formulas, "active", True)
        if not active:
            formulas.active = True
        try:
            if self._compute is not None:
                self._compute()
            elif self._formulas:
                formulas.apply_formulas()
        finally:
            if not active:
                formulas.active = False

    def _values_that_stay(self) -> dict[Place, float]:
        """The values assigned over an expression, or computed before its data changed."""
        stay = set(self._assigned)
        for model, changed in self._late.items():
            for place in changed:
                stay.update(self._followers_of(place)[model])
        return {place: self._value(place) for place in stay}

    def _followers_of(self, place: Place) -> dict[str, list[Place]]:
        """The entities whose expression reads ``place``, or one that does, by model."""
        found = self._followers.get(place)
        if found is None:
            reached = dict.fromkeys(self._readers[place])
            queue = list(reached)
            for follower in queue:  # It grows with the expressions that read an expression.
                new = [one for one in self._readers.get(follower, ()) if one not in reached]
                reached.update(dict.fromkeys(new))
                queue += new
            found = {}
            for follower in reached:
                found.setdefault(self._model(follower), []).append(follower)
            self._followers[place] = found
        return found

    def _set_initial(self, model: str | None = None) -> None:
        """The initial temperatures given by an expression; those of one model for good."""
        if self._initial is None or not self._waiting:
            return
        for key, value in self._initial(self._settled).items():
            if model is None or self._model(("T", key)) == model:
                node_keys.set_value(self._view.tmm.nodes, "T", key, value)
                if model is not None:
                    self._settled.add(key)

    def _set_bounded(self, model: str | None = None) -> None:
        """The temperatures given by an expression of the nodes a block has made a boundary."""
        if self._temperature is None:
            return
        for key in self._bounded:
            if model is None or self._model(("T", key)) == model:
                value = self._temperature(key)
                node_keys.set_value(self._view.tmm.nodes, "T", key, value)
                self._stale = self._stale or ("T", key) in self._readers

    def _leave_out(self, place: Place) -> None:
        """The expression of a boundary temperature, once the node is not a boundary."""
        if place in self._fixed:
            self._set_aside[place] = self._fixed.pop(place)
        elif place in self._formulas:
            formula = self._formulas.pop(place)
            self._set_aside[place] = formula.clone()
            self._view.tmm.formulas.remove_formula(formula.entity)
        self._assigned.discard(place)
        self._kept.pop(place, None)
        self._left.pop(place, None)

    def _take_back(self, place: Place) -> None:
        """The expression of a boundary temperature, once the node is a boundary again."""
        expression = self._set_aside.pop(place, None)
        if expression is None:
            return
        self._assigned.add(place)
        if isinstance(expression, float):
            self._fixed[place] = expression
            return
        if place in self._read:
            self._left[place] = self._value(place)
        # In the order of the file, which is the one they are evaluated in.
        after = [p for p in self._order[self._order.index(place) + 1 :] if p in self._formulas]
        again = {place: expression, **{p: self._formulas[p].clone() for p in after}}
        formulas = self._view.tmm.formulas
        for one in after:
            formulas.remove_formula(self._formulas[one].entity)
        for one, formula in again.items():
            formulas.add_formula(formula)
            self._formulas[one] = formulas.find(formula.entity)
        self._stale = True

    def _values_to_read(self) -> dict[Place, float]:
        return {place: self._value(place) for place in self._read if place in self._formulas}

    def _model(self, place: Place) -> str:
        """pycanha-core's name of the submodel that defines it, ``""`` for the main model."""
        if place in self._models:
            return self._models[place]
        names = {
            "" if submodel == node_keys.ROOT else self._view.tmm.submodel_name(submodel)
            for submodel in (node_keys.submodel(int(key)) for key in place[1:])
        }
        return names.pop() if len(names) == 1 else ""

    def _entity(self, place: Place) -> Any:
        formula = self._formulas.get(place)
        if formula is not None:
            return formula.entity
        entity = pcc.parameters.Entity
        types: Any = pcc.parameters.EntityType
        keys = [int(key) for key in place[1:]]
        return entity.from_keys(self._view.tmm.network, getattr(types, str(place[0])), *keys)

    def _value(self, place: Place) -> float:
        return float(self._entity(place).get_value())

    def _give(self, values: Mapping[Place, float]) -> None:
        for place, value in values.items():
            self._entity(place).set_value(value)


def _core_name(submodel: str) -> str:
    """pycanha-core's name of the submodel ``"MID:LEAF"``."""
    return submodel.replace(":", "__").lower()


def _place(entity: Any) -> Place:
    """What :class:`~.entities.ThermalModelView` calls the place of a core entity."""
    if entity.node_count == 1:
        return (entity.type.name, entity.key_1)
    return (entity.type.name, *sorted((entity.key_1, entity.key_2)))
