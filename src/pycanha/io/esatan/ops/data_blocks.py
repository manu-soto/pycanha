"""The statements ESATAN writes from the expressions of ``$NODES`` and ``$CONDUCTORS``.

An entity given by an expression (``QI = QLOAD * 2.0;``, ``GL(1, 2) = K1 * T1;``)
is computed again during the solution.  ESATAN's preprocessor writes the
assignment into the ``$VARIABLES1`` of the model that defines the entity, after
the user's statements or where they say ``GENMOR``, and a submodel's
``$VARIABLES1`` runs before that of the model above it.  So the expression has
the last word over a value the ``$VARIABLES1`` of its own model assigns, and not
over one assigned after ``GENMOR`` or by a model above.

What anything else reads of such an entity, a statement of the user or a heater,
is what those assignments left in it when they last ran.

:class:`DataBlockFormulas` evaluates the formulas there, and keeps pycanha's
solvers from evaluating them at any other time (:meth:`DataBlockFormulas.alone`).
It is told of the values the blocks give to an entity with an expression, or to
what an expression reads.  A direct solve of a time step, which goes on where
ESATAN's iteration has stopped changing them, has them at the temperatures of now
between two ``$VARIABLES1`` (:meth:`DataBlockFormulas.refresh`).

The temperature of a node that is not a boundary one is an initial value: its
expression is computed with the first of those statements, unless a block has
already given the node a temperature.  Which of the two an expression of ``T``
is follows the status of the node, when a block changes it.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pycanha_core as pcc

from pycanha.tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping

    from .entities import Place, ThermalModelView

__all__ = ["DataBlockFormulas"]

#: What changes without a block: the temperatures, and the loads a heater gives.
_MOVING = ("T", "QI", "QR")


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
        self._order = list(self._formulas)
        # Of the entities they give, those a statement reads, or another expression.
        self._read = [
            p for p in self._formulas if p in read or (p[0],) in read or p in self._readers
        ]
        # Those that evaluating every formula once more may change, or evaluate too early.
        self._keep = self._not_again()
        self._apart: dict[str, list[Place]] = {}
        # The models with an expression of what changes without a block.
        self._live = {self._model(place) for place in self._keep}
        for place in self._readers:
            if place[0] in _MOVING or place == ("", "TIME"):
                self._live.update(self._followers_of(place))
        self._started = False
        self._in_round = False
        self._ran: set[str] = set()
        self._left: dict[Place, float] | None = None
        temperatures = {("T", key) for key in self._waiting}
        given = {*self._formulas, *self._fixed}
        statuses = {("STATUS", place[1]) for place in (*given, *temperatures) if place[0] == "T"}
        followed = {*given, *self._readers, *temperatures, *statuses}
        view.follow(followed, self._note, expressions=given)

    def placed_by_blocks(self, submodels: Iterable[str]) -> None:
        """The submodels whose ``$VARIABLES1`` says where the statements go: it may skip them."""
        names = {_core_name(submodel) for submodel in submodels}
        self._keep.update(place for place in self._formulas if self._model(place) in names)

    def reads(self, place: Place, names: Iterable[str]) -> bool:
        """Whether the expression of ``place`` reads one of ``names``, itself or through another."""
        return any(
            place in found
            for name in names
            if ("", name) in self._readers
            for found in self._followers_of(("", name)).values()
        )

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
        if self._left is not None and place in self._left:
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

    @contextmanager
    def alone(self) -> Iterator[None]:
        """While a solver runs: it leaves the formulas to these."""
        formulas: Any = getattr(self._view.tmm, "formulas", None)
        active = getattr(formulas, "active", None)
        if active is None:
            yield
            return
        formulas.active = False
        try:
            yield
        finally:
            formulas.active = active

    def start(self) -> frozenset[int]:
        """Before a solution: the first finds a value in every entity not assigned yet.

        Gives the nodes whose temperature has none in ESATAN until the first
        statements have run.
        """
        self.follow_statuses()
        if self._started:
            return frozenset()
        self._started = True
        without = self._waiting - self._settled
        without |= {
            int(place[1])
            for place in (*self._formulas, *self._fixed)
            if place[0] == "T"
            and place not in self._assigned
            and self._model(place) not in self._ran
        }
        given = [p for p in self._formulas if p in self._assigned or self._model(p) in self._ran]
        values = {place: self._value(place) for place in given}
        self._evaluate()
        self._give(values)
        self._set_initial()
        return frozenset(without)

    def begin(self) -> None:
        """Before a round of ``$VARIABLES1``: what the one before left is there to read."""
        self._in_round = True
        self._ran.clear()
        if self._left is not None:
            self._give(self._left)
            self._left = None

    def statements_of(self, submodel: str) -> None:
        """The statements of one model, ``"MID:LEAF"`` or ``""`` for the main one."""
        model = _core_name(submodel)
        self._ran.add(model)
        mine = {place for place in self._assigned if self._model(place) == model}
        self._assigned -= mine
        self._give({place: self._fixed[place] for place in mine if place in self._fixed})
        self._set_bounded(model)
        if self._late.pop(model, None) or mine or model in self._live:
            others = self._values_that_stay(self._others(model))
            self._evaluate()
            self._give(others)
        self._give(self._boundary_again(model))
        self._set_initial(model)

    def statements_now(self, submodel: str) -> None:
        """The statements of one model where a block of it says ``GENMOR``."""
        self.statements_of(submodel)

    def end(self) -> None:
        """After a round of ``$VARIABLES1``."""
        self._set_initial()
        self._waiting.clear()
        self._in_round = False

    def refresh(self) -> None:
        """The expressions at the temperatures of now, with no ``$VARIABLES1``.

        What is not the value of its expression stays, and so does what the
        last ``$VARIABLES1`` did not get to.
        """
        if not self._live:
            return
        if self._left is None:
            self._left = {p: self._value(p) for p in self._read if p in self._formulas}
        stay = self._values_that_stay(p for p in self._keep if self._model(p) not in self._ran)
        self._evaluate()
        self._give(stay)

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
        except pcc.solvers.ModelChangedError:
            # A block has changed the network, and the solver that has yet to
            # be started again does not let the formulas follow it all at once.
            for formula in self._formulas.values():
                formula.entity.set_value(formula.get_value())
        finally:
            if not active:
                formulas.active = False

    def _values_that_stay(self, more: Iterable[Place]) -> dict[Place, float]:
        """The values assigned over an expression, or computed before its data changed."""
        stay = {place for place in self._assigned if place in self._formulas}
        # One just made diffusive: its expression goes when the solver starts again.
        stay.update(
            ("T", key)
            for key in self._changed
            if ("T", key) in self._formulas and self._view.node_status(key) != "B"
        )
        for model, changed in self._late.items():
            for place in changed:
                stay.update(self._followers_of(place)[model])
        stay.update(place for place in more if place in self._formulas)
        return {place: self._value(place) for place in stay}

    def _others(self, model: str) -> list[Place]:
        """The entities of the other models that evaluating all the formulas would change.

        Nothing has moved since their own statements in the same round, or
        nobody sees them until then, but for those of :meth:`_not_again` and
        the ones somebody reads.
        """
        if not self._in_round:
            return [place for place in self._order if self._model(place) != model]
        found = self._apart.get(model)
        if found is None:
            keep = self._keep.union(self._read)
            found = [p for p in self._order if p in keep and self._model(p) != model]
            self._apart[model] = found
        return found

    def _not_again(self) -> set[Place]:
        """The entities whose expression may give another value when it is evaluated again.

        It reads that of a later expression, or its own, as the evaluation
        before left it.
        """
        rank = {place: i for i, place in enumerate(self._order)}
        found: set[Place] = set()
        for place, readers in self._readers.items():
            if place in rank:
                found.update(one for one in readers if rank[one] <= rank[place])
        for place in list(found):
            if place in self._readers:
                found.update(*self._followers_of(place).values())
        return found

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

    def _boundary_again(self, model: str) -> dict[Place, float]:
        """The expressions of the nodes just made a boundary again, before a solver has them."""
        found: dict[Place, float] = {}
        for key in self._changed:
            expression = self._set_aside.get(("T", key))
            if expression is None or self._model(("T", key)) != model:
                continue
            if self._view.node_status(key) == "B":
                value = expression if isinstance(expression, float) else expression.get_value()
                found["T", key] = value
        return found

    def _set_bounded(self, model: str | None = None) -> None:
        """The temperatures given by an expression of the nodes a block has made a boundary."""
        if self._temperature is None:
            return
        for key in self._bounded:
            if model is None or self._model(("T", key)) == model:
                value = self._temperature(key)
                node_keys.set_value(self._view.tmm.nodes, "T", key, value)

    def _leave_out(self, place: Place) -> None:
        """The expression of a boundary temperature, once the node is not a boundary."""
        if place in self._fixed:
            self._set_aside[place] = self._fixed.pop(place)
        elif place in self._formulas:
            formula = self._formulas.pop(place)
            self._set_aside[place] = formula.clone()
            self._view.tmm.formulas.remove_formula(formula.entity)
        self._assigned.discard(place)
        if self._left is not None:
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
        # In the order of the file, which is the one they are evaluated in.
        after = [p for p in self._order[self._order.index(place) + 1 :] if p in self._formulas]
        again = {place: expression, **{p: self._formulas[p].clone() for p in after}}
        formulas = self._view.tmm.formulas
        for one in after:
            formulas.remove_formula(self._formulas[one].entity)
        for one, formula in again.items():
            formulas.add_formula(formula)
            self._formulas[one] = formulas.find(formula.entity)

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
