"""What changes between two thermal models: nodes, values and couplings.

The nodes of the two models are matched by number and, for those of a submodel, by
the name of the submodel::

    changes = pc.tmm.compare(before, after)
    print(changes)
    changes.to_csv("changes.csv")
    changes["GL"].nodes  # the pairs of nodes whose conductor changes
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

from . import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

__all__ = ["Changes", "ModelComparison", "compare"]

#: How many nodes the printed summary names.
_MOST_NAMED = 10
_COUPLINGS = ("GL", "GR", "GF")
_STEFAN = "STEFAN"
_ENTITIES = (*pcc.tmm.NodeAttribute.__members__, *_COUPLINGS, _STEFAN)
#: Two values are the same when they differ by less than this times the larger.
_RTOL = 1e-6


@dataclass(frozen=True)
class Changes:
    """Where one entity differs, and its value in the first and in the second model.

    ``nodes[i]`` is the node of ``first[i]`` and ``second[i]`` (``("12",)`` or
    ``("panel:12",)``) or, for a coupling, its two nodes. A coupling that one of the
    models does not have is zero there.
    """

    nodes: tuple[tuple[str, ...], ...] = ()
    first: NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    second: NDArray[np.float64] = field(default_factory=lambda: np.empty(0))

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def difference(self) -> NDArray[np.float64]:
        """The value in the second model less that in the first."""
        return self.second - self.first


@dataclass(frozen=True)
class ModelComparison:
    """What :func:`compare` found; ``print`` shows a summary.

    ``comparison["C"]`` has the :class:`Changes` of an entity: a node attribute
    (``"T"``, ``"C"``, ``"QI"``...), the couplings ``"GL"``, ``"GR"`` and ``"GF"``
    (one-way, from the first node to the second), or ``"STEFAN"``, the
    Stefan-Boltzmann constant, which is of no node. It is empty where nothing changes,
    and a name that is none of these is an error.
    """

    #: Nodes that only one of the models has.
    only_first: tuple[str, ...]
    only_second: tuple[str, ...]
    #: The type in each model, by name, of the nodes where it is not the same.
    types: dict[str, tuple[str, str]]
    #: The entities that change.
    changes: dict[str, Changes]
    #: How many nodes both models have.
    common: int
    #: The relative and the absolute tolerance of each entity.
    rtol: dict[str, float]
    atol: dict[str, float]

    def __getitem__(self, entity: str) -> Changes:
        return self.changes.get(_known(entity), Changes())

    @property
    def identical(self) -> bool:
        """Whether nothing of what is compared changes by more than the tolerance."""
        return not (self.only_first or self.only_second or self.types or self.changes)

    def to_csv(self, filepath: str | Path) -> None:
        """Write every change as CSV, a row each, replacing the file.

        A node that one of the models does not have is a row of the entity ``type``
        with that model's cell empty.
        """
        with Path(filepath).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("entity", "node_1", "node_2", "first", "second", "difference"))
            writer.writerows(("type", name, "", "present", "", "") for name in self.only_first)
            writer.writerows(("type", name, "", "", "present", "") for name in self.only_second)
            writer.writerows(("type", name, "", *both, "") for name, both in self.types.items())
            for entity, changes in self.changes.items():
                values = zip(changes.first, changes.second, changes.difference, strict=True)
                for nodes, numbers in zip(changes.nodes, values, strict=True):
                    pair = (*nodes, "", "")[:2]
                    writer.writerow((entity, *pair, *(f"{number:.10g}" for number in numbers)))

    def __str__(self) -> str:
        tolerance = f"relative tolerance {_tolerance_text(self.rtol)}"
        if any(self.atol.values()):
            tolerance += f"; absolute tolerance {_tolerance_text(self.atol)}"
        if self.identical:
            return f"No changes in {self.common} nodes and their couplings ({tolerance})"
        lines = [f"Changes from the first model to the second ({tolerance})"]
        lines.append(f"  nodes: {self.common} in both")
        for names, which in ((self.only_first, "first"), (self.only_second, "second")):
            if names:
                lines.append(f"  nodes only in the {which}: {_named(names)}")
        if self.types:
            lines.append(f"  type: {_named(tuple(self.types))}")
        lines += [f"  {entity}: {_summary(entity, one)}" for entity, one in self.changes.items()]
        return "\n".join(lines)


def compare(
    first: Any,
    second: Any,
    *,
    rtol: float | Mapping[str, float] = _RTOL,
    atol: float | Mapping[str, float] = 0.0,
) -> ModelComparison:
    """Compare the networks of two models as they are now.

    Compares which nodes each model has, their type and every value they hold (the
    temperature, the capacity, the heat loads, the area, the optical properties and
    the coordinates), the conductive, radiative and one-way couplings, and the
    Stefan-Boltzmann constant. Values set by formulas are compared as the last
    evaluation left them. The geometry, the parameters, the formulas, the heaters and
    the stored results are not compared.

    Parameters
    ----------
    first, second
        The models: a :class:`~pycanha.ThermalModel` or its TMM.
    rtol, atol
        Two values are the same when they differ by no more than ``rtol`` times the
        larger of the two, or by no more than ``atol`` in the unit of the entity. A
        number is for every entity; a mapping is for those it names, and the others
        keep the default. ``rtol={"GR": 0.05}, atol={"T": 0.1}`` is for two models
        with another ray tracing each: 5 % on the radiative couplings, whose
        statistical error is of that size, and 0.1 K on the temperatures.

    Returns
    -------
    ModelComparison
        The nodes, values and couplings that change. A coupling of value zero is the
        same as none.

    Raises
    ------
    KeyError
        If a tolerance is for an entity that is not compared.
    """
    relative, absolute = _tolerances(rtol, _RTOL), _tolerances(atol, 0.0)
    models = [_Network.read(first), _Network.read(second)]
    names = {name: None for model in models for name in model.names}
    index = {name: position for position, name in enumerate(names)}
    places = [np.fromiter((index[n] for n in m.names), np.int64, len(m.names)) for m in models]
    labels = list(names)
    common, in_first, in_second = np.intersect1d(
        places[0], places[1], assume_unique=True, return_indices=True
    )

    def changes(entity: str, nodes: NDArray[np.int64], a: ArrayLike, b: ArrayLike) -> Changes:
        """The rows of ``nodes`` (places in ``labels``) where ``a`` and ``b`` differ."""
        one, other = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        rows = np.flatnonzero(_differ(one, other, relative[entity], absolute[entity]))
        named = tuple(tuple(labels[place] for place in row) for row in nodes[rows].tolist())
        return Changes(named, one[rows], other[rows])

    found = {}
    for name, attribute in pcc.tmm.NodeAttribute.__members__.items():
        a, b = (np.asarray(m.tmm.nodes.get_values(attribute)) for m in models)
        found[name] = changes(name, common[:, None], a[in_first], b[in_second])
    for name in _COUPLINGS:
        pairs, a, b = _aligned(
            *(model.couplings(name, place) for model, place in zip(models, places, strict=True)),
            count=len(labels),
        )
        found[name] = changes(name, pairs, a, b)
    constants = [getattr(model.tmm, "stefan_boltzmann", np.nan) for model in models]
    nowhere = np.empty((1, 0), dtype=np.int64)
    found[_STEFAN] = changes(_STEFAN, nowhere, constants[:1], constants[1:])

    types = [np.array(model.types, dtype=np.str_) for model in models]
    a, b = types[0][in_first], types[1][in_second]
    return ModelComparison(
        only_first=tuple(labels[i] for i in np.setdiff1d(places[0], places[1]).tolist()),
        only_second=tuple(labels[i] for i in np.setdiff1d(places[1], places[0]).tolist()),
        types={labels[common[i]]: (str(a[i]), str(b[i])) for i in np.flatnonzero(a != b)},
        changes={name: one for name, one in found.items() if len(one)},
        common=len(common),
        rtol=relative,
        atol=absolute,
    )


@dataclass(frozen=True)
class _Network:
    """The nodes of a model: their keys, names and types, in internal order."""

    tmm: Any
    keys: NDArray[np.int64]
    names: list[str]
    types: list[str]

    @classmethod
    def read(cls, model: Any) -> _Network:
        tmm = model.tmm if hasattr(model, "tmm") else model
        keys = node_keys.keys(tmm)
        kinds = pcc.tmm.NodeType
        diffusive = int(tmm.nodes.num_diff_nodes)  # Every one of them before the boundary nodes.
        types = [kinds.DIFFUSIVE.name] * diffusive
        types += [kinds.BOUNDARY.name] * (len(keys) - diffusive)
        names = [node_keys.label(tmm, key) for key in keys]
        return cls(tmm, np.fromiter(keys, np.int64, len(keys)), names, types)

    def couplings(
        self, kind: str, places: NDArray[np.int64]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
        """The place of the two nodes of every coupling of a kind, and its value."""
        if kind == "GF":
            ends = node_keys.one_way_couplings(self.tmm)
        else:
            tmm = self.tmm
            store = tmm.conductive_couplings if kind == "GL" else tmm.radiative_couplings
            ends = node_keys.coupling_keys(store)
        order = np.argsort(self.keys)
        one, other = (
            places[order[np.searchsorted(self.keys, np.asarray(end, dtype=np.int64), sorter=order)]]
            for end in ends[:2]
        )
        if kind != "GF":
            one, other = np.minimum(one, other), np.maximum(one, other)
        return one, other, np.asarray(ends[2], dtype=np.float64)


def _aligned(
    first: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]],
    second: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]],
    *,
    count: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """The pairs of nodes that either has, and the value of each in both (zero for none)."""
    codes = [one * count + other for one, other, _ in (first, second)]
    pairs, place = np.unique(np.concatenate(codes), return_inverse=True)
    split = len(codes[0])
    a = np.bincount(place[:split], weights=first[2], minlength=len(pairs))
    b = np.bincount(place[split:], weights=second[2], minlength=len(pairs))
    return np.column_stack(np.divmod(pairs, max(count, 1))), a, b


def _known(entity: str) -> str:
    if entity not in _ENTITIES:
        msg = f"{entity!r} is not one of the entities compared: {', '.join(_ENTITIES)}"
        raise KeyError(msg)
    return entity


def _tolerances(given: float | Mapping[str, float], default: float) -> dict[str, float]:
    """The tolerance of each entity."""
    if isinstance(given, (int, float)):
        return dict.fromkeys(_ENTITIES, float(given))
    return dict.fromkeys(_ENTITIES, default) | {_known(one): float(v) for one, v in given.items()}


def _tolerance_text(tolerances: dict[str, float]) -> str:
    """The tolerance of most entities, and those with another."""
    most = Counter(tolerances.values()).most_common(1)[0][0]
    others = [f"{value:g} for {name}" for name, value in tolerances.items() if value != most]
    return ", ".join([f"{most:g}", *others])


def _differ(
    a: NDArray[np.float64], b: NDArray[np.float64], rtol: float, atol: float
) -> NDArray[np.bool_]:
    """Whether each pair of values differs; two that are not a number are the same."""
    with np.errstate(invalid="ignore"):
        close = np.abs(b - a) <= np.maximum(rtol * np.maximum(np.abs(a), np.abs(b)), atol)
    finite = np.isfinite(a) & np.isfinite(b)
    same: NDArray[np.bool_] = (a == b) | (np.isnan(a) & np.isnan(b)) | (finite & close)
    return ~same


def _named(names: tuple[str, ...]) -> str:
    """How many there are and the first of them."""
    more = ", ..." if len(names) > _MOST_NAMED else ""
    return f"{len(names)} ({', '.join(names[:_MOST_NAMED])}{more})"


def _summary(entity: str, changes: Changes) -> str:
    """How many values of an entity change and the largest change."""
    size = np.abs(changes.difference)
    most = int(np.argmax(np.where(np.isnan(size), np.inf, size)))
    largest = f"{changes.first[most]:.6g} -> {changes.second[most]:.6g}"
    if not changes.nodes[most]:
        return largest
    counts = f"{len(changes)} changed"
    if entity in _COUPLINGS:
        removed, added = (int(np.sum(one == 0.0)) for one in (changes.second, changes.first))
        both = len(changes) - removed - added
        counts = f"{removed} only in the first, {added} only in the second, {both} changed"
    return f"{counts}; the largest at {' - '.join(changes.nodes[most])}, {largest}"
