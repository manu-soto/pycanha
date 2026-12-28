"""Orbital loads written into a thermal model as tables against time.

:func:`orbital_loads` gathers what an orbit puts on the spacecraft -- absorbed
sunlight, albedo and planet infrared -- over one time line, and
:meth:`OrbitalLoads.write` stores it in a thermal model: one table against
time per node and load, of origin ``orbital_loads``, and on the node's
``QS``, ``QA`` or ``QE`` a formula that calls it at the solver's time
(``QS12 = orbit_qs_12(time)``). The solver then sees the loads interpolated
linearly between positions::

    loads = orb.orbital_loads(tl, maps, sunlight=sunlight)
    loads.write(model)                    # one orbit, repeated over the transient

A periodic table repeats one orbit for any number of orbits; a sequence holds
its end values outside the time line, and the solver reports the queries out
of its range. Writing again replaces everything the last write produced.

Loads whose faces have an absorptance that is a table of temperature
(:class:`~pycanha.orbit.TabledShares`) follow the node's temperature: the
light arriving at the faces of each table, their share divided by the
traced absorptance, gets a table of its own, ``orbit_qs_<n>_<j>``, and the
formula adds it times the change of the absorptance since the trace::

    QS12 = orbit_qs_12(time) + orbit_qs_12_1(time) * (alpha_paint(T12) - 0.3)

which is exact for the light those faces take straight or by specular
paths. Where the table gives the traced absorptance the change is exactly
zero, so the load is bit-identical to the one written without tables,
whatever the absorptance. What it misses is bounded by
:meth:`~pycanha.orbit.NodeLoads.rescaled`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pycanha_core as pcc

from pycanha.tmm import keys as node_keys

from .planet import planet_loads

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from numpy.typing import NDArray

    from .loads import NodeLoads, TabledColumns
    from .planet import DirectionMaps
    from .sunlight import Sunlight
    from .timeline import Timeline

__all__ = ["LoadTables", "OrbitalLoads", "orbital_loads", "remove_orbital_loads", "table_name"]

#: The loads, in writing order, and the node entry each one drives.
_ENTRIES = {"solar": "QS", "albedo": "QA", "infrared": "QE"}
#: Two times closer than this share of the period are the same instant.
_SAME_TIME = 1e-9


def table_name(kind: str, node: int, share: int = 0, *, submodel: str = "") -> str:
    """The table :meth:`OrbitalLoads.write` gives one load of a node, e.g. ``orbit_qs_12``.

    ``kind`` is ``"solar"``, ``"albedo"`` or ``"infrared"``. ``share`` > 0
    names the table of the node's ``share``-th tabled column, e.g.
    ``orbit_qs_12_1``. ``submodel`` is the name of the node's submodel, when it
    is of one: ``orbit_qs_panel__12``.
    """
    if kind not in _ENTRIES:
        msg = f"kind is one of {', '.join(_ENTRIES)}; got {kind!r}"
        raise ValueError(msg)
    # Two underscores: a submodel's name may end in _1, as the table of a share does.
    owner = f"{submodel.lower()}__" if submodel else ""
    name = f"orbit_{_ENTRIES[kind].lower()}_{owner}{int(node)}"
    return name if share == 0 else f"{name}_{int(share)}"


@dataclass(frozen=True, kw_only=True)
class LoadTables:
    """What :meth:`OrbitalLoads.write` did to a model.

    ``period`` is the period of the tables [s], ``None`` for a sequence.
    ``end_mismatch`` is, per load written periodic, the largest difference
    between a node's load at the last and at the first position [W].
    ``kept_user_tables`` are tables of the user that have a writer's name:
    they stay and their node gets no formula. ``kept_user_formulas`` are the
    targets whose user formula stays. ``failed`` lists the formulas the model
    refused, as (target, reason).
    """

    periodic: bool
    period: float | None
    tables: int
    formulas: int
    removed: tuple[str, ...] = ()
    end_mismatch: dict[str, float] = field(default_factory=dict)
    kept_user_tables: tuple[str, ...] = ()
    kept_user_formulas: tuple[str, ...] = ()
    failed: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, eq=False, kw_only=True)
class OrbitalLoads:
    """Absorbed sunlight, albedo and planet infrared over one time line [W].

    Each is a :class:`~pycanha.orbit.NodeLoads` or ``None`` when not computed;
    they share the positions' times and may cover different nodes. A load on
    a node of a submodel names the node by its key (:mod:`pycanha.tmm.keys`;
    the key of any other node is its number).
    """

    solar: NodeLoads | None = None
    albedo: NodeLoads | None = None
    infrared: NodeLoads | None = None

    def __post_init__(self) -> None:
        given = self.kinds()
        if not given:
            msg = "give at least one of solar, albedo and infrared"
            raise ValueError(msg)
        times = list(given.values())
        if any(not np.array_equal(times[0].time, other.time) for other in times[1:]):
            msg = "solar, albedo and infrared must share the same times"
            raise ValueError(msg)

    @property
    def time(self) -> NDArray[np.float64]:
        """The positions' times [s]."""
        return next(iter(self.kinds().values())).time

    def kinds(self) -> dict[str, NodeLoads]:
        """The loads given, by kind, in the order solar, albedo, infrared."""
        found = {kind: getattr(self, kind) for kind in _ENTRIES}
        return {kind: loads for kind, loads in found.items() if loads is not None}

    def write(
        self,
        model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel,
        *,
        periodic: bool = True,
        period: float | None = None,
        end_tolerance: float = 1e-6,
    ) -> LoadTables:
        """Write the loads into ``model`` as tables of origin ``orbital_loads``.

        Per node and kind, a linear table of the load against time
        (:func:`table_name`) and a formula on the node's ``QS`` (solar), ``QA``
        (albedo) or ``QE`` (infrared) that calls it at ``time``; the formulas
        of a kind go in one call. Each table has one reader, so the formula
        calls it: a table evaluated at ``time`` would publish one parameter per
        table, at a higher cost per callback. The model's generator rules
        apply: the tables and formulas of an earlier write are replaced, the
        ones this write no longer produces removed, and the entries they drove
        set to zero. A user formula on a target stays, and so does a user table
        with a writer's name; both are reported.

        ``periodic`` repeats the loads with a period: by default the time
        line's span, for a time line that ends where it started (one full
        orbit); its first and last loads must then agree within
        ``end_tolerance`` times the largest load of their kind, and the last
        are set equal to the first. With ``period`` longer than the span the
        table closes with a segment back to the first loads at the first time
        plus ``period``. ``periodic=False`` writes a sequence that holds its
        end values outside the time line.

        Nothing in the model changes when an argument or a node is refused.
        The formulas go to the end of the model's list: a formula added
        earlier that reads one of these entries sees its previous value.
        """
        tmm = _tmm(model)
        x, data, mismatch, table_period = _table_data(
            self, tmm, periodic=periodic, period=period, end_tolerance=end_tolerance
        )
        _check_model(tmm, data)
        return _write(tmm, x, data, periodic=periodic, period=table_period, mismatch=mismatch)


def orbital_loads(
    timeline: Timeline,
    maps: DirectionMaps | None = None,
    *,
    sunlight: Sunlight | None = None,
) -> OrbitalLoads:
    """The loads of one time line, from planet maps and from a sunlight cache.

    Planet infrared and albedo come from ``maps``
    (:func:`~pycanha.orbit.planet_loads`), sunlight from ``sunlight``
    (:meth:`~pycanha.orbit.Sunlight.loads`). Either may be left out, but at
    least one load must come out.
    """
    planet = planet_loads(timeline, maps) if maps is not None else None
    return OrbitalLoads(
        solar=sunlight.loads(timeline) if sunlight is not None else None,
        albedo=planet.albedo if planet is not None else None,
        infrared=planet.infrared if planet is not None else None,
    )


def remove_orbital_loads(model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel) -> int:
    """Remove the tables and formulas of origin ``orbital_loads`` and zero the entries they drove.

    Returns the number of tables removed.
    """
    tmm = _tmm(model)
    driven = _driven_entries(tmm)
    tmm.formulas.remove_formulas(pcc.parameters.Origin.ORBITAL_LOADS)
    old = _orbital_tables(tmm)
    for name in old:
        tmm.parameters.remove_table(name)
    _zero(driven.values())
    return len(old)


# ---------------------------------------------------------------------- preparation (no model)


@dataclass(frozen=True)
class _Kind:
    nodes: NDArray[np.int64]
    values: NDArray[np.float64]  # (table points, nodes + tabled columns)
    columns: TabledColumns | None = None

    def node_of(self, column: int) -> int:
        """The node of a column of ``values``."""
        n = self.nodes.size
        if column < n or self.columns is None:
            return int(self.nodes[column])
        return int(self.columns.nodes[column - n])


def _table_data(
    loads: OrbitalLoads,
    tmm: pcc.tmm.ThermalMathematicalModel,
    *,
    periodic: bool,
    period: float | None,
    end_tolerance: float,
) -> tuple[NDArray[np.float64], dict[str, _Kind], dict[str, float], float | None]:
    """The tables' x, the values per kind, the end mismatch per kind and the period."""
    time, data = _checked(loads)
    if not periodic:
        if period is not None:
            msg = "period is for periodic tables"
            raise ValueError(msg)
        return time, data, {}, None
    if not end_tolerance >= 0.0:
        msg = f"end_tolerance must not be negative, got {end_tolerance}"
        raise ValueError(msg)
    if period is not None and not (math.isfinite(period) and period > 0.0):
        msg = f"period must be positive, got {period}"
        raise ValueError(msg)

    span = float(time[-1] - time[0])
    mismatch = {
        kind: float(np.max(np.abs(k.values[-1] - k.values[0]), initial=0.0))
        for kind, k in data.items()
    }
    if period is None or abs(period - span) <= _SAME_TIME * period:
        # the time line is one period: its last loads become the first ones
        for kind, k in data.items():
            _check_ends(tmm, kind, k, mismatch[kind], end_tolerance)
            k.values[-1] = k.values[0]
        return time, data, mismatch, span
    if period < span:
        msg = f"the time line spans {span:.6g} s, more than the period of {period:.6g} s"
        raise ValueError(msg)
    # a segment back to the first loads closes the period
    closed = np.append(time, time[0] + period)
    for kind, k in data.items():
        data[kind] = _Kind(
            nodes=k.nodes, values=np.vstack([k.values, k.values[:1]]), columns=k.columns
        )
    return closed, data, mismatch, float(period)


def _checked(loads: OrbitalLoads) -> tuple[NDArray[np.float64], dict[str, _Kind]]:
    """The times and a copy of the loads, refused when a table could not hold them."""
    time = np.asarray(loads.time, dtype=np.float64)
    if time.size < 2:
        msg = "a load table needs at least two positions"
        raise ValueError(msg)
    if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0.0):
        msg = "the positions' times must be finite and increase strictly"
        raise ValueError(msg)
    data: dict[str, _Kind] = {}
    for kind, given in loads.kinds().items():
        if not np.all(np.isfinite(given.values)):
            msg = f"the {kind} loads are not all finite"
            raise ValueError(msg)
        numbers, _ = node_keys.split_arrays(given.nodes)
        if np.any(numbers < 0) or np.unique(given.nodes).size != given.nodes.size:
            msg = f"the {kind} loads need distinct, non-negative node numbers"
            raise ValueError(msg)
        values = np.array(given.values, dtype=np.float64)
        columns = None
        if given.tabled is not None and len(given.tabled.columns):
            if not np.all(np.isfinite(given.tabled.values)):
                msg = f"the tabled {kind} loads are not all finite"
                raise ValueError(msg)
            columns = given.tabled.columns
            values = np.hstack([values, given.tabled.values])
        data[kind] = _Kind(nodes=given.nodes, values=values, columns=columns)
    return time, data


def _check_ends(
    tmm: pcc.tmm.ThermalMathematicalModel,
    kind: str,
    k: _Kind,
    mismatch: float,
    end_tolerance: float,
) -> None:
    scale = float(np.max(np.abs(k.values), initial=0.0))
    if mismatch <= end_tolerance * scale:
        return
    worst = int(np.argmax(np.abs(k.values[-1] - k.values[0])))
    node = node_keys.label(tmm, k.node_of(worst))
    msg = (
        f"a periodic table needs equal loads at both ends: the {kind} load of node "
        f"{node} changes by {mismatch:.3g} W from the first position "
        f"({k.values[0, worst]:.6g} W) to the last, more than end_tolerance "
        f"({end_tolerance:g}) times the largest {kind} load ({scale:.6g} W). Give a time "
        "line that ends where it starts, a longer period, or periodic=False"
    )
    raise ValueError(msg)


# ---------------------------------------------------------------------- the model


def _tmm(
    model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel,
) -> pcc.tmm.ThermalMathematicalModel:
    return model.tmm if isinstance(model, pcc.tmm.ThermalModel) else model


def _check_model(tmm: pcc.tmm.ThermalMathematicalModel, data: dict[str, _Kind]) -> None:
    """Refuse nodes the model lacks and names a parameter of the model holds."""
    existing = np.asarray(node_keys.keys(tmm), dtype=np.int64)
    params = tmm.parameters
    for kind, k in data.items():
        missing = k.nodes[~np.isin(k.nodes, existing)]
        if missing.size:
            shown = ", ".join(node_keys.label(tmm, int(n)) for n in missing[:5])
            more = f" and {missing.size - 5} more" if missing.size > 5 else ""
            msg = f"the {kind} loads have nodes the model lacks: {shown}{more}"
            raise ValueError(msg)
        terms = _tabled_terms(k)
        names = [_table_of(tmm, kind, n) for n in k.nodes.tolist()]
        names += [_table_of(tmm, kind, t.node, t.share) for t in terms]
        taken = [name for name in names if params.contains(name) and not params.has_table(name)]
        if taken:
            msg = f"parameters of the model already have the names {', '.join(taken[:5])}"
            raise ValueError(msg)
        absent = sorted({t.table for t in terms if not params.has_table(t.table)})
        if absent:
            msg = f"the {kind} loads follow tables the model lacks: {', '.join(absent[:5])}"
            raise ValueError(msg)


@dataclass(frozen=True)
class _Term:
    """A tabled column of a kind: its column in the values, node, share number, table, reference."""

    column: int
    node: int
    share: int
    table: str
    reference: float


def _tabled_terms(k: _Kind) -> list[_Term]:
    """The tabled columns of a kind, numbered from 1 per node in their order."""
    if k.columns is None:
        return []
    count: dict[int, int] = {}
    terms = []
    columns = k.columns
    for j, (node, table, reference) in enumerate(
        zip(columns.nodes.tolist(), columns.tables, columns.reference.tolist(), strict=True)
    ):
        count[node] = count.get(node, 0) + 1
        terms.append(_Term(k.nodes.size + j, node, count[node], table, reference))
    return terms


def _table_of(
    tmm: pcc.tmm.ThermalMathematicalModel, kind: str, node_key: int, share: int = 0
) -> str:
    """The table name of a node of the model given by key."""
    number, submodel = node_keys.split(node_key)
    owner = "" if submodel == node_keys.ROOT else tmm.submodel_name(submodel)
    return table_name(kind, number, share, submodel=owner)


def _driven_entries(
    tmm: pcc.tmm.ThermalMathematicalModel,
) -> dict[str, pcc.parameters.Entity]:
    """The node entries the writer's formulas set, by their text form."""
    origin = pcc.parameters.Origin.ORBITAL_LOADS
    entities = [formula.entity for formula in tmm.formulas.formulas if formula.origin == origin]
    return {entity.string_representation(): entity for entity in entities}


def _zero(entries: Iterable[pcc.parameters.Entity]) -> None:
    for entry in entries:
        # False, and nothing done, for a node removed from the model since
        entry.set_value(0.0)


def _orbital_tables(tmm: pcc.tmm.ThermalMathematicalModel) -> list[str]:
    origin = pcc.parameters.Origin.ORBITAL_LOADS
    params = tmm.parameters
    names = []
    for name in params.table_names():
        table = params.find_table(name)
        if table is not None and table.origin == origin:
            names.append(name)
    return names


def _write(
    tmm: pcc.tmm.ThermalMathematicalModel,
    x: NDArray[np.float64],
    data: dict[str, _Kind],
    *,
    periodic: bool,
    period: float | None,
    mismatch: dict[str, float],
) -> LoadTables:
    params, formulas = tmm.parameters, tmm.formulas
    origin = pcc.parameters.Origin.ORBITAL_LOADS
    extrapolation = (
        pcc.tmm.ExtrapolationMethod.PERIODIC if periodic else pcc.tmm.ExtrapolationMethod.CONSTANT
    )
    linear = pcc.tmm.InterpolationMethod.LINEAR
    entity: dict[str, Callable[[pcc.tmm.ThermalNetwork, int, int], pcc.parameters.Entity]] = {
        "solar": pcc.parameters.Entity.qs,
        "albedo": pcc.parameters.Entity.qa,
        "infrared": pcc.parameters.Entity.qe,
    }

    old = _orbital_tables(tmm)
    driven = _driven_entries(tmm)
    formulas.remove_formulas(origin)

    x = np.ascontiguousarray(x)
    written: set[str] = set()
    kept_tables: list[str] = []
    targets: dict[str, list[tuple[pcc.parameters.Entity, str]]] = {}

    def add(name: str, column: NDArray[np.float64]) -> bool:
        result = params.add_generated_table(
            origin, name, pcc.tmm.LookupTable1D(x, column, linear, extrapolation)
        )
        if result == pcc.parameters.TableGeneration.KEPT_USER:
            kept_tables.append(name)
            return False
        written.add(name)
        return True

    for kind, k in data.items():
        columns = np.ascontiguousarray(k.values.T)
        terms: dict[int, list[_Term]] = {}
        for term in _tabled_terms(k):
            terms.setdefault(term.node, []).append(term)
        targets[kind] = []
        for node, column in zip(k.nodes.tolist(), columns[: k.nodes.size], strict=True):
            name = _table_of(tmm, kind, node)
            if not add(name, column):
                continue
            number, submodel = node_keys.split(node)
            expression = f"{name}(time)"
            for t in terms.get(node, []):
                share = _table_of(tmm, kind, node, t.share)
                # the light arriving at these faces, so that the factor is a difference
                if add(share, columns[t.column] / t.reference):
                    own = pcc.parameters.Entity.t(tmm.network, number, submodel=submodel)
                    own_t = own.string_representation()
                    expression += f" + {share}(time) * ({t.table}({own_t}) - {t.reference!r})"
            target = entity[kind](tmm.network, number, submodel=submodel)
            targets[kind].append((target, expression))

    stale = [name for name in old if name.lower() not in written]
    for name in stale:
        params.remove_table(name)
    set_now = {t.string_representation() for pairs in targets.values() for t, _ in pairs}
    _zero(entity for name, entity in driven.items() if name not in set_now)

    kept_formulas: list[str] = []
    failed: list[tuple[str, str]] = []
    added = 0
    for kind_targets in targets.values():
        for target, _ in kind_targets:
            if formulas.contains(target):
                found = formulas.find(target)
                if found is not None and found.origin == pcc.parameters.Origin.USER:
                    kept_formulas.append(target.string_representation())
        report = formulas.add_generated_formulas(
            origin,
            [pcc.parameters.GeneratedFormula(t, expression) for t, expression in kind_targets],
        )
        added += report.added + report.replaced
        failed.extend((f.target.string_representation(), f.message) for f in report.failed)

    return LoadTables(
        periodic=periodic,
        period=period,
        tables=len(written),
        formulas=added,
        removed=tuple(stale),
        end_mismatch=mismatch,
        kept_user_tables=tuple(kept_tables),
        kept_user_formulas=tuple(kept_formulas),
        failed=tuple(failed),
    )
