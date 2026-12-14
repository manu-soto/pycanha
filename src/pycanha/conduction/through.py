"""The through-thickness settings a geometry model holds, applied after the core build.

The core build joins the two sides of a face pair whose sides carry separate
nodes by the two half-slabs in series, ``A / (t1 / k1 + t2 / k2)``, when both
sides conduct.  A shell's :class:`~pycanha.gmm.ThroughThickness` setting
changes that per face pair, with ``A`` the face pair's exact area:

* ``"BULK"``: the half-slabs in series, also when a side only radiates;
* ``"NONE"``: no conductor through the thickness;
* ``"EFFECTIVE"``: a conductor of ``conductance * A`` and a radiative
  conductor of ``emittance * A`` (each only when not zero).

A face pair is changed only when both of its nodes are in the network.  In a
shell inside a cut group the core scales each face pair's conductor by the area
that survives the cut; that area is read back from it, so such a shell is
handled when both its sides conduct.  One whose sides do not, or whose sides
take a conductivity table, is left as the core built it
(:func:`through_thickness_left_out` names them).
"""

from __future__ import annotations

from collections import defaultdict
from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

if TYPE_CHECKING:
    from pycanha.gmm.through import ThroughThickness

__all__ = ["apply_through_thickness", "through_thickness_left_out"]


def apply_through_thickness(model: Any) -> int:
    """Apply the gmm's through-thickness settings; return how many node pairs changed."""
    settings: dict[str, ThroughThickness] = getattr(model.gmm, "through_thickness", {})
    if not settings:
        return 0
    left_out = set(through_thickness_left_out(model.gmm))
    cut = _cut_items(model.gmm)
    conductance: dict[tuple[int, int], float] = defaultdict(float)
    radiative: dict[tuple[int, int], float] = defaultdict(float)
    for setting in settings.values():
        item = _item(model.gmm, setting.item)
        if item is None or setting.item in left_out or _unchanged(item.thermal_mesh, setting):
            continue
        pairs = _face_pairs(model, item)
        if setting.item in cut:
            _cut_changes(model, item.thermal_mesh, setting, pairs, conductance, radiative)
            continue
        mesh = item.thermal_mesh
        for pair, areas in pairs.items():
            for area in areas:
                built = _core_conductance(mesh, area)
                conductance[pair] += _wanted(mesh, setting, area) - built
                if setting.kind == "EFFECTIVE" and setting.emittance:
                    radiative[pair] += setting.emittance * area
    changed = _apply(model.tmm.conductive_couplings, conductance, relative=True)
    _apply(model.tmm.radiative_couplings, radiative, relative=False)
    return changed


def _face_pairs(model: Any, item: Any) -> dict[tuple[int, int], list[float]]:
    """The areas of the item's face pairs whose sides carry two network nodes, by node pair."""
    mesh = item.thermal_mesh
    areas, _ = pcc.gmm.FacePairGeometryEvaluator(item.primitive, mesh).all()
    columns = len(mesh.dir1_mesh) - 1
    is_node = model.tmm.nodes.is_node
    out: dict[tuple[int, int], list[float]] = defaultdict(list)
    for index, area in enumerate(np.asarray(areas, dtype=np.float64)):
        i, j = index % columns, index // columns
        first, second = mesh.node_of(i, j, 1), mesh.node_of(i, j, 2)
        if first == second or not (is_node(first) and is_node(second)):
            continue
        out[(first, second) if first < second else (second, first)].append(float(area))
    return out


def _cut_changes(
    model: Any,
    mesh: Any,
    setting: ThroughThickness,
    pairs: dict[tuple[int, int], list[float]],
    conductance: dict[tuple[int, int], float],
    radiative: dict[tuple[int, int], float],
) -> None:
    """A cut shell whose sides conduct: the surviving area is the core's conductor over its rate.

    A node pair whose conductor is larger than this shell's uncut face pairs
    would give (another conductor joins the same two nodes) is left alone.
    """
    rate = _core_conductance(mesh, 1.0)
    for pair, areas in pairs.items():
        current = _value(model.tmm.conductive_couplings, *pair)
        if current > _core_conductance(mesh, sum(areas)) * (1.0 + 1e-9):
            continue
        kept = current / rate
        wanted = setting.conductance * kept if setting.kind == "EFFECTIVE" else 0.0
        conductance[pair] += wanted - current
        if setting.kind == "EFFECTIVE" and setting.emittance:
            radiative[pair] += setting.emittance * kept


def through_thickness_left_out(gmm: Any) -> list[str]:
    """The shells whose setting would change their network but is left as built.

    Those whose sides take a conductivity table (the core writes their
    conductor as a formula), and those inside a cut group whose sides do not
    both conduct (the area that survives the cut is read from the core's own
    conductor, which they do not have).
    """
    settings: dict[str, ThroughThickness] = getattr(gmm, "through_thickness", {})
    if not settings:
        return []
    cut = _cut_items(gmm)
    out = []
    for name, setting in settings.items():
        item = _item(gmm, name)
        if item is None or _unchanged(item.thermal_mesh, setting):
            continue
        mesh = item.thermal_mesh
        tables = any(
            getattr(material, "conductivity_table", "")
            for material in (mesh.side1_material, mesh.side2_material)
            if material is not None
        )
        unread = name in cut and _core_conductance(mesh, 1.0) <= 0.0
        if tables or unread:
            out.append(name)
    return out


def _item(gmm: Any, name: str) -> Any:
    try:
        item = gmm.get_item(name)
    except (KeyError, ValueError, RuntimeError):
        return None
    return item if isinstance(item, pcc.gmm.GeometryItem) else None


def _conducts(mesh: Any, side: int) -> bool:
    active = mesh.conductive_active_side
    both = pcc.gmm.ActiveSide.BOTH
    return bool(active == both or active == getattr(pcc.gmm.ActiveSide, f"SIDE{side}"))


def _unchanged(mesh: Any, setting: ThroughThickness) -> bool:
    """True when the setting asks for what the core built."""
    both = _conducts(mesh, 1) and _conducts(mesh, 2)
    if setting.kind == "BULK":
        return both
    if setting.kind == "NONE":
        return not both
    return not both and not setting.conductance and not setting.emittance


def _core_conductance(mesh: Any, area: float) -> float:
    """The conductor the core built through this face pair (zero unless both sides conduct)."""
    if not (_conducts(mesh, 1) and _conducts(mesh, 2)):
        return 0.0
    conduction = import_module("pycanha_core").conduction
    return float(conduction.through_thickness_conductance(mesh, area))


def _wanted(mesh: Any, setting: ThroughThickness, area: float) -> float:
    if setting.kind == "NONE":
        return 0.0
    if setting.kind == "EFFECTIVE":
        return setting.conductance * area
    resistance = 0.0
    for material, thickness in (
        (mesh.side1_material, mesh.side1_thick),
        (mesh.side2_material, mesh.side2_thick),
    ):
        if material is None or material.conductivity <= 0.0 or thickness <= 0.0:
            return 0.0
        resistance += thickness / material.conductivity
    return area / resistance


def _apply(couplings: Any, changes: dict[tuple[int, int], float], *, relative: bool) -> int:
    """Add *changes* to *couplings*; one brought to zero (within rounding) is set to zero."""
    first, second, values = [], [], []
    for (a, b), change in changes.items():
        if change == 0.0:
            continue
        current = _value(couplings, a, b)
        value = current + change
        if relative and abs(value) <= 1e-12 * max(abs(current), abs(change)):
            value = 0.0
        if value == 0.0 and current == 0.0:
            continue
        first.append(a)
        second.append(b)
        values.append(value)
    if values:
        couplings.add_couplings(
            np.asarray(first, dtype=np.int64),
            np.asarray(second, dtype=np.int64),
            np.asarray(values, dtype=np.float64),
            merge=pcc.tmm.CouplingMerge.OVERWRITE,
        )
    return len(values)


def _value(couplings: Any, a: int, b: int) -> float:
    """The conductor between *a* and *b*, zero when there is none."""
    try:
        return float(couplings.get_coupling_value(a, b))
    except (KeyError, IndexError, ValueError, RuntimeError):
        return 0.0


def _cut_items(gmm: Any) -> set[str]:
    """The names of the items inside a cut group (its targets, at any depth)."""
    out: set[str] = set()

    def walk(node: Any, *, inside: bool) -> None:
        if isinstance(node, pcc.gmm.GeometryItem):
            if inside:
                out.add(node.name)
            return
        if isinstance(node, pcc.gmm.GeometryGroupCutted):
            for child in node.targets:
                walk(child, inside=True)
            return
        for child in getattr(node, "children", ()):
            walk(child, inside=inside)

    walk(gmm.root_group, inside=False)
    return out
