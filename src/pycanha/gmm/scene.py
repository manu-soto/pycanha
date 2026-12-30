"""Object-centric scene tree with Python ``+`` / ``-`` composition sugar.

``GeometryItem`` / ``GeometryGroup`` / ``GeometryGroupCutted`` subclass their
pycanha-core counterparts and add operator overloads:

* ``a + b`` -> a new anonymous ``GeometryGroup`` whose children are the flattened
  operands (never mutating the operands). A group that has been placed stays a
  child with its transform.
* ``target - cutter`` -> a new ``GeometryGroupCutted``; chaining ``- cutter``
  appends further cutters to the same cut group, unless it has been placed: the
  cutter is where it says, not in the group's frame, so it cuts the group from
  outside. That flattening is sugar, not
  a requirement: since core 0.20 a cut group may itself be cut, so
  ``(a - c1) - c2`` is a legal nested pair and resolves the same way.
  ``-`` cuts holes; for a cutter that keeps what it encloses, call
  ``cut_with(cutter, CutSense.KEEP_INSIDE)``.

Only ``GeometryItem`` whose primitive is a closed solid (Sphere, Cylinder, Cone,
Cube, TriangularPrism) may be a cutter; this is enforced by the C++ side.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha_core as pcc

if TYPE_CHECKING:
    from types import NotImplementedType

# Abstract base of the scene tree; re-exported for isinstance checks.
Geometry = pcc.gmm.Geometry

#: What a cutter of a GeometryGroupCutted keeps: KEEP_OUTSIDE cuts a hole,
#: KEEP_INSIDE leaves only what the cutter encloses.
CutSense = pcc.gmm.CutSense


def _flatten(geometry: pcc.gmm.Geometry) -> list[pcc.gmm.Geometry]:
    """Unwrap an anonymous group not placed into its children, else return ``[geometry]``."""
    if (
        isinstance(geometry, pcc.gmm.GeometryGroup)
        and geometry.name == ""
        and geometry.transform.is_identity()
    ):
        return list(geometry.children)
    return [geometry]


def _union(left: pcc.gmm.Geometry, right: pcc.gmm.Geometry) -> GeometryGroup:
    group: GeometryGroup = GeometryGroup("", _flatten(left) + _flatten(right))
    return group


def _cut(target: pcc.gmm.Geometry, cutter: pcc.gmm.GeometryItem) -> GeometryGroupCutted:
    if isinstance(target, GeometryGroupCutted) and target.transform.is_identity():
        target.cut_with(cutter)
        return target
    cut: GeometryGroupCutted = GeometryGroupCutted("", [target], [cutter])
    return cut


class GeometryItem(pcc.gmm.GeometryItem):
    """A single meshable primitive plus its ThermalMesh (a scene-tree leaf)."""

    def __add__(self, other: object) -> GeometryGroup | NotImplementedType:
        if not isinstance(other, pcc.gmm.Geometry):
            return NotImplemented
        return _union(self, other)

    def __sub__(self, other: object) -> GeometryGroupCutted | NotImplementedType:
        if not isinstance(other, pcc.gmm.GeometryItem):
            return NotImplemented
        return _cut(self, other)


class GeometryGroup(pcc.gmm.GeometryGroup):
    """A transform applied to a collection of child geometries."""

    def __add__(self, other: object) -> GeometryGroup | NotImplementedType:
        if not isinstance(other, pcc.gmm.Geometry):
            return NotImplemented
        return _union(self, other)

    def __sub__(self, other: object) -> GeometryGroupCutted | NotImplementedType:
        if not isinstance(other, pcc.gmm.GeometryItem):
            return NotImplemented
        return _cut(self, other)


class GeometryGroupCutted(pcc.gmm.GeometryGroupCutted):
    """Boolean-cut group: a hole for each KEEP_OUTSIDE cutter, a window for each
    KEEP_INSIDE one (see CutSense)."""

    def __add__(self, other: object) -> GeometryGroup | NotImplementedType:
        if not isinstance(other, pcc.gmm.Geometry):
            return NotImplemented
        return _union(self, other)

    def __sub__(self, other: object) -> GeometryGroupCutted | NotImplementedType:
        if not isinstance(other, pcc.gmm.GeometryItem):
            return NotImplemented
        return _cut(self, other)
