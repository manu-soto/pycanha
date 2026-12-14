"""Lumped-parameter solids: their cells, surface faces and conductors.

A solid is cut into ``nodes1 x nodes2 x nodes3`` cells.  Its volume nodes come
first, one per cell, numbered from ``nbaseVolume`` by ``ndeltaVolume`` with
direction 1 fastest, then direction 2, then direction 3.  Its surface nodes
follow in the same sequence, one per cell face on the boundary, face by face.

* A box (``SOLID_RECTANGLE_POINTS``: point1, and the edges to point2, point4 and
  point5 as directions 1, 2 and 3): the faces in the order direction-3 low,
  direction-3 high, direction-2 low, direction-2 high, direction-1 low,
  direction-1 high, each face's cells in direction order.  The conductors are
  the bulk's conductivity times area over length: between the middles of two
  neighbouring cells, and from a cell's middle to each of its boundary faces.
* A cylinder (``SOLID_CYLINDER_POINTS``: point1 the base centre, point2 the top
  centre, point3 the radius at the base): direction 1 runs around the axis,
  counter-clockwise from point3, direction 2 along the axis and direction 3
  inwards, the outer ring first; its faces are the curved ones of the outer
  ring (direction 1 fastest, then 2), then the base and the top (direction 1
  fastest, then 3).  Along the axis a cell's end face conducts over its area as
  a 12-gon faceting of each sector draws it, over the cell's length to its
  neighbour and over half of it to an end face.  Across the axis a cell
  conducts to its curved face, and to the ring inside it, by the far-field
  conductance of its cross-section to that arc (:mod:`.far_field`), times the
  cell's length; two rings join through their two halves in series.  The links
  around the axis are not built (:func:`cylinder_links_not_built`).

Every face has its outward normal on side 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from pycanha.gmm.solids import VolumeNode

from .far_field import arc_conductance

Vector = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SurfacePatch:
    """One boundary face: its node, and the primitive that draws it.

    ``kind`` is "rectangle" (``points`` = corner, corner + e1, corner + e2),
    "cylinder" (base, top, angle-zero point; ``radius``, ``angles``) or "disc"
    (centre, normal point, angle-zero point; ``radii``, ``angles``).
    """

    node_number: int
    kind: str
    points: tuple[Vector, Vector, Vector]
    radius: float = 0.0
    radii: tuple[float, float] = (0.0, 0.0)
    angles: tuple[float, float] = (0.0, 0.0)


@dataclass
class SolidCells:
    """What one solid gives: volume nodes, surface faces and conductors (area / length)."""

    volume_nodes: list[VolumeNode] = field(default_factory=list)
    faces: list[SurfacePatch] = field(default_factory=list)
    links: list[tuple[int, int, float]] = field(default_factory=list)


def box_cells(
    corner: Vector,
    edges: tuple[Vector, Vector, Vector],
    counts: tuple[int, int, int],
    base: int,
    step: int,
) -> SolidCells:
    """The cells of a box with orthogonal *edges* from *corner*, *counts* cells along each."""
    n1, n2, n3 = counts
    steps = [edge / count for edge, count in zip(edges, counts, strict=True)]
    sizes = [float(np.linalg.norm(s)) for s in steps]
    cells = SolidCells()

    def volume_number(i: int, j: int, k: int) -> int:
        return base + step * (i + n1 * (j + n2 * k))

    for k in range(n3):
        for j in range(n2):
            for i in range(n1):
                middle = corner + (i + 0.5) * steps[0] + (j + 0.5) * steps[1] + (k + 0.5) * steps[2]
                position = (float(middle[0]), float(middle[1]), float(middle[2]))
                cells.volume_nodes.append(
                    VolumeNode(volume_number(i, j, k), sizes[0] * sizes[1] * sizes[2], position)
                )
    # Between neighbouring cells: the shared face's area over the distance of the middles.
    for k in range(n3):
        for j in range(n2):
            for i in range(n1):
                here = volume_number(i, j, k)
                for axis, (di, dj, dk) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
                    if i + di < n1 and j + dj < n2 and k + dk < n3:
                        area = math.prod(size for other, size in enumerate(sizes) if other != axis)
                        there = volume_number(i + di, j + dj, k + dk)
                        cells.links.append((here, there, area / sizes[axis]))
    number = base + step * n1 * n2 * n3
    # The faces, normal axis 2, 1, 0 (direction 3, 2, 1), low side then high.
    for axis in (2, 1, 0):
        for high in (False, True):
            for index in _face_cells(counts, axis, high=high):
                patch, area = _box_face(corner, steps, sizes, index, axis, high=high, number=number)
                cells.faces.append(patch)
                cells.links.append((volume_number(*index), number, area / (0.5 * sizes[axis])))
                number += step
    return cells


def _face_cells(counts: tuple[int, int, int], axis: int, *, high: bool) -> list[list[int]]:
    """The cells on the low or high face normal to *axis*, the lower direction fastest."""
    across = [other for other in (0, 1, 2) if other != axis]
    cells = []
    for b in range(counts[across[1]]):
        for a in range(counts[across[0]]):
            index = [0, 0, 0]
            index[axis] = counts[axis] - 1 if high else 0
            index[across[0]], index[across[1]] = a, b
            cells.append(index)
    return cells


def _box_face(
    corner: Vector,
    steps: list[Vector],
    sizes: list[float],
    index: list[int],
    axis: int,
    *,
    high: bool,
    number: int,
) -> tuple[SurfacePatch, float]:
    """One cell's boundary face, its outward normal on side 1, and its area."""
    across = [other for other in (0, 1, 2) if other != axis]
    origin = corner + sum(
        (index[d] + (1 if (d == axis and high) else 0)) * steps[d] for d in (0, 1, 2)
    )
    e1, e2 = steps[across[0]], steps[across[1]]
    outward = steps[axis] if high else -steps[axis]
    if float(np.dot(np.cross(e1, e2), outward)) < 0.0:
        e1, e2 = e2, e1
    patch = SurfacePatch(number, "rectangle", (origin, origin + e1, origin + e2))
    return patch, sizes[across[0]] * sizes[across[1]]


def cylinder_cells(
    base_centre: Vector,
    top_centre: Vector,
    radius_point: Vector,
    counts: tuple[int, int, int],
    base: int,
    step: int,
) -> SolidCells:
    """The cells and faces of a full solid cylinder, and its conductors.

    Those around the axis are not built (:func:`cylinder_links_not_built`).
    """
    n1, n2, n3 = counts
    axis = top_centre - base_centre
    unit = axis / float(np.linalg.norm(axis))
    radial = radius_point - base_centre
    radial = radial - np.dot(radial, unit) * unit
    radius = float(np.linalg.norm(radial))
    ref = radial / radius
    side = np.cross(unit, ref)
    span = 2.0 * math.pi / n1
    slice_length = float(np.linalg.norm(axis)) / n2
    cells = SolidCells()

    def number(i: int, j: int, k: int) -> int:
        return base + step * (i + n1 * (j + n2 * k))

    for k in range(n3):
        inner, outer = _ring(radius, n3, k)
        end_area = _faceted_sector(inner, outer, span)
        for j in range(n2):
            for i in range(n1):
                angle = (i + 0.5) * span
                middle = (
                    base_centre
                    + (j + 0.5) / n2 * axis
                    + 0.5 * (inner + outer) * (math.cos(angle) * ref + math.sin(angle) * side)
                )
                volume = 0.5 * (outer * outer - inner * inner) * span * slice_length
                position = (float(middle[0]), float(middle[1]), float(middle[2]))
                cells.volume_nodes.append(VolumeNode(number(i, j, k), volume, position))
                if j + 1 < n2:
                    cells.links.append(
                        (number(i, j, k), number(i, j + 1, k), end_area / slice_length)
                    )
                if k + 1 < n3:
                    cells.links.append(
                        (
                            number(i, j, k),
                            number(i, j, k + 1),
                            slice_length * _ring_factor(span, radius, n3, k),
                        )
                    )
    face = base + step * n1 * n2 * n3
    inner, outer = _ring(radius, n3, 0)
    curved = slice_length * arc_conductance(span, inner, outer, to_outer=True)
    for j in range(n2):
        low, high = base_centre + j / n2 * axis, base_centre + (j + 1) / n2 * axis
        for i in range(n1):
            angles = (i * span, (i + 1) * span)
            cells.faces.append(
                SurfacePatch(face, "cylinder", (low, high, low + radial), radius, angles=angles)
            )
            cells.links.append((number(i, j, 0), face, curved))
            face += step
    for top in (False, True):
        centre = top_centre if top else base_centre
        frame = (centre, centre + (unit if top else -unit), centre + radial)
        j = n2 - 1 if top else 0
        for k in range(n3):
            inner, outer = _ring(radius, n3, k)
            factor = _faceted_sector(inner, outer, span) / (0.5 * slice_length)
            for i in range(n1):
                # About the reversed axis of the base, the angles run the other way.
                angles = (
                    (i * span, (i + 1) * span)
                    if top
                    else (2.0 * math.pi - (i + 1) * span, 2.0 * math.pi - i * span)
                )
                cells.faces.append(
                    SurfacePatch(face, "disc", frame, radii=(inner, outer), angles=angles)
                )
                cells.links.append((number(i, j, k), face, factor))
                face += step
    return cells


def _ring(radius: float, rings: int, k: int) -> tuple[float, float]:
    """Inner and outer radius of ring *k* of *rings*, ring 0 the outermost."""
    return radius * (rings - k - 1) / rings, radius * (rings - k) / rings


def _ring_factor(span: float, radius: float, rings: int, k: int) -> float:
    """Per unit length, ring *k* to ring *k* + 1: each one's far-field half, in series."""
    inner, outer = _ring(radius, rings, k)
    inside_inner, _ = _ring(radius, rings, k + 1)
    half_out = arc_conductance(span, inner, outer, to_outer=False)
    half_in = arc_conductance(span, inside_inner, inner, to_outer=True)
    return 1.0 / (1.0 / half_out + 1.0 / half_in)


def _faceted_sector(inner: float, outer: float, span: float) -> float:
    """An annular sector's area as a 12-gon faceting of the sector draws it.

    ((outer^2 - inner^2) x span / 2) x sin(span / 12) / (span / 12).
    """
    return 0.5 * (outer * outer - inner * inner) * span * math.sin(span / 12.0) / (span / 12.0)


def cylinder_links_not_built(counts: tuple[int, int, int]) -> list[str]:
    """The conductors of a solid cylinder with *counts* cells that are not built.

    Those around the axis, between the cells of one ring, are not known; every
    other one is built.  An empty list: nothing is missing.
    """
    n1, _, _ = counts
    return ["around the axis"] if n1 > 1 else []
