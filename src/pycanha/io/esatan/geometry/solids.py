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
  counter-clockwise from point3, direction 2 outwards and direction 3 along the
  axis; its faces are the outer curved one, then the base, then the top.  Of
  its conductors only a cell's link to an end face is known (for one ring): the
  end face's area as a 12-gon faceting draws it, over the cell's half-length.

Every face has its outward normal on side 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from pycanha.gmm.solids import VolumeNode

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
    """The cells and faces of a full solid cylinder, and its end-face conductors.

    The other conductors are not built (:func:`cylinder_links_not_built`).
    """
    n1, n2, n3 = counts
    axis = top_centre - base_centre
    length = float(np.linalg.norm(axis))
    unit = axis / length
    radial = radius_point - base_centre
    radial = radial - np.dot(radial, unit) * unit
    radius = float(np.linalg.norm(radial))
    ref = radial / radius
    side = np.cross(unit, ref)
    span = 2.0 * math.pi / n1
    cells = SolidCells()
    for k in range(n3):
        for j in range(n2):
            for i in range(n1):
                inner, outer = radius * j / n2, radius * (j + 1) / n2
                angle = (i + 0.5) * span
                middle = (
                    base_centre
                    + (k + 0.5) / n3 * axis
                    + 0.5 * (inner + outer) * (math.cos(angle) * ref + math.sin(angle) * side)
                )
                volume = 0.5 * (outer * outer - inner * inner) * span * length / n3
                position = (float(middle[0]), float(middle[1]), float(middle[2]))
                cells.volume_nodes.append(
                    VolumeNode(base + step * (i + n1 * (j + n2 * k)), volume, position)
                )
    number = base + step * n1 * n2 * n3
    for k in range(n3):
        for i in range(n1):
            low, high = base_centre + k / n3 * axis, base_centre + (k + 1) / n3 * axis
            cells.faces.append(
                SurfacePatch(
                    number,
                    "cylinder",
                    (low, high, low + radial),
                    radius=radius,
                    angles=(i * span, (i + 1) * span),
                )
            )
            number += step
    # A sector's end face conducts over its area as a 12-gon faceting of the
    # circle draws it: (R^2 x span / 2) x sin(span / 12) / (span / 12).
    faceted = 0.5 * radius * radius * span * math.sin(span / 12.0) / (span / 12.0)
    for top in (False, True):
        centre = top_centre if top else base_centre
        normal = unit if top else -unit
        k = n3 - 1 if top else 0
        for j in range(n2):
            for i in range(n1):
                # About the reversed axis of the base, the angles run the other way.
                angles = (
                    (i * span, (i + 1) * span)
                    if top
                    else (2.0 * math.pi - (i + 1) * span, 2.0 * math.pi - i * span)
                )
                cells.faces.append(
                    SurfacePatch(
                        number,
                        "disc",
                        (centre, centre + normal, centre + radial),
                        radii=(radius * j / n2, radius * (j + 1) / n2),
                        angles=angles,
                    )
                )
                if n2 == 1:
                    volume = base + step * (i + n1 * (j + n2 * k))
                    cells.links.append((volume, number, faceted / (0.5 * length / n3)))
                number += step
    return cells


def cylinder_links_not_built(counts: tuple[int, int, int]) -> list[str]:
    """The conductors of a solid cylinder with *counts* cells whose factors are not known.

    Only a volume node's link to an end face is known, and that for one ring.
    """
    n1, n2, n3 = counts
    missing = ["volume to curved face"]
    if n1 > 1:
        missing.append("around the axis")
    if n2 > 1:
        missing += ["between rings", "volume to end face of a ring"]
    if n3 > 1:
        missing.append("along the axis")
    return missing
