"""Far-field conductances of the cells of a lumped solid cylinder.

A cell of a solid cylinder is an annular sector (inner radius ``inner``, outer
radius ``outer``, angle ``span``) extruded along the axis.  Its conductance to
an arc of its boundary -- its curved face, or the arc it shares with the ring
inside it -- is computed the far-field way: the arc is held at zero
temperature, a uniform heat flux enters the cell through the part of its
boundary farthest from that arc (the opposite arc, or the axis when the cell
reaches it), and the conductance is the heat over the cell's mean temperature.

The temperature field is solved with linear triangles on a polar mesh of the
cross-section, ``divisions`` cells along each edge (radially and around); the
mean is the exact area integral of that field.  The result is per unit length
of the cell along the axis and per unit conductivity, and depends only on the
span and the ratio of the radii, so it is cached on those.
"""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import pairwise

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse.linalg import spsolve

__all__ = ["DIVISIONS", "arc_conductance"]

#: Cells along each edge of the cross-section mesh.
DIVISIONS = 12


def arc_conductance(
    span: float, inner: float, outer: float, *, to_outer: bool, divisions: int = DIVISIONS
) -> float:
    """The conductance per unit length from a cell's mean temperature to one of its arcs.

    *to_outer* chooses the outer arc (the heat entering through the inner arc,
    or at the axis when *inner* is zero); otherwise the inner arc, which needs
    ``inner > 0`` (the heat entering through the outer arc).
    """
    if not 0.0 < span <= 2.0 * math.pi + 1e-12:
        msg = f"span {span} is not in (0, 2 pi]"
        raise ValueError(msg)
    if not 0.0 <= inner < outer:
        msg = f"radii {inner}, {outer} do not make a ring"
        raise ValueError(msg)
    if not to_outer and inner == 0.0:
        msg = "a cell that reaches the axis has no inner arc"
        raise ValueError(msg)
    if divisions < 1:
        msg = f"divisions must be positive, not {divisions}"
        raise ValueError(msg)
    return _cached(round(span, 12), round(inner / outer, 12), to_outer, divisions)


@lru_cache(maxsize=256)
def _cached(span: float, ratio: float, to_outer: bool, divisions: int) -> float:
    points, triangles, rings = _polar_mesh(span, ratio, divisions)
    full = abs(span - 2.0 * math.pi) < 1e-9
    if to_outer:
        held = np.flatnonzero(rings == divisions)
        loads = _apex_load(points) if ratio == 0.0 else _arc_loads(points, rings, 0, full=full)
    else:
        held = np.flatnonzero(rings == 0)
        loads = _arc_loads(points, rings, divisions, full=full)
    return _solve(points, triangles, held, loads)


def _polar_mesh(
    span: float, ratio: float, divisions: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Vertices, triangles and each vertex's ring index of a unit-radius cross-section.

    Rings run from 0 (the inner arc, or the apex) to *divisions* (the outer
    arc); a full revolution closes on itself.
    """
    full = abs(span - 2.0 * math.pi) < 1e-9
    around = divisions if full else divisions + 1
    vertices: list[tuple[float, float]] = []
    ring_of: list[int] = []
    index: dict[tuple[int, int], int] = {}
    for i in range(divisions + 1):
        r = ratio + (1.0 - ratio) * i / divisions
        if r == 0.0:
            index.update({(0, j): 0 for j in range(around)})
            vertices.append((0.0, 0.0))
            ring_of.append(0)
            continue
        for j in range(around):
            angle = span * j / divisions
            index[i, j] = len(vertices)
            vertices.append((r * math.cos(angle), r * math.sin(angle)))
            ring_of.append(i)
    triangles: list[tuple[int, int, int]] = []
    for j in range(divisions):
        k = (j + 1) % divisions if full else j + 1
        for i in range(divisions):
            a, b, c, d = index[i, j], index[i + 1, j], index[i + 1, k], index[i, k]
            if a == d:  # at the apex the quadrilateral is a triangle
                triangles.append((a, b, c))
            else:
                triangles.extend(((a, b, c), (a, c, d)))
    return (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(triangles, dtype=np.int64),
        np.asarray(ring_of, dtype=np.int64),
    )


def _apex_load(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    loads = np.zeros(len(points))
    loads[0] = 1.0
    return loads


def _arc_loads(
    points: npt.NDArray[np.float64], rings: npt.NDArray[np.int64], ring: int, *, full: bool
) -> npt.NDArray[np.float64]:
    """A uniform flux into the arc of *ring*: each chord's length shared by its two ends.

    The arc's vertices are in angular order; a full revolution's arc closes, its
    last chord joining the last vertex to the first.
    """
    on_arc = [int(v) for v in np.flatnonzero(rings == ring)]
    chords = list(pairwise(on_arc))
    if full:
        chords.append((on_arc[-1], on_arc[0]))
    loads = np.zeros(len(points))
    for a, b in chords:
        length = float(np.linalg.norm(points[a] - points[b]))
        loads[a] += 0.5 * length
        loads[b] += 0.5 * length
    return loads


def _solve(
    points: npt.NDArray[np.float64],
    triangles: npt.NDArray[np.int64],
    held: npt.NDArray[np.int64],
    loads: npt.NDArray[np.float64],
) -> float:
    """Heat over mean temperature, the *held* vertices at zero, *loads* entering."""
    count = len(points)
    corners = points[triangles]  # (n, 3, 2)
    # Gradients of the three hat functions, times twice the area: b = y_j - y_k, c = x_k - x_j.
    b = np.roll(corners[:, :, 1], -1, axis=1) - np.roll(corners[:, :, 1], -2, axis=1)
    c = np.roll(corners[:, :, 0], -2, axis=1) - np.roll(corners[:, :, 0], -1, axis=1)
    area = 0.5 * np.abs(c[:, 2] * b[:, 1] - c[:, 1] * b[:, 2])
    local = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4.0 * area)[
        :, None, None
    ]
    rows = np.repeat(triangles, 3, axis=1).ravel()
    cols = np.tile(triangles, (1, 3)).ravel()
    stiffness = sparse.csr_matrix((local.ravel(), (rows, cols)), shape=(count, count))
    lumped = np.zeros(count)
    np.add.at(lumped, triangles.ravel(), np.repeat(area / 3.0, 3))
    free = np.setdiff1d(np.arange(count), held)
    temperature = np.zeros(count)
    solved = np.asarray(spsolve(stiffness[free][:, free].tocsc(), loads[free]), dtype=np.float64)
    temperature[free] = solved
    mean = float(lumped @ temperature) / float(area.sum())
    return float(loads.sum()) / mean
