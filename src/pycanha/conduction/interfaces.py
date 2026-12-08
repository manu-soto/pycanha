"""Conductors across the fused edge joints a geometry model holds.

For each :class:`~pycanha.gmm.EdgeInterface`, the edge cells of the two shells
along the joined stretch are found, and every pair of cells whose edge segments
overlap gets one conductor, the two cells' halves in series:

``GL = 1 / (1 / (k_a * f_a) + 1 / (k_b * f_b))``

with ``f = t * S`` a cell's geometric factor towards the overlapping segment:
its thickness times the shape factor of a conduction solve over the cell (an
N x N sub-grid, temperature zero on the sub-cell faces of the segment, a uniform
flux into the far edge, ``S = Q / mean T`` for unit conductivity).  Over a whole
cell edge that is ``width / (depth / 2)``, the plain conductance from the cell's
middle to its edge; a segment covering part of the edge spreads into the cell.

Only planar shells are joined (rectangles and quadrilaterals); a cell whose two
sides carry different nodes is not joined.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import numpy.typing as npt
import pycanha_core as pcc
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ["add_edge_interface_conductors"]

#: Sub-cells per direction of the solve that gives a cell's shape factor.
_SUBCELLS = 24

#: Primitives whose parametric square maps onto a flat patch with straight edges.
_PLANAR = (pcc.gmm.Rectangle, pcc.gmm.Quadrilateral)


@dataclass(frozen=True)
class _EdgeCell:
    """One cell along the joined edge: its span on the edge line, size and node."""

    start: float
    end: float
    depth: float
    node: int
    thickness: float
    conductivity: float

    def factor(self, low: float, high: float) -> float:
        """The cell's geometric factor towards the stretch [low, high] of its edge."""
        width = self.end - self.start
        lo = (low - self.start) / width
        hi = (high - self.start) / width
        return self.thickness * _shape_factor(
            round(width / self.depth, 9), round(lo, 9), round(hi, 9)
        )


def add_edge_interface_conductors(model: Any) -> int:
    """Add the conductors of the gmm's edge interfaces; return how many were added.

    A conductor between two nodes that already share one adds to it.
    """
    joints = getattr(model.gmm, "edge_interfaces", ())
    if not joints:
        return 0
    chains = _transform_chains(model.gmm)
    first_nodes: list[int] = []
    second_nodes: list[int] = []
    values: list[float] = []
    for joint in joints:
        if joint.first not in chains or joint.second not in chains:
            continue
        frame = chains[joint.first]
        start = _apply(frame, np.asarray(joint.start, dtype=np.float64))
        end = _apply(frame, np.asarray(joint.end, dtype=np.float64))
        first = _edge_cells(model.gmm.get_item(joint.first), chains[joint.first], start, end)
        second = _edge_cells(model.gmm.get_item(joint.second), chains[joint.second], start, end)
        stretch = float(np.linalg.norm(end - start))
        for cell_a in first:
            for cell_b in second:
                # The two cells' common segment, within the joined stretch.
                low = max(cell_a.start, cell_b.start, 0.0)
                high = min(cell_a.end, cell_b.end, stretch)
                if high - low <= 1e-9 * (stretch + 1.0):
                    continue
                left = cell_a.conductivity * cell_a.factor(low, high)
                right = cell_b.conductivity * cell_b.factor(low, high)
                first_nodes.append(cell_a.node)
                second_nodes.append(cell_b.node)
                values.append(1.0 / (1.0 / left + 1.0 / right))
    if values:
        model.tmm.conductive_couplings.add_couplings(
            np.asarray(first_nodes, dtype=np.int64),
            np.asarray(second_nodes, dtype=np.int64),
            np.asarray(values, dtype=np.float64),
            merge=pcc.tmm.CouplingMerge.SUM,
        )
    return len(values)


def _transform_chains(gmm: Any) -> dict[str, list[Any]]:
    """Each item's transformations, its own first and the root's last."""
    chains: dict[str, list[Any]] = {}

    def walk(node: Any, outer: list[Any]) -> None:
        chain = [node.transform, *outer]
        if isinstance(node, pcc.gmm.GeometryItem):
            chains[node.name] = chain
            return
        inner = node.targets if isinstance(node, pcc.gmm.GeometryGroupCutted) else node.children
        for child in inner:
            walk(child, chain)

    root = gmm.root_group
    for child in root.children:
        walk(child, [root.transform])
    return chains


def _apply(chain: list[Any], point: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    for transform in chain:
        point = np.asarray(transform.apply(point), dtype=np.float64)
    return point


def _edge_cells(
    item: Any, chain: list[Any], start: npt.NDArray[np.float64], end: npt.NDArray[np.float64]
) -> list[_EdgeCell]:
    """The cells of *item* along the line from *start* to *end*, as spans on that line."""
    primitive = item.primitive
    if not isinstance(primitive, _PLANAR):
        return []
    mesh = item.thermal_mesh
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length == 0.0:
        return []
    direction = axis / length
    tolerance = 1e-6 * max(length, 1.0)

    def world(u: float, v: float) -> npt.NDArray[np.float64]:
        return _apply(chain, np.asarray(primitive.to_cartesian(np.array([u, v])), dtype=np.float64))

    def on_line(point: npt.NDArray[np.float64]) -> bool:
        offset = point - start
        return bool(np.linalg.norm(offset - np.dot(offset, direction) * direction) <= tolerance)

    material = mesh.side1_material or mesh.side2_material
    thickness = float(mesh.side1_thick + mesh.side2_thick)
    if material is None or thickness <= 0.0:
        return []
    cuts = (list(mesh.dir1_mesh), list(mesh.dir2_mesh))
    cells: list[_EdgeCell] = []
    for along, fixed in ((0, 0.0), (0, 1.0), (1, 0.0), (1, 1.0)):
        ends = [world(*_uv(along, s, fixed)) for s in (0.0, 1.0)]
        if not all(on_line(point) for point in ends):
            continue
        across = cuts[1 - along]
        inner = across[1] if fixed == 0.0 else across[-2]
        last = len(across) - 2
        for index in range(len(cuts[along]) - 1):
            low, high = cuts[along][index], cuts[along][index + 1]
            s0, s1 = (
                float(np.dot(world(*_uv(along, s, fixed)) - start, direction)) for s in (low, high)
            )
            middle = 0.5 * (low + high)
            depth = float(
                np.linalg.norm(
                    world(*_uv(along, middle, inner)) - world(*_uv(along, middle, fixed))
                )
            )
            i, j = (
                (index, 0 if fixed == 0.0 else last)
                if along == 0
                else (0 if fixed == 0.0 else last, index)
            )
            node_1, node_2 = mesh.node_of(i, j, 1), mesh.node_of(i, j, 2)
            if node_1 != node_2 or depth <= 0.0:
                continue
            cells.append(
                _EdgeCell(
                    min(s0, s1), max(s0, s1), depth, node_1, thickness, float(material.conductivity)
                )
            )
    return cells


def _uv(along: int, position: float, fixed: float) -> tuple[float, float]:
    """Parametric (u, v) of a point on an edge along direction *along* at *fixed* across."""
    return (position, fixed) if along == 0 else (fixed, position)


@lru_cache(maxsize=4096)
def _shape_factor(aspect: float, low: float, high: float) -> float:
    """S of a cell of width / depth = *aspect* towards the stretch [low, high] of its edge.

    The cell is an N x N sub-grid; T = 0 on the edge faces of the sub-cells whose
    middle lies in the stretch, a uniform flux enters the far edge, every other
    face is insulated; S = Q / mean T for unit conductivity and thickness.
    """
    n = _SUBCELLS
    width, depth = aspect, 1.0
    du, dv = width / n, depth / n
    index = np.arange(n * n).reshape(n, n)
    g_u, g_v = dv / du, du / dv
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    diagonal = np.zeros(n * n)
    for p in range(n):
        for q in range(n):
            for dp, dq, g in ((1, 0, g_u), (0, 1, g_v)):
                if p + dp < n and q + dq < n:
                    a, b = index[p, q], index[p + dp, q + dq]
                    rows += [a, b, a, b]
                    cols += [b, a, a, b]
                    values += [-g, -g, g, g]
    middles = (np.arange(n) + 0.5) / n
    for p in range(n):
        if low <= middles[p] <= high:
            diagonal[index[p, 0]] += 2.0 * g_v
    flux = np.zeros(n * n)
    flux[index[:, n - 1]] = du
    matrix = sp.coo_matrix((values, (rows, cols)), shape=(n * n, n * n)).tocsr() + sp.diags(
        diagonal
    )
    temperature = spla.spsolve(matrix.tocsc(), flux)
    return float(flux.sum() / np.mean(temperature))
