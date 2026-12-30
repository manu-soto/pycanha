"""Per-primitive thermal discretization.

UV cuts + per-side properties + tmm-node assignment. Constructed either empty
(default unit square) or directly from the two UV cut vectors, e.g.
``ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])``.

Adds nothing on top of the pycanha-core version, so it is re-exported rather
than subclassed: an empty subclass would not match the objects the core
hands back.

A mesh carries one :class:`ActiveSide` per calculation --
``radiative_active_side`` and ``conductive_active_side`` -- so a surface can
take part in one and not the other. The helpers here convert between a
selector and the pair of per-side booleans that file formats tend to store.
"""

from __future__ import annotations

from itertools import pairwise

import pycanha_core as pcc

ThermalMesh = pcc.gmm.ThermalMesh

#: Which of a mesh's two sides take part in one calculation.
ActiveSide = pcc.gmm.ActiveSide

#: Whether side 1 or 2 is one of those a selector names.
active_side_includes = pcc.gmm.active_side_includes

_SELECTORS: dict[tuple[bool, bool], pcc.gmm.ActiveSide] = {
    (False, False): ActiveSide.NONE,
    (True, False): ActiveSide.SIDE1,
    (False, True): ActiveSide.SIDE2,
    (True, True): ActiveSide.BOTH,
}

_SIDES: dict[pcc.gmm.ActiveSide, tuple[bool, bool]] = {
    selector: sides for sides, selector in _SELECTORS.items()
}


def active_side(*, side1: bool, side2: bool) -> pcc.gmm.ActiveSide:
    """The selector naming exactly the sides that are active."""
    return _SELECTORS[side1, side2]


def active_sides(selector: pcc.gmm.ActiveSide) -> tuple[bool, bool]:
    """A selector as ``(side 1 active, side 2 active)``."""
    return _SIDES[selector]


def with_side(selector: pcc.gmm.ActiveSide, side: int, *, active: bool) -> pcc.gmm.ActiveSide:
    """``selector`` with one side switched on or off, the others untouched.

    Sides are numbered 1 and 2, as everywhere else on a mesh.
    """
    if side not in (1, 2):
        msg = f"side must be 1 or 2, not {side}"
        raise ValueError(msg)
    sides = list(active_sides(selector))
    sides[side - 1] = active
    return active_side(side1=sides[0], side2=sides[1])


def is_single_node(mesh: pcc.gmm.ThermalMesh) -> bool:
    """Whether each side of the mesh puts all of its faces on one node.

    True for a mesh of one face pair, and for any mesh whose node numbers do
    not step in a direction with more than one face, on either side.
    """
    faces = (len(mesh.dir1_mesh) - 1, len(mesh.dir2_mesh) - 1)
    return all(
        count == 1 or mesh.node_step(direction, side) == 0
        for direction, count in enumerate(faces, start=1)
        for side in (1, 2)
    )


def subdivide(mesh: pcc.gmm.ThermalMesh, cells: int) -> pcc.gmm.ThermalMesh:
    """Cut every interval of both of the mesh's cut vectors in ``cells`` equal parts.

    Only for a single-node mesh (:func:`is_single_node`): its sides keep their
    start node and the node steps become 0, so every new face lies on the node
    the old faces were on, and the cuts the mesh had stay where they were. The
    faces cut from one with an optical material of its own have it too.
    The mesh is changed in place and returned; give it back to its item
    (``item.thermal_mesh = mesh``) so that the model meshes it again.
    """
    if cells < 1:
        msg = f"cells must be at least 1, not {cells}"
        raise ValueError(msg)
    if not is_single_node(mesh):
        msg = "only a mesh with one node per side can be subdivided on its node"
        raise ValueError(msg)

    def cut(values: list[float]) -> list[float]:
        out = [values[0]]
        for low, high in pairwise(values):
            out.extend(low + (high - low) * k / cells for k in range(1, cells))
            out.append(high)
        return out

    rows = len(mesh.dir1_mesh) - 1
    own = _own_face_opticals(mesh)
    for pair, side, _ in own:
        mesh.set_face_optical(pair, side, None)
    mesh.dir1_mesh = cut(list(mesh.dir1_mesh))
    mesh.dir2_mesh = cut(list(mesh.dir2_mesh))
    for pair, side, optical in own:
        first, second = pair % rows * cells, pair // rows * cells
        for j in range(second, second + cells):
            for i in range(first, first + cells):
                mesh.set_face_optical(i + j * rows * cells, side, optical)
    mesh.node1_step = mesh.node2_step = 0
    mesh.node1_dir2_step = mesh.node2_dir2_step = None
    return mesh


def _own_face_opticals(
    mesh: pcc.gmm.ThermalMesh,
) -> list[tuple[int, int, pcc.gmm.OpticalMaterial]]:
    """The face pair, side and material of each face whose optical is not its side's."""
    if mesh.num_face_opticals == 0:
        return []
    found = []
    for side, common in ((1, mesh.side1_optical), (2, mesh.side2_optical)):
        for pair in range(mesh.num_face_pairs):
            optical = mesh.get_face_optical(pair, side)
            if optical is not None and optical is not common:
                found.append((pair, side, optical))
    return found
