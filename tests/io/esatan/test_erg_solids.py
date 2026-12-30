"""ESATAN solids that become several flat surfaces here.

A box has two readings and only the statement that *uses* it says which: six
faces as geometry, one closed solid as a cutting tool.  A prism has the same
two: three side walls as geometry -- its triangular ends genuinely do not
exist there -- and a closed solid, ends included, as a cutting tool.

These tests pin the readings and the numbers that separate a correct
decomposition from a plausible-looking wrong one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha.gmm import GeometryGroup, GeometryGroupCutted, GeometryItem, GeometryModel
from pycanha.gmm.mesh import ops as mesh_ops

if TYPE_CHECKING:
    from pathlib import Path

#: A plate with a 2 x 2 x 2 box straddling it, positioned to punch a clean hole.
PLATE_AND_BOX = """
GEOMETRY P;
P = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);
GEOMETRY B;
B = SHELL_BOX(
    point1 = [1.0, 1.0, -1.0],
    point2 = [3.0, 1.0, -1.0],
    point3 = [1.0, 3.0, -1.0],
    point4 = [1.0, 1.0, 1.0],
    sense = -1);
GEOMETRY X;
X = P - B;
"""

#: The same box, but with an edge deliberately skewed off perpendicular.
SKEWED_BOX = """
GEOMETRY P;
P = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);
GEOMETRY B;
B = SHELL_BOX(
    point1 = [0.0, 0.0, 0.0],
    point2 = [1.0, 0.0, 0.0],
    point3 = [0.5, 1.0, 0.0],
    point4 = [0.0, 0.0, 1.0],
    sense = -1);
GEOMETRY X;
X = P - B;
"""

STANDALONE_BOX = """
GEOMETRY B;
B = SHELL_SCS_BOX(xmax = 1.0, ymax = 2.0, height = 3.0);
"""

#: A prism on a 3-4-5 base triangle, extruded 2 along +Z.
PRISM = """
GEOMETRY P;
P = SHELL_TRIANGULAR_PRISM(
    point1 = [0.0, 0.0, 0.0],
    point2 = [3.0, 0.0, 0.0],
    point3 = [0.0, 4.0, 0.0],
    point4 = [0.0, 0.0, 2.0],
    nbase1 = 3000,
    ndelta1 = 1);
"""


#: A prism straddling a plate, positioned to punch a clean triangular hole.
#:
#: The base triangle (1,1)-(3,1)-(1,3) sits well inside the 4 x 4 plate, so the
#: hole is an interior one and its area is the triangle's own.
PLATE_AND_PRISM = """
GEOMETRY P;
P = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);
GEOMETRY T;
T = SHELL_TRIANGULAR_PRISM(
    point1 = [1.0, 1.0, -1.0],
    point2 = [3.0, 1.0, -1.0],
    point3 = [1.0, 3.0, -1.0],
    point4 = [1.0, 1.0, 1.0],
    sense = -1);
GEOMETRY X;
X = P - T;
"""


def build(tmp_path: Path, body: str) -> tuple:
    """Write a one-off model and read it back, returning the model and diagnostics."""
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    return model, model.io.read_esatan_erg(path)


def test_a_box_used_as_geometry_becomes_six_faces(tmp_path: Path) -> None:
    model, diagnostics = build(tmp_path, STANDALONE_BOX)
    group = model.get_group("B")
    assert isinstance(group, GeometryGroup)
    assert [child.name for child in group.children] == [f"B_face{n}" for n in range(1, 7)]
    total = sum(child.primitive.surface_area() for child in group.children)
    assert total == pytest.approx(2 * ((1 * 2) + (1 * 3) + (2 * 3)))
    assert "ERG_BOX_DECOMPOSED" in diagnostics.codes()
    assert "ERG_BOX_CUTTER" not in diagnostics.codes()


def test_box_faces_point_outwards(tmp_path: Path) -> None:
    """A closed shell has its inside on surface 2, so surface 1 must face out."""
    model, _ = build(tmp_path, STANDALONE_BOX)
    centre = np.array([0.5, 1.0, 1.5])
    for face in model.get_group("B").children:
        primitive = face.primitive
        outward = primitive.p1 - centre
        normal = primitive.normal_at_uv(np.array([0.5, 0.5]))
        assert float(np.dot(normal, outward)) > 0.0


def test_a_box_used_as_a_cutter_becomes_one_closed_solid(tmp_path: Path) -> None:
    """A group of surfaces cannot cut, so the cutter reading is a single solid."""
    model, diagnostics = build(tmp_path, PLATE_AND_BOX)
    cut = model.get_cut_group("X")
    assert isinstance(cut, GeometryGroupCutted)

    cutter = cut.cutters[0]
    assert cutter.name == "B"
    assert isinstance(cutter.primitive, pcc.gmm.Cube)
    assert cutter.primitive.extent == pytest.approx([2.0, 2.0, 2.0])
    # The cube is axis-aligned about its own origin, and the item's
    # transformation carries the box's frame and centre.
    assert cutter.transform.apply(np.zeros(3)) == pytest.approx([2.0, 2.0, 0.0])

    assert "ERG_BOX_CUTTER" in diagnostics.codes()
    assert "ERG_CUTTER_NOT_PRIMITIVE" not in diagnostics.codes()
    assert "ERG_BOX_DECOMPOSED" not in diagnostics.codes()


def test_a_box_cutter_removes_exactly_its_own_footprint(tmp_path: Path) -> None:
    model, _ = build(tmp_path, PLATE_AND_BOX)
    area = float(mesh_ops.compute_areas(model.get_cut_group("X").mesh).sum())
    assert area == pytest.approx((4.0 * 4.0) - (2.0 * 2.0))


def test_a_skewed_box_cutter_is_reported(tmp_path: Path) -> None:
    """A box is a right one whatever its points say, so moving them is worth saying."""
    _, diagnostics = build(tmp_path, SKEWED_BOX)
    assert "ERG_POINTS_MOVED" in diagnostics.codes()


def _by_points(kind: str, *points: tuple[float, float, float]) -> str:
    given = ", ".join(f"point{i} = {list(point)}" for i, point in enumerate(points, start=1))
    return f"GEOMETRY S;\nS = {kind}({given}, nbase1 = 10, ndelta1 = 1);"


def _faces(tmp_path: Path, body: str) -> list[tuple[int, list[float], list[float]]]:
    """Node, centre and outward normal of every face, all of them flat and with one node."""
    model, _ = build(tmp_path, body)
    faces = []
    for child in model.children_recursive():
        if isinstance(child, GeometryItem):
            shape = child.primitive
            assert isinstance(shape, pcc.gmm.Rectangle)
            p1, p2, p3 = (np.asarray(p) for p in (shape.p1, shape.p2, shape.p3))
            normal = np.cross(p2 - p1, p3 - p1)
            normal /= np.linalg.norm(normal)
            centre = (p2 + p3) / 2.0
            node = child.thermal_mesh.node1_start
            faces.append((node, list(centre.round(12) + 0.0), list(normal.round(12) + 0.0)))
    return faces


_BOX_EDGES = ((1.0, 1.0, 1.0), (2.0, 1.0, 1.0), (1.0, 3.0, 1.0), (1.0, 1.0, 4.0))
_PRISM_EDGES = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.3, 2.0, 0.0), (0.0, 0.0, 3.0))


@pytest.mark.parametrize(
    ("kind", "given", "used"),
    [
        # A second edge off the first one's normal plane, by 0.5 along it.
        ("SHELL_BOX", (*_BOX_EDGES[:2], (1.5, 3.0, 1.0), _BOX_EDGES[3]), _BOX_EDGES),
        # A third edge leaning along the first, and along the second.
        ("SHELL_BOX", (*_BOX_EDGES[:3], (1.5, 1.0, 4.0)), _BOX_EDGES),
        ("SHELL_BOX", (*_BOX_EDGES[:3], (1.0, 1.5, 4.0)), _BOX_EDGES),
        # Left-handed: the second edge turns round, and the third stays.
        ("SHELL_BOX", (*_BOX_EDGES[:2], (1.0, -1.0, 1.0), _BOX_EDGES[3]), _BOX_EDGES),
        ("SHELL_BOX", (*_BOX_EDGES[:2], (1.5, -1.0, 1.0), _BOX_EDGES[3]), _BOX_EDGES),
        # A prism whose top is below its base: the third corner crosses the first edge.
        (
            "SHELL_TRIANGULAR_PRISM",
            (*_PRISM_EDGES[:2], (0.3, -2.0, 0.0), _PRISM_EDGES[3]),
            _PRISM_EDGES,
        ),
        (
            "SHELL_TRIANGULAR_PRISM",
            (*_PRISM_EDGES[:2], (0.3, -2.0, 0.0), (0.5, 0.2, 3.0)),
            _PRISM_EDGES,
        ),
    ],
)
def test_points_out_of_place_make_the_right_shape(
    tmp_path: Path, kind: str, given: tuple, used: tuple
) -> None:
    """A box or a prism is right-handed and upright, with its nodes and outside in place."""
    expected = _faces(tmp_path, _by_points(kind, *used))
    assert len(expected) == (6 if kind == "SHELL_BOX" else 3)
    assert _faces(tmp_path, _by_points(kind, *given)) == [
        (node, pytest.approx(centre), pytest.approx(normal)) for node, centre, normal in expected
    ]
    _, diagnostics = build(tmp_path, _by_points(kind, *given))
    assert "ERG_POINTS_MOVED" in diagnostics.codes()
    _, diagnostics = build(tmp_path, _by_points(kind, *used))
    assert "ERG_POINTS_MOVED" not in diagnostics.codes()


@pytest.mark.parametrize(
    ("kind", "points"),
    [
        ("SHELL_BOX", (*_BOX_EDGES[:3], (1.5, 2.0, 1.0))),
        # The first three in a line, but for the last digit of a double.
        ("SHELL_BOX", ((0.1, 0.7, 0.3), (0.2, 0.9, 0.6), (0.4, 1.3, 1.2), (0.3, 0.0, 1.7))),
        ("SHELL_TRIANGULAR_PRISM", (*_PRISM_EDGES[:3], (0.5, 0.5, 0.0))),
        (
            "SHELL_TRIANGULAR_PRISM",
            ((0.1, 0.7, 0.3), (0.2, 0.9, 0.6), (0.4, 1.3, 1.2), (0.3, 0.0, 1.7)),
        ),
    ],
)
def test_points_in_one_plane_make_no_solid(tmp_path: Path, kind: str, points: tuple) -> None:
    model, diagnostics = build(tmp_path, _by_points(kind, *points))
    assert "ERG_BAD_PRIMITIVE" in diagnostics.codes()
    assert not [c for c in model.children_recursive() if isinstance(c, GeometryItem)]


def test_a_point_moved_by_its_rounding_says_how_far(tmp_path: Path) -> None:
    # Turned 30 degrees, with the points written to six decimals.
    points = ((0.0, 0.0, 0.0), (0.866025, 0.5, 0.0), (-0.15, 0.259808, 0.0), (0.0, 0.0, 1.0))
    _, diagnostics = build(tmp_path, _by_points("SHELL_BOX", *points))
    (moved,) = [d.message for d in diagnostics if d.code == "ERG_POINTS_MOVED"]
    # What point3 has along the first edge, by hand: (0.129904 - 0.12990375) / 1.
    assert "point3 by 2.5e-07 to" in moved


def test_the_faces_of_a_box_carry_its_attributes(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "OPTICAL Paint;\nDEFINE_OPTICAL (optical = Paint, ir_emiss = 0.8, solar_absorb = 0.3);\n"
        "GEOMETRY B;\n"
        "B = SHELL_SCS_BOX(xmax = 1.0, ymax = 1.0, height = 1.0, opt1 = Paint, opt2 = Paint,"
        ' colour1 = "DARK_GREY", thick = 0.004);',
    )
    for face in model.get_group("B").children:
        mesh = face.thermal_mesh
        assert mesh.side1_optical is not None
        assert mesh.side1_optical.name == "Paint"
        assert (mesh.side1_thick, mesh.side2_thick) == pytest.approx((0.002, 0.002))


def test_a_prism_becomes_three_side_walls(tmp_path: Path) -> None:
    """The triangular ends are absent, not merely undecomposed.

    A shell prism is three rectangles and no triangles, so adding end caps would
    invent surface area the source has not got.  The wall areas are the base
    edges (3, 5, 4) times the height.
    """
    model, diagnostics = build(tmp_path, PRISM)
    group = model.get_group("P")
    assert isinstance(group, GeometryGroup)
    assert [child.name for child in group.children] == [f"P_face{n}" for n in (1, 2, 3)]
    areas = [child.primitive.surface_area() for child in group.children]
    assert areas == pytest.approx([3.0 * 2.0, 5.0 * 2.0, 4.0 * 2.0])
    assert "ERG_PRISM_DECOMPOSED" in diagnostics.codes()


def test_prism_walls_point_outwards(tmp_path: Path) -> None:
    model, _ = build(tmp_path, PRISM)
    centroid = np.array([1.0, 4.0 / 3.0, 1.0])
    for wall in model.get_group("P").children:
        primitive = wall.primitive
        normal = primitive.normal_at_uv(np.array([0.5, 0.5]))
        assert float(np.dot(normal, primitive.p1 - centroid)) > 0.0


def test_prism_walls_continue_one_node_sequence(tmp_path: Path) -> None:
    model, _ = build(tmp_path, PRISM)
    starts = [wall.thermal_mesh.node1_start for wall in model.get_group("P").children]
    assert starts == [3000, 3001, 3002]


def test_a_prism_used_as_a_cutter_becomes_one_closed_solid(tmp_path: Path) -> None:
    """The second reading, which the walls alone could never give.

    A group of surfaces cannot cut, and the three walls are not a closed volume
    even taken together -- the ends are missing.  The cutter reading closes it.
    """
    model, diagnostics = build(tmp_path, PLATE_AND_PRISM)
    cut = model.get_cut_group("X")
    assert isinstance(cut, GeometryGroupCutted)

    cutter = cut.cutters[0]
    assert cutter.name == "T"
    assert isinstance(cutter.primitive, pcc.gmm.TriangularPrism)
    # Given in the frame the file used, so no placement transformation is needed.
    assert cutter.primitive.p1 == pytest.approx([1.0, 1.0, -1.0])
    assert cutter.primitive.p4 == pytest.approx([1.0, 1.0, 1.0])

    assert "ERG_PRISM_CUTTER" in diagnostics.codes()
    assert "ERG_CUTTER_NOT_PRIMITIVE" not in diagnostics.codes()
    # The walls were never built, so reporting them would be a lie.
    assert "ERG_PRISM_DECOMPOSED" not in diagnostics.codes()


def test_a_prism_cutter_removes_exactly_its_own_footprint(tmp_path: Path) -> None:
    """Against the closed form: a 4 x 4 plate less the base triangle's 2."""
    model, _ = build(tmp_path, PLATE_AND_PRISM)
    area = float(mesh_ops.compute_areas(model.get_cut_group("X").mesh).sum())
    assert area == pytest.approx((4.0 * 4.0) - (0.5 * 2.0 * 2.0))


#: A plate a paraboloid is aimed at.  A paraboloid is an open surface, so there
#: is nothing there to be inside of and it cannot be a tool.
PLATE_AND_PARABOLOID = """
GEOMETRY P;
P = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);
GEOMETRY B;
B = SHELL_SCS_PARABOLOID(
    flength = 0.5,
    hmin = 0.0,
    hmax = 2.0,
    sense = -1);
GEOMETRY X;
X = P - B;
"""


@pytest.mark.parametrize(("height", "reported"), [("0.0", False), ("0.5", True)])
def test_a_paraboloid_cut_off_above_its_vertex_is_reported(
    tmp_path: Path, height: str, reported: bool
) -> None:
    body = f"""
S = SHELL_PARABOLOID(point1 = [0.0, 0.0, 0.0], point2 = [0.0, 0.0, 1.0],
    point3 = [1.0, 0.0, 1.0], point5 = [0.0, 0.0, {height}], sense = 1);
"""
    _, diagnostics = build(tmp_path, body)
    assert ("ERG_PARABOLOID_TRUNCATION" in {d.code for d in diagnostics}) == reported


def test_a_truncation_that_a_new_value_brings_is_reported(tmp_path: Path) -> None:
    body = """
POINT Q;
Q = [0.0, 0.0, 0.0];
GEOMETRY S;
S = SHELL_PARABOLOID(point1 = [0.0, 0.0, 0.0], point2 = [0.0, 0.0, 1.0],
    point3 = [1.0, 0.0, 1.0], point5 = Q, sense = 1);
Q = [0.0, 0.0, 0.5];
"""
    _, diagnostics = build(tmp_path, body)
    codes = [d.code for d in diagnostics]
    assert "ERG_FOLLOWED_VARIABLE" in codes
    assert codes.count("ERG_PARABOLOID_TRUNCATION") == 1


def test_a_shape_that_encloses_nothing_cannot_cut(tmp_path: Path) -> None:
    """The refusal is about the shape, not about the statement asking for it.

    A paraboloid is written exactly as a cone is and asks to cut in exactly the
    same words; what separates them is that one bounds a volume and the other
    does not.  The plate has to survive whole rather than be dropped with the
    tool: leaving it uncut keeps geometry the file has, with the difference
    reported.
    """
    model, diagnostics = build(tmp_path, PLATE_AND_PARABOLOID)
    refusals = [note for note in diagnostics if note.code == "ERG_CUTTER_NOT_SOLID"]
    assert len(refusals) == 1
    assert "B" in refusals[0].message
    assert "ERG_CUTTER_NOT_PRIMITIVE" not in diagnostics.codes()
    assert not [
        child for child in model.children_recursive() if isinstance(child, GeometryGroupCutted)
    ]
    assert model.get_item("P").primitive.surface_area() == pytest.approx(16.0)


# -- cutters moved after their definition ------------------------------------

_PLATE_1M = (
    "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nodes1 = 4, nodes2 = 4);\n"
)


def test_a_box_cutter_moved_after_its_definition_cuts_where_it_was_moved(tmp_path: Path) -> None:
    # A 0.2 x 0.2 box around the origin, turned and then moved to the middle of
    # the plate: unmoved it would take 0.01 off the corner instead.
    model, _ = build(
        tmp_path,
        _PLATE_1M + "GEOMETRY K;\nK = SHELL_BOX(point1 = [-0.1, -0.1, -0.5], "
        "point2 = [0.1, -0.1, -0.5], point3 = [-0.1, 0.1, -0.5], point4 = [-0.1, -0.1, 0.5], "
        "sense = -1);\n"
        "K = ROTATE(object_name = K, z_ang = 30.0);\n"
        "K = TRANSLATE(object_name = K, x_dist = 0.5, y_dist = 0.5);\n"
        "GEOMETRY X;\nX = P - K;",
    )
    area = float(mesh_ops.compute_areas(model.get_cut_group("X").mesh).sum())
    assert area == pytest.approx(1.0 - 0.2 * 0.2)


def test_a_prism_cutter_moved_after_its_definition_cuts_where_it_was_moved(
    tmp_path: Path,
) -> None:
    # Defined far from the plate, so unmoved it would cut nothing.
    model, _ = build(
        tmp_path,
        _PLATE_1M + "GEOMETRY K;\nK = SHELL_TRIANGULAR_PRISM(point1 = [5.0, 5.0, -0.5], "
        "point2 = [5.2, 5.0, -0.5], point3 = [5.0, 5.2, -0.5], point4 = [5.0, 5.0, 0.5], "
        "sense = -1);\n"
        "K = TRANSLATE(object_name = K, x_dist = -4.6, y_dist = -4.6);\n"
        "GEOMETRY X;\nX = P - K;",
    )
    area = float(mesh_ops.compute_areas(model.get_cut_group("X").mesh).sum())
    assert area == pytest.approx(1.0 - 0.5 * 0.2 * 0.2)
