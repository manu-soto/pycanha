"""Building a GeometryModel from ESATAN geometry.

The assertions are numeric and hand-computed rather than snapshots: the
conversions that matter here (degrees to radians, latitude to axial truncation,
the transposed bulk triple, the rotation order) all produce models that look
entirely plausible when they are wrong, so only arithmetic catches them.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.gmm import (
    ActiveSide,
    GeometryGroup,
    GeometryGroupCutted,
    GeometryItem,
    GeometryModel,
)
from pycanha.gmm.mesh import ops as mesh_ops
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan.geometry import cuts_to_esatan_mesh, esatan_mesh_to_cuts
from pycanha.io.esatan.lang.parser import _blank_stray_comment_ends

if TYPE_CHECKING:
    from pycanha.io.diagnostics import Diagnostic, DiagnosticCollector
    from pycanha.io.esatan.geometry.builder import ErgTemperatureUnits

DISC_ERG = Path(__file__).resolve().parents[2] / "data" / "esatan" / "DISC" / "DISC.erg"

_PAINT = "OPTICAL Paint;\nDEFINE_OPTICAL (optical = Paint, ir_emiss = 0.8, solar_absorb = 0.3);\n"


def build(tmp_path: Path, body: str, *, name: str = "M", strict: bool = False) -> tuple:
    """Write a one-off model and read it back, returning the model and diagnostics."""
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL {name}\n{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel(name)
    return model, model.io.read_esatan_erg(path, strict=strict)


# -- the reference model ---------------------------------------------------


def test_disc_model_geometry_is_exact() -> None:
    model = GeometryModel("DISCTR")
    model.io.read_esatan_erg(DISC_ERG)

    sphere = model.get_item("BOUND")
    disc = model.get_item("DISC")
    # lat_min/lat_max of -90/+90 must become truncations of -/+radius; mapping
    # them to 0/0 looks like "untruncated" and gives a zero-area sphere.
    assert sphere.primitive.surface_area() == pytest.approx(4 * math.pi * 0.11**2)
    assert disc.primitive.surface_area() == pytest.approx(math.pi * 0.1**2)


def test_disc_model_materials() -> None:
    model = GeometryModel("DISCTR")
    model.io.read_esatan_erg(DISC_ERG)
    mesh = model.get_item("DISC").thermal_mesh

    # The source triple is [density, specific heat, conductivity]; the
    # constructor takes density, conductivity, specific heat.
    bulk = mesh.side1_material
    assert bulk is not None
    assert (bulk.density, bulk.conductivity, bulk.specific_heat) == (1400.0, 0.2, 2900.0)

    optical = mesh.side1_optical
    assert optical is not None
    assert optical.emissivity_ir == pytest.approx(0.4)
    assert optical.absorptivity_solar == pytest.approx(0.4)

    # A single 0.01 thickness is shared between the two participating surfaces.
    assert (mesh.side1_thick, mesh.side2_thick) == pytest.approx((0.005, 0.005))


@pytest.mark.parametrize(
    ("side1", "side2", "nbase2", "capacitance", "in_plane"),
    [
        # A 0.2 x 0.1 m strip of 2 x 1 cells, 2 mm of
        # aluminium (the whole thickness: C = 48.6 J/K a cell, GL = 0.3 W/K):
        # half the thickness on each surface, whatever their activity.
        ("Active", "Inactive", 1, {1: 24.3}, {(1, 2): 0.15}),
        ("Conductive", "Inactive", 1, {1: 24.3}, {(1, 2): 0.15}),
        ("Radiative", "Inactive", 1, {1: 24.3}, {}),
        ("Radiative", "Radiative", 1, {1: 48.6}, {}),
        ("Radiative", "Active", 11, {1: 24.3, 11: 24.3}, {(11, 12): 0.15}),
        ("Active", "Active", 1, {1: 48.6}, {(1, 2): 0.3}),
    ],
)
def test_single_thickness_is_halved_onto_each_surface(
    tmp_path: Path,
    side1: str,
    side2: str,
    nbase2: int,
    capacitance: dict[int, float],
    in_plane: dict[tuple[int, int], float],
) -> None:
    path = tmp_path / "strip.erg"
    path.write_text(
        "BEGIN_MODEL M\n"
        "OPTICAL BLK;\nBLK = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];\n"
        'BULK AL;\nDEFINE_BULK (bulk = AL, density = 2700.0, sp_heat = 900.0, type = "Isotropic", '
        "cond = 150.0);\n"
        "GEOMETRY S;\nS = SHELL_RECTANGLE(point1 = [0.0, 0.0, 0.0], point2 = [0.2, 0.0, 0.0], "
        f'point4 = [0.0, 0.1, 0.0], side1 = "{side1}", side2 = "{side2}", nbase1 = 1, '
        f'nbase2 = {nbase2}, opt1 = BLK, opt2 = BLK, bulk = AL, composition = "SINGLE", '
        "thick = 0.002, nodes1 = 2, nodes2 = 1);\nM = S;\nEND_MODEL\n",
        encoding="utf-8",
    )
    thermal_model = ThermalModel("M")
    thermal_model.gmm.io.read_esatan_erg(path)
    thermal_model.build_tmm_from_gmm()
    nodes = thermal_model.tmm.nodes
    for node, expected in capacitance.items():
        assert nodes.get_C(node) == pytest.approx(expected), node
    couplings = thermal_model.tmm.conductive_couplings
    for (n1, n2), expected in in_plane.items():
        assert couplings.get_coupling_value(n1, n2) == pytest.approx(expected), (n1, n2)


def test_disc_model_node_merging() -> None:
    """Equal nbase and ndelta on both surfaces give one node through the thickness."""
    model = GeometryModel("DISCTR")
    model.io.read_esatan_erg(DISC_ERG)
    mesh = model.get_item("DISC").thermal_mesh
    assert mesh.node1_start == mesh.node2_start == 1000
    assert mesh.node_of(0, 0, 1) == mesh.node_of(0, 0, 2)


# -- angles, truncations and the by-parameters family ----------------------


def test_a_full_sector_becomes_exactly_two_pi(tmp_path: Path) -> None:
    model, _ = build(tmp_path, "GEOMETRY D;\nD = SHELL_SCS_DISC(rmax = 1.0, angmax = 360.0);")
    disc = model.get_item("D").primitive
    assert disc.end_angle == pytest.approx(2 * math.pi)
    assert disc.surface_area() == pytest.approx(math.pi)


def test_disc_height_goes_into_the_primitive_not_the_transform(tmp_path: Path) -> None:
    """An offset primitive keeps its own points, leaving the transform for ROTATE/TRANSLATE."""
    model, _ = build(tmp_path, "GEOMETRY D;\nD = SHELL_SCS_DISC(rmax = 1.0, height = 0.25);")
    item = model.get_item("D")
    assert item.transform.is_identity()
    assert item.primitive.p1 == pytest.approx(np.array([0.0, 0.0, 0.25]))


def test_hemisphere_truncation(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY S;\nS = SHELL_SCS_SPHERE(radius = 2.0, lat_min = 0.0, lat_max = 90.0);",
    )
    sphere = model.get_item("S").primitive
    assert (sphere.base_truncation, sphere.apex_truncation) == pytest.approx((0.0, 2.0))
    assert sphere.surface_area() == pytest.approx(2 * math.pi * 2.0**2)


def test_cylinder_spans_hmin_to_hmax(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.5, hmin = 1.0, hmax = 3.0);",
    )
    cylinder = model.get_item("C").primitive
    assert cylinder.surface_area() == pytest.approx(2 * math.pi * 0.5 * 2.0)


def test_cone_is_given_by_half_angle_and_two_heights(tmp_path: Path) -> None:
    """The radius at height h is h*tan(semi_ang), measured from the apex."""
    model, _ = build(
        tmp_path,
        "GEOMETRY K;\nK = SHELL_SCS_CONE(semi_ang = 45.0, hmin = 1.0, hmax = 2.0);",
    )
    cone = model.get_item("K").primitive
    assert (cone.radius1, cone.radius2) == pytest.approx((1.0, 2.0))
    slant = math.sqrt(2.0)
    assert cone.surface_area() == pytest.approx(math.pi * (1.0 + 2.0) * slant)


def test_cone_stands_on_its_minor_base_not_on_its_apex(tmp_path: Path) -> None:
    """The heights locate the frustum on the cone, not the cone in space.

    A cone is placed with its smaller end on the local origin, so it reaches
    ``hmax - hmin`` and not ``hmax``.
    """
    model, _ = build(
        tmp_path,
        "GEOMETRY K;\nK = SHELL_SCS_CONE(semi_ang = 45.0, hmin = 1.0, hmax = 2.0);",
    )
    cone = model.get_item("K").primitive
    assert list(cone.p1) == pytest.approx([0.0, 0.0, 0.0])
    assert list(cone.p2) == pytest.approx([0.0, 0.0, 1.0])


def test_scs_rectangle_edges(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 2.0, ymax = 3.0, height = 1.0);",
    )
    rectangle = model.get_item("R").primitive
    assert rectangle.surface_area() == pytest.approx(6.0)
    assert rectangle.p1 == pytest.approx(np.array([0.0, 0.0, 1.0]))


# -- the by-points family --------------------------------------------------


def test_point_rectangle_uses_corners_one_two_and_four(tmp_path: Path) -> None:
    """ESATAN names the three given corners 1, 2 and 4; corner 3 is implied."""
    model, _ = build(
        tmp_path,
        "GEOMETRY R;\nR = SHELL_RECTANGLE(point1 = [0, 0, 0], point2 = [2, 0, 0], "
        "point4 = [0, 3, 0]);",
    )
    assert model.get_item("R").primitive.surface_area() == pytest.approx(6.0)


def test_rectangle_point4_is_slid_back_onto_the_perpendicular(tmp_path: Path) -> None:
    """``point4`` fixes the width, not a corner: ESATAN slides it along P1P2.

    Read as a corner instead, this is a 2 x 3.606 parallelogram leaning 56
    degrees over -- and one of the *same area*, because sliding a corner along
    the opposite edge does not change it, so only the shape gives it away.
    ESATAN's own STEP-TAS export of this shape puts point4 at [0, 3, 0].
    """
    model, _ = build(
        tmp_path,
        "GEOMETRY R;\nR = SHELL_RECTANGLE(point1 = [0, 0, 0], point2 = [2, 0, 0], "
        "point4 = [2, 3, 0]);",
    )
    rectangle = model.get_item("R").primitive
    assert rectangle.p1 == pytest.approx(np.array([0.0, 0.0, 0.0]))
    assert rectangle.p2 == pytest.approx(np.array([2.0, 0.0, 0.0]))
    assert rectangle.p3 == pytest.approx(np.array([0.0, 3.0, 0.0]))
    assert rectangle.is_valid()
    assert rectangle.surface_area() == pytest.approx(6.0)


def test_quadrilateral_point4_is_dropped_onto_the_plane_of_the_others(tmp_path: Path) -> None:
    """The four corners are coplanar; ESATAN moves ``point4`` normal to P1P2P3."""
    model, _ = build(
        tmp_path,
        "GEOMETRY Q;\nQ = SHELL_QUADRILATERAL(point1 = [0, 0, 0], point2 = [2, 0, 0], "
        "point3 = [2, 1, 0], point4 = [0, 1, 0.5]);",
    )
    quadrilateral = model.get_item("Q").primitive
    assert quadrilateral.p4 == pytest.approx(np.array([0.0, 1.0, 0.0]))
    assert quadrilateral.is_valid()
    assert quadrilateral.surface_area() == pytest.approx(2.0)


def test_a_quadrilateral_whose_first_three_corners_are_collinear_is_refused(
    tmp_path: Path,
) -> None:
    """Collinear corners span no plane, so there is nothing to drop point4 onto."""
    _, diagnostics = build(
        tmp_path,
        "GEOMETRY Q;\nQ = SHELL_QUADRILATERAL(point1 = [0, 0, 0], point2 = [1, 0, 0], "
        "point3 = [2, 0, 0], point4 = [0, 1, 0]);",
    )
    assert "ERG_BAD_PRIMITIVE" in diagnostics.codes()


def test_point_disc_takes_centre_axis_and_rim(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY D;\nD = SHELL_DISC(point1 = [0, 0, 0], point2 = [0, 0, 5], "
        "point3 = [2, 0, 0], point5 = [1, 0, 0]);",
    )
    disc = model.get_item("D").primitive
    assert (disc.inner_radius, disc.outer_radius) == pytest.approx((1.0, 2.0))
    assert disc.surface_area() == pytest.approx(math.pi * (2.0**2 - 1.0**2))


def test_point_disc_sector_angle_from_point4(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY D;\nD = SHELL_DISC(point1 = [0, 0, 0], point2 = [0, 0, 1], "
        "point3 = [1, 0, 0], point4 = [0, 1, 0]);",
    )
    disc = model.get_item("D").primitive
    assert disc.end_angle == pytest.approx(math.pi / 2)
    assert disc.surface_area() == pytest.approx(math.pi / 4)


def test_point_cylinder_height_is_the_axis_length(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY C;\nC = SHELL_CYLINDER(point1 = [0, 0, 0], point2 = [0, 0, 4], "
        "point3 = [0.5, 0, 0]);",
    )
    assert model.get_item("C").primitive.surface_area() == pytest.approx(2 * math.pi * 0.5 * 4)


def test_point_cone_apex_and_frustum(tmp_path: Path) -> None:
    """point1 is the apex and point5 cuts the tip off, scaling the radius linearly."""
    model, _ = build(
        tmp_path,
        "GEOMETRY K;\nK = SHELL_CONE(point1 = [0, 0, 0], point2 = [0, 0, 2], "
        "point3 = [2, 0, 2], point5 = [0, 0, 1]);",
    )
    cone = model.get_item("K").primitive
    assert (cone.radius1, cone.radius2) == pytest.approx((1.0, 2.0))


def test_point_sphere_truncations_are_axial_heights(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY S;\nS = SHELL_SPHERE(point1 = [0, 0, 0], point2 = [0, 0, 1], "
        "point3 = [3, 0, 0], point5 = [0, 0, 0], point6 = [0, 0, 3]);",
    )
    sphere = model.get_item("S").primitive
    assert (sphere.base_truncation, sphere.apex_truncation) == pytest.approx((0.0, 3.0))
    assert sphere.surface_area() == pytest.approx(2 * math.pi * 3.0**2)


@pytest.mark.parametrize("beyond", [0.0, 1e-7, 1e-3, 1.0])
def test_a_sphere_cut_beyond_its_pole_is_whole(tmp_path: Path, beyond: float) -> None:
    """A plane that does not meet the sphere truncates nothing; the mesh was empty."""
    model, _ = build(
        tmp_path,
        "GEOMETRY S;\nS = SHELL_SPHERE(point1 = [0, 0, 0], point2 = [0, 0, 1], "
        f"point3 = [1, 0, 0], point5 = [0, 0, {-1.0 - beyond!r}], "
        f"point6 = [0, 0, {1.0 + beyond!r}]);",
    )
    sphere = model.get_item("S").primitive
    assert (sphere.base_truncation, sphere.apex_truncation) == (-1.0, 1.0)
    assert sphere.is_valid()


def test_a_tilted_sphere_keeps_its_surface_when_its_poles_are_rounded(tmp_path: Path) -> None:
    """The points of an .erg have a few decimals, so a pole may fall just outside."""
    axis = np.array([0.4, 0.5, math.sqrt(1 - 0.41)])
    rim = np.cross(axis, [0.0, 0.0, 1.0])
    rim /= np.linalg.norm(rim)
    radii = np.linspace(0.2, 2.0, 37)
    body = ""
    for k, radius in enumerate(radii):
        points = {1: 0 * axis, 2: axis, 3: radius * rim, 5: -radius * axis, 6: radius * axis}
        given = ", ".join(
            f"point{n} = [{x:.7f}, {y:.7f}, {z:.7f}]" for n, (x, y, z) in points.items()
        )
        body += f"GEOMETRY S{k};\nS{k} = SHELL_SPHERE({given});\n"
    model, _ = build(tmp_path, body)
    for k, radius in enumerate(radii):
        sphere = model.get_item(f"S{k}").primitive
        assert sphere.is_valid()
        assert sphere.surface_area() == pytest.approx(4 * math.pi * radius**2, rel=1e-5)


# -- meshing ---------------------------------------------------------------


@pytest.mark.parametrize("faces", [1, 2, 5, 10])
@pytest.mark.parametrize("ratio", [1.0, 0.5, 2.0, 1.5])
def test_mesh_conversion_round_trips(faces: int, ratio: float) -> None:
    cuts = esatan_mesh_to_cuts(nodes=faces, ratio=ratio)
    assert cuts[0] == 0.0
    assert cuts[-1] == pytest.approx(1.0)
    assert len(cuts) == faces + 1
    recovered = cuts_to_esatan_mesh(cuts)
    assert recovered is not None
    recovered_faces, recovered_ratio = recovered
    assert recovered_faces == faces
    if faces > 1:
        assert recovered_ratio == pytest.approx(ratio)


def test_geometric_mesh_lengths_follow_the_ratio() -> None:
    """A ratio of 2 makes each face twice the previous one: 1 : 2 : 4."""
    cuts = esatan_mesh_to_cuts(nodes=3, ratio=2.0)
    lengths = np.diff(cuts)
    assert (lengths / lengths[0]) == pytest.approx([1.0, 2.0, 4.0])


def test_irregular_cuts_have_no_count_and_ratio() -> None:
    assert cuts_to_esatan_mesh([0.0, 0.1, 0.9, 1.0]) is None


def test_mesh_positions_map_directly(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        'GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, meshType1 = "positions", '
        "meshPositions1 = {0.3, 0.6});",
    )
    assert list(model.get_item("R").thermal_mesh.dir1_mesh) == pytest.approx([0.0, 0.3, 0.6, 1.0])


def test_direction_one_is_the_angular_direction_of_a_cylinder(tmp_path: Path) -> None:
    """Direction 1 runs around a surface of revolution, direction 2 along its axis.

    Swapping the two leaves every area and coordinate correct while transposing
    the mesh and the node numbering of every disc, cylinder, cone and sphere, so
    nothing else in this file would catch it.
    """
    model, _ = build(
        tmp_path,
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 1.0, hmax = 2.0, nodes1 = 4, nodes2 = 3);",
    )
    item = model.get_item("C")
    assert len(item.thermal_mesh.dir1_mesh) - 1 == 4
    assert len(item.thermal_mesh.dir2_mesh) - 1 == 3
    # The primitive's first parameter is the angle and its second the height.
    around = item.primitive.to_cartesian(np.array([math.pi / 2, 0.0]))
    along = item.primitive.to_cartesian(np.array([0.0, 2.0]))
    assert around == pytest.approx(np.array([0.0, 1.0, 0.0]), abs=1e-12)
    assert along == pytest.approx(np.array([1.0, 0.0, 2.0]), abs=1e-12)


def test_node_numbers_land_on_the_same_faces_as_the_source(tmp_path: Path) -> None:
    """Faces run with direction 1 fastest, so nbase/ndelta reproduce exactly.

    ESATAN numbers a surface's faces ``nbase + (i1 + i2 * n1) * ndelta``, and
    STEP-TAS lists them in that same order.  Transposing the two directions
    leaves every area and coordinate correct, so only the node numbers
    themselves catch it.
    """
    model, _ = build(
        tmp_path,
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 1.0, hmax = 1.0, "
        "nodes1 = 2, nodes2 = 3, nbase1 = 100, ndelta1 = 1);",
    )
    mesh = model.get_item("C").thermal_mesh
    assert [[mesh.node_of(i, j, 1) for j in range(3)] for i in range(2)] == [
        [100, 102, 104],
        [101, 103, 105],
    ]


def test_variables_declared_together_are_each_read(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "REAL width = 0.5, depth = 0.25;\nGEOMETRY R;\n"
        "R = SHELL_SCS_RECTANGLE(xmax = width, ymax = depth, nbase1 = 1, nbase2 = 2);",
    )
    assert model.get_item("R").primitive.surface_area() == pytest.approx(0.125)
    assert not diagnostics.codes()


def test_a_user_procedure_and_an_element_attribute_are_reported_not_misread(
    tmp_path: Path,
) -> None:
    """Valid language the reader does not apply: named, and the read goes on."""
    model, diagnostics = build(
        tmp_path,
        "REAL twice (value)\nIN REAL value;\nBEGIN_PROCEDURE\nRETURN (2.0 * value);\n"
        "END_PROCEDURE\nREAL sizes[2] = {1.0, 2.0};\nsizes[2].X = 3.0;\n"
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = sizes[2], ymax = 1.0, nbase1 = 1);",
    )
    assert {"ERG_USER_PROCEDURE", "ERG_ELEMENT_ATTRIBUTE"} <= diagnostics.codes()
    # The element itself is untouched.
    assert model.get_item("R").primitive.surface_area() == pytest.approx(2.0)


def test_a_zero_increment_puts_every_face_on_one_node(tmp_path: Path) -> None:
    """ndelta = 0 is the ESATAN idiom for one node over a whole surface."""
    model, _ = build(
        tmp_path,
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 1.0, hmax = 1.0, "
        "nodes1 = 2, nodes2 = 3, nbase1 = 500, ndelta1 = 0);",
    )
    mesh = model.get_item("C").thermal_mesh
    assert {mesh.node_of(i, j, 1) for i in range(2) for j in range(3)} == {500}


def _auto_plate(name: str, extra: str = "") -> str:
    return (
        f"GEOMETRY {name};\n{name} = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0"
        f"{', ' + extra if extra else ''});\n"
    )


def _numbers(model: GeometryModel, name: str, side: int) -> list[int]:
    """The node numbers of one side of a surface meshed along direction 1 only."""
    mesh = model.get_item(name).thermal_mesh
    if getattr(mesh, f"node{side}_start") < 0:
        return []
    return [mesh.node_of(i, 0, side) for i in range(len(mesh.dir1_mesh) - 1)]


def test_absent_node_base_is_numbered_in_the_order_of_the_model(tmp_path: Path) -> None:
    """One number per face pair, from 1, in hierarchy order, past every stated number.

    The model is assembled in another order than the shells are defined, so
    the numbers follow the hierarchy and not the file.  A shell with neither
    side numbered gets one set of numbers for both; a side left without an
    ``nbase`` next to a numbered one gets its own; an inactive side none.
    """
    model, diagnostics = build(
        tmp_path,
        _auto_plate("E", 'side2 = "Inactive"')
        + _auto_plate("C", "nodes1 = 3")
        + _auto_plate("A")
        + _auto_plate("B", "nodes1 = 2, nbase = 2")
        + _auto_plate("D", "nbase1 = 20")
        + "GEOMETRY M;\nM = A + B + C + D + E;",
    )
    assert (_numbers(model, "A", 1), _numbers(model, "A", 2)) == ([1], [1])
    assert _numbers(model, "B", 1) == [2, 3]
    assert (_numbers(model, "C", 1), _numbers(model, "C", 2)) == ([4, 5, 6], [4, 5, 6])
    assert (_numbers(model, "D", 1), _numbers(model, "D", 2)) == ([20], [7])
    assert (_numbers(model, "E", 1), _numbers(model, "E", 2)) == ([8], [])
    # Numbered as the source model numbers them, and said so.
    assert diagnostics.codes() == {"ERG_AUTO_NODE_NUMBERS"}
    (note,) = (d for d in diagnostics if d.code == "ERG_AUTO_NODE_NUMBERS")
    assert "1 to 8" in note.message


@pytest.mark.parametrize(
    ("edit", "first"),
    [
        ('RENAME(old_name = "A", new_name = "Z");\n', "Z"),
        ("A = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 5.0);\n", "A"),
    ],
    ids=["renamed", "assigned again"],
)
def test_a_part_keeps_its_place_in_its_group(tmp_path: Path, edit: str, first: str) -> None:
    """The order of a group numbers its nodes, and a new name or shape does not change it."""
    model, _ = build(
        tmp_path,
        _auto_plate("A")
        + _auto_plate("B", "nodes1 = 2")
        + _auto_plate("C")
        + f"GEOMETRY G;\nG = A + B + C;\n{edit}GEOMETRY M;\nM = G;",
    )
    assert _numbers(model, first, 1) == [1]
    assert _numbers(model, "B", 1) == [2, 3]
    assert _numbers(model, "C", 1) == [4]


def test_automatic_numbers_after_an_item_left_out_are_reported(tmp_path: Path) -> None:
    """ESATAN numbers a torus too, where it stands; the numbers after it are uncertain."""
    _, diagnostics = build(
        tmp_path,
        _auto_plate("A")
        + "GEOMETRY T;\nT = SHELL_TORUS(point1 = [0.0, 0.0, 0.0], point2 = [0.0, 0.0, 1.0], "
        "point3 = [1.0, 0.0, 0.0], minor_radius = 0.1);\n"
        + _auto_plate("B")
        + "GEOMETRY M;\nM = A + T + B;",
    )
    assert {"ERG_AUTO_NODE_NUMBERS", "ERG_AUTO_NUMBERS_UNCERTAIN"} <= diagnostics.codes()


def test_automatic_numbering_can_be_left_out(tmp_path: Path) -> None:
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{_auto_plate('A')}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    diagnostics = model.io.read_esatan_erg(path, number_automatically=False)
    assert model.get_item("A").thermal_mesh.node1_start == -1
    assert diagnostics.codes() == {"ERG_NO_NODE_NUMBERS"}


def test_a_zero_node_base_is_numbered_too(tmp_path: Path) -> None:
    model, _ = build(tmp_path, _auto_plate("R", "nbase1 = 0, nbase2 = 0"))
    assert (_numbers(model, "R", 1), _numbers(model, "R", 2)) == ([1], [1])


def test_automatic_numbers_are_one_run_past_a_stated_number(tmp_path: Path) -> None:
    """A surface's numbers are never split around a number another surface states.

    A one-face surface still takes the free number below the stated one; a
    two-face surface that would straddle it starts after it.
    """
    model, _ = build(
        tmp_path,
        _auto_plate("A")
        + _auto_plate("B", "nodes1 = 2")
        + _auto_plate("S", "nbase = 3")
        + _auto_plate("C")
        + "GEOMETRY M;\nM = A + B + S + C;",
    )
    assert _numbers(model, "A", 1) == [1]
    assert _numbers(model, "B", 1) == [4, 5]
    assert _numbers(model, "C", 1) == [6]


# -- structure -------------------------------------------------------------


def test_combination_builds_a_group(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY A;\nA = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "GEOMETRY B;\nB = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "GEOMETRY G;\nG = A + B;",
    )
    group = model.get_group("G")
    assert isinstance(group, GeometryGroup)
    assert [child.name for child in group.children] == ["A", "B"]
    assert [child.name for child in model.children] == ["G"]


def test_cut_with_sense_minus_one_builds_a_cut_group(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);\n"
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.5, hmax = 1.0, sense = -1);\n"
        "GEOMETRY X;\nX = P - C;",
    )
    cut = model.get_cut_group("X")
    assert isinstance(cut, GeometryGroupCutted)
    assert [target.name for target in cut.targets] == ["P"]
    assert [cutter.name for cutter in cut.cutters] == ["C"]
    assert "ERG_CUTTER_SENSE" not in diagnostics.codes()


MIXED_COMPOSITION = """
GEOMETRY A;
A = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);
GEOMETRY B;
B = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);
B = TRANSLATE(object_name = B, x_dist = 4.0);
GEOMETRY C;
C = SHELL_SCS_CYLINDER(radius = 0.5, hmin = -1.0, hmax = 1.0, sense = -1);
C = TRANSLATE(object_name = C, x_dist = 1.0, y_dist = 1.0);
GEOMETRY X;
X = A + B - C;
"""


def test_a_combination_and_a_cut_in_one_expression_cut_the_whole_combination(
    tmp_path: Path,
) -> None:
    """``A + B - C`` is one node: the cut takes the combination, not its first term.

    ESATAN reaches this form by adding to an existing cut -- its own
    documentation writes ``c = a - b; c = c + d;`` back out as ``c = a + d - b``
    -- and its STEP-TAS export of such a node is a single difference whose base
    is a compound of every added operand. So both plates are targets, and the
    cylinder is punched through the one it actually overlaps.
    """
    model, diagnostics = build(tmp_path, MIXED_COMPOSITION)

    cut = model.get_cut_group("X")
    assert isinstance(cut, GeometryGroupCutted)
    assert [target.name for target in cut.targets] == ["A", "B"]
    assert [cutter.name for cutter in cut.cutters] == ["C"]
    # Nothing is left over at the root: an operand that stayed unconsumed would
    # be attached there instead, which is how this used to fail.
    assert [child.name for child in model.children] == ["X"]

    # Two 4 x 4 plates less one radius-0.5 hole, against the closed form.
    area = float(mesh_ops.compute_areas(cut.mesh).sum())
    assert area == pytest.approx(2 * 4.0 * 4.0 - math.pi * 0.5**2, rel=1e-3)
    # The plates are given no node numbers, so they are numbered automatically.
    assert diagnostics.codes() == {"ERG_AUTO_NODE_NUMBERS"}


def test_a_mixed_expression_is_split_by_operator_not_by_position(tmp_path: Path) -> None:
    """ESATAN normalises to all-added-then-all-cut, so position carries nothing."""
    model, _ = build(
        tmp_path,
        MIXED_COMPOSITION.replace("X = A + B - C;", "X = A - C + B;"),
    )
    cut = model.get_cut_group("X")
    assert [target.name for target in cut.targets] == ["A", "B"]
    assert [cutter.name for cutter in cut.cutters] == ["C"]


def test_a_mixed_expression_whose_targets_all_went_missing_is_an_error(
    tmp_path: Path,
) -> None:
    """A cut group with no target is not a shape; the refusal has to be reported."""
    _, diagnostics = build(
        tmp_path,
        "GEOMETRY T;\nT = SHELL_SCS_TORUS(radius = 1.0);\n"
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.5, hmax = 1.0, sense = -1);\n"
        "GEOMETRY X;\nX = T - C;",
    )
    assert "ERG_NO_CUT_TARGET" in diagnostics.codes()


CHAINED_CUT = """
GEOMETRY P;
P = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);
GEOMETRY C1;
C1 = SHELL_SCS_CYLINDER(radius = 0.5, hmin = -1.0, hmax = 1.0, sense = -1);
C1 = TRANSLATE(object_name = C1, x_dist = 1.0, y_dist = 1.0);
GEOMETRY C2;
C2 = SHELL_SCS_CYLINDER(radius = 0.5, hmin = -1.0, hmax = 1.0, sense = -1);
C2 = TRANSLATE(object_name = C2, x_dist = 2.0, y_dist = 2.0);
GEOMETRY X1;
X1 = P - C1;
GEOMETRY X2;
X2 = X1 - C2;
"""


def test_a_chained_cut_nests_and_meshes(tmp_path: Path) -> None:
    """``(P - C1) - C2`` is a cut group whose target is another cut group.

    The reader always built this shape; what used to happen is that meshing it
    raised ``GeometryGroupCutted: cut targets must be GeometryItems``. Nothing
    noticed, because reading "succeeded" and no test ever called ``.mesh`` --
    the failure surfaced only when somebody opened the viewer. Core 0.20
    resolves a chain, so the assertion that matters here is the mesh.

    Two cylinders of radius 0.5 punched through a 4 x 4 plate leave
    ``16 - 2 * pi * 0.5**2``, taken against the closed form rather than against
    an uncut copy of the same model.
    """
    model, diagnostics = build(tmp_path, CHAINED_CUT)

    outer = model.get_cut_group("X2")
    assert isinstance(outer, GeometryGroupCutted)
    assert [cutter.name for cutter in outer.cutters] == ["C2"]

    # The natural nesting, not a flattened list holding both cutters.
    inner = outer.targets[0]
    assert isinstance(inner, GeometryGroupCutted)
    assert inner.name == "X1"
    assert [cutter.name for cutter in inner.cutters] == ["C1"]

    area = float(mesh_ops.compute_areas(outer.mesh).sum())
    assert area == pytest.approx(4.0 * 4.0 - 2 * math.pi * 0.5**2, rel=1e-3)
    assert "ERG_CUT_TARGET_NOT_ITEM" not in diagnostics.codes()


def test_default_cutter_sense_keeps_the_inside_or_is_reported(tmp_path: Path) -> None:
    """sense = +1 (the default) keeps what the cutter encloses.

    A core whose cut groups hold a sense keeps it; one without has no
    equivalent, and the cut is reported and skipped.
    """
    _, diagnostics = build(
        tmp_path,
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);\n"
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.5, hmax = 1.0);\n"
        "GEOMETRY X;\nX = P - C;",
    )
    expected = not hasattr(pcc.gmm, "CutSense")
    assert ("ERG_CUTTER_SENSE" in diagnostics.codes()) is expected


def test_a_skipped_primitive_does_not_take_its_siblings_with_it(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY A;\nA = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "GEOMETRY T;\nT = SHELL_SCS_TORUS(radius = 1.0);\n"
        "GEOMETRY G;\nG = A + T;",
    )
    assert "ERG_UNSUPPORTED_PRIMITIVE" in diagnostics.codes()
    group = model.get_group("G")
    assert [child.name for child in group.children] == ["A"]


def test_single_combination_stays_a_group(tmp_path: Path) -> None:
    """A one-element combination exists so it is distinguishable from an alias."""
    model, _ = build(
        tmp_path,
        "GEOMETRY A;\nA = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "GEOMETRY G;\nG = SINGLE_COMBINATION(geometry = A);",
    )
    group = model.get_group("G")
    assert isinstance(group, GeometryGroup)
    assert [child.name for child in group.children] == ["A"]


def test_box_becomes_six_faces(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY B;\nB = SHELL_SCS_BOX(xmax = 1.0, ymax = 2.0, height = 3.0);",
    )
    group = model.get_group("B")
    faces = list(group.children)
    assert len(faces) == 6
    total = sum(face.primitive.surface_area() for face in faces)
    assert total == pytest.approx(2 * (1 * 2 + 1 * 3 + 2 * 3))
    assert "ERG_BOX_DECOMPOSED" in diagnostics.codes()


def test_box_faces_point_outwards(tmp_path: Path) -> None:
    """A closed shell has its inside on surface 2, so surface 1 must face out."""
    model, _ = build(
        tmp_path, "GEOMETRY B;\nB = SHELL_SCS_BOX(xmax = 2.0, ymax = 2.0, height = 2.0);"
    )
    centre = np.array([1.0, 1.0, 1.0])
    for face in model.get_group("B").children:
        primitive = face.primitive
        outward = primitive.p1 - centre
        normal = primitive.normal_at_uv(np.array([0.5, 0.5]))
        assert float(np.dot(normal, outward)) > 0.0


def _node_centres(model: GeometryModel) -> dict[int, np.ndarray]:
    """Area-weighted centre of the triangles of each node, both sides."""
    mesh = model.mesh
    vertices = np.asarray(mesh.vertices, dtype=float)
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    face_ids = np.asarray(mesh.face_ids, dtype=np.int64)
    numbers = np.asarray(mesh.node_numbers)
    sums: dict[int, np.ndarray] = {}
    areas: dict[int, float] = {}
    for tri, face in zip(triangles, face_ids, strict=True):
        a, b, c = vertices[tri]
        area = 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))
        for side in (0, 1):
            node = int(numbers[face - face % 2 + side])
            sums[node] = sums.get(node, np.zeros(3)) + area * (a + b + c) / 3.0
            areas[node] = areas.get(node, 0.0) + area
    return {node: sums[node] / areas[node] for node in sums}


_BOX_SHELL = (
    "OPTICAL BLK;\nBLK = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];\n"
    "BULK AL;\nDEFINE_BULK (bulk = AL, density = 2700.0, sp_heat = 900.0, "
    'type = "Isotropic", cond = 150.0);\n'
)
_BOX_ATTRS = "opt1 = BLK, opt2 = BLK, bulk = AL, thick = 1.0e-3"


def test_box_faces_are_numbered_in_esatan_order(tmp_path: Path) -> None:
    # Node positions of this box (off the surface by half the thickness): faces
    # w = 1, v = 0, u = 1, v = 1, u = 0, w = 0, with u, v, w the edges to
    # point2, point3 and point4.
    model, diagnostics = build(
        tmp_path,
        _BOX_SHELL + "GEOMETRY B;\nB = SHELL_BOX(point1 = [3.0, 0.0, 0.0], "
        "point2 = [4.0, 0.0, 0.0], point3 = [3.0, 1.0, 0.0], point4 = [3.0, 0.0, 1.0], "
        f"nbase1 = 3001, nbase2 = 3101, {_BOX_ATTRS}, nodes1 = 1, nodes2 = 1, nodes3 = 1);",
    )
    esatan = {
        3001: (3.5, 0.5, 1.0),
        3002: (3.5, 0.0, 0.5),
        3003: (4.0, 0.5, 0.5),
        3004: (3.5, 1.0, 0.5),
        3005: (3.0, 0.5, 0.5),
        3006: (3.5, 0.5, 0.0),
    }
    centres = _node_centres(model)
    for node, point in esatan.items():
        assert centres[node] == pytest.approx(point, abs=1e-3), node
        assert centres[node + 100] == pytest.approx(point, abs=1e-3), node + 100
    assert "ERG_BOX_NODE_ORDER" not in diagnostics.codes()


def test_meshed_box_cells_are_numbered_in_esatan_order(tmp_path: Path) -> None:
    # A box meshed 2 x 3 x 2 with ratios 3, 2 and 1.5: on the faces v = 1, u = 0
    # and w = 0 one direction runs backwards (-u, -v, -v), the small cells
    # staying at the box origin.
    model, _ = build(
        tmp_path,
        _BOX_SHELL + "GEOMETRY BXR;\nBXR = SHELL_BOX(point1 = [2.0, 0.0, 0.0], "
        "point2 = [3.0, 0.0, 0.0], point3 = [2.0, 1.5, 0.0], point4 = [2.0, 0.0, 1.0], "
        f"nbase1 = 6001, nbase2 = 7001, {_BOX_ATTRS}, nodes1 = 2, ratio1 = 3.0, "
        "nodes2 = 3, ratio2 = 2.0, nodes3 = 2, ratio3 = 1.5);",
    )
    y = (0.107143, 0.428571, 1.07143)
    esatan = {
        6001: (2.125, y[0], 1.0),
        6002: (2.625, y[0], 1.0),
        6003: (2.125, y[1], 1.0),
        6004: (2.625, y[1], 1.0),
        6005: (2.125, y[2], 1.0),
        6006: (2.625, y[2], 1.0),
        6007: (2.125, 0.0, 0.2),
        6008: (2.625, 0.0, 0.2),
        6009: (2.125, 0.0, 0.7),
        6010: (2.625, 0.0, 0.7),
        6011: (3.0, y[0], 0.2),
        6012: (3.0, y[1], 0.2),
        6013: (3.0, y[2], 0.2),
        6014: (3.0, y[0], 0.7),
        6015: (3.0, y[1], 0.7),
        6016: (3.0, y[2], 0.7),
        6017: (2.625, 1.5, 0.2),
        6018: (2.125, 1.5, 0.2),
        6019: (2.625, 1.5, 0.7),
        6020: (2.125, 1.5, 0.7),
        6021: (2.0, y[2], 0.2),
        6022: (2.0, y[1], 0.2),
        6023: (2.0, y[0], 0.2),
        6024: (2.0, y[2], 0.7),
        6025: (2.0, y[1], 0.7),
        6026: (2.0, y[0], 0.7),
        6027: (2.125, y[2], 0.0),
        6028: (2.625, y[2], 0.0),
        6029: (2.125, y[1], 0.0),
        6030: (2.625, y[1], 0.0),
        6031: (2.125, y[0], 0.0),
        6032: (2.625, y[0], 0.0),
    }
    centres = _node_centres(model)
    for node, point in esatan.items():
        assert centres[node] == pytest.approx(point, abs=1e-3), node


_UNIT_BOX = (
    _BOX_SHELL + "GEOMETRY A;\nA = SHELL_BOX(point1 = [0.0, 0.0, 0.0], point2 = [1.0, 0.0, 0.0], "
    "point3 = [0.0, 1.0, 0.0], point4 = [0.0, 0.0, 1.0], "
    f"nbase1 = 1, nbase2 = 101, {_BOX_ATTRS});\n"
)


@pytest.mark.parametrize(
    ("face", "gone"),
    [
        # faceN is face pair (N - 1) // 2, counted over the box's faces in
        # ESATAN's order: w = 1, v = 0, u = 1, v = 1, u = 0, w = 0.
        ("A:face1", (0.5, 0.5, 1.0)),
        ("A:face2", (0.5, 0.5, 1.0)),
        ("A:face3", (0.5, 0.0, 0.5)),
        ("A:face12", (0.5, 0.5, 0.0)),
    ],
)
def test_remove_face_takes_a_box_face_out(
    tmp_path: Path, face: str, gone: tuple[float, float, float]
) -> None:
    model, diagnostics = build(tmp_path, _UNIT_BOX + f'REMOVE_FACE(face = "{face}");')
    assert len(model.get_group("A").children) == 5
    centres = list(_node_centres(model).values())
    assert len(centres) == 10
    assert not any(np.allclose(centre, gone, atol=1e-6) for centre in centres)
    assert "ERG_FACE_REMOVED" in diagnostics.codes()
    assert "ERG_FACE_EDIT" not in diagnostics.codes()


def test_remove_face_of_an_unmeshed_shell(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 1);\n"
        "GEOMETRY Q;\nQ = SHELL_SCS_RECTANGLE(xmax = 2.0, ymax = 2.0, nbase1 = 2);\n"
        "GEOMETRY M;\nM = P + Q;\n"
        'REMOVE_FACE(face = "P:face1");',
    )
    items = {g.name for g in model.children_recursive() if isinstance(g, GeometryItem)}
    assert items == {"Q"}
    assert "ERG_FACE_EDIT" not in diagnostics.codes()


def test_rotation_then_translation_places_the_object(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "R = ROTATE(object_name = R, z_ang = 90.0);\n"
        "R = TRANSLATE(object_name = R, x_dist = 1.0);",
    )
    transform = model.get_item("R").transform
    assert transform.apply(np.array([1.0, 0.0, 0.0])) == pytest.approx([1.0, 1.0, 0.0], abs=1e-12)


def test_a_later_rotation_also_rotates_an_earlier_translation(tmp_path: Path) -> None:
    """Transformations compose in the global frame, translation included."""
    model, _ = build(
        tmp_path,
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "R = TRANSLATE(object_name = R, x_dist = 1.0);\n"
        "R = ROTATE(object_name = R, z_ang = 90.0);",
    )
    transform = model.get_item("R").transform
    assert transform.translation == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)


def test_rotations_are_applied_x_then_y_then_z_about_fixed_axes(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "R = ROTATE(object_name = R, x_ang = 90.0, z_ang = 90.0);",
    )
    rotation = np.asarray(model.get_item("R").transform.rotation)
    quarter = math.pi / 2
    about_x = np.array(
        [
            [1, 0, 0],
            [0, math.cos(quarter), -math.sin(quarter)],
            [0, math.sin(quarter), math.cos(quarter)],
        ]
    )
    about_z = np.array(
        [
            [math.cos(quarter), -math.sin(quarter), 0],
            [math.sin(quarter), math.cos(quarter), 0],
            [0, 0, 1],
        ]
    )
    assert rotation == pytest.approx(about_z @ about_x, abs=1e-12)


def test_clear_discards_the_whole_accumulated_placement(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "R = ROTATE(object_name = R, z_ang = 45.0);\n"
        "R = TRANSLATE(object_name = R, x_dist = 1.0);\n"
        "R = ROTATE(object_name = R, z_ang = 0.0, clear = TRUE);",
    )
    assert model.get_item("R").transform.is_identity()


# -- materials and attributes ----------------------------------------------


def test_uninitialised_bulk_is_no_material(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        "bulk = [-10000.0, -10000.0, -10000.0]);",
    )
    assert model.get_item("R").thermal_mesh.side1_material is None


def test_define_bulk_keyword_form(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "BULK Torlon;\nDEFINE_BULK (bulk = Torlon, density = 1450.0, sp_heat = 1050.0, "
        'type = "Isotropic", cond = 0.533);\n'
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, bulk = Torlon);",
    )
    bulk = model.get_item("R").thermal_mesh.side1_material
    assert bulk is not None
    assert (bulk.density, bulk.specific_heat, bulk.conductivity) == (1450.0, 1050.0, 0.533)


def test_dual_composition_keeps_a_thickness_per_side(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        'GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, composition = "DUAL", '
        "thick1 = 0.002, thick2 = 0.003);",
    )
    mesh = model.get_item("R").thermal_mesh
    assert (mesh.side1_thick, mesh.side2_thick) == pytest.approx((0.002, 0.003))


def test_inactive_surface(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        'GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, side1 = "Inactive");',
    )
    mesh = model.get_item("R").thermal_mesh
    assert mesh.radiative_active_side is ActiveSide.SIDE2
    assert mesh.conductive_active_side is ActiveSide.SIDE2


def test_thm_active_surface_only_conducts(tmp_path: Path) -> None:
    # "THM_ACTIVE" is a surface that only conducts.
    model, diagnostics = build(
        tmp_path,
        'GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, side2 = "THM_ACTIVE");',
    )
    mesh = model.get_item("R").thermal_mesh
    assert mesh.radiative_active_side is ActiveSide.SIDE1
    assert mesh.conductive_active_side is ActiveSide.BOTH
    assert "ERG_UNKNOWN_ACTIVITY" not in diagnostics.codes()


def test_colour_resolves_through_the_shared_palette(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        'GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, colour1 = "DARK_GREY");',
    )
    expected = pcc.gmm.Color.get_rgb_from_color_palette("DARK_GREY")
    assert list(model.get_item("R").thermal_mesh.side1_color.rgb) == list(expected)


def test_dotted_override_applies_after_construction(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 10);\n"
        "R.NBASE1 = 500;",
    )
    assert model.get_item("R").thermal_mesh.node1_start == 500


def test_recursive_override_reaches_a_whole_subtree(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        _PAINT + "GEOMETRY A;\nA = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "GEOMETRY B;\nB = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "GEOMETRY G;\nG = A + B;\n"
        "SET_ATTRIBUTE_RECURSIVE(geometry = G, opt1 = Paint, opt2 = Paint);",
    )
    for name in ("A", "B"):
        optical = model.get_item(name).thermal_mesh.side1_optical
        assert optical is not None
        assert optical.name == "Paint"


def test_shell_surfaces_selects_which_sides_an_override_touches(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        _PAINT + "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "DEFINE_GEOMETRY_ATTRIBUTES(geometry = R, shell_surfaces = {1}, opt1 = Paint, "
        "opt2 = Paint);",
    )
    mesh = model.get_item("R").thermal_mesh
    assert mesh.side1_optical is not None
    assert mesh.side2_optical is None


def test_define_geometry_attributes_spells_its_attributes_without_a_side(
    tmp_path: Path,
) -> None:
    # The selected sides take LOW (alpha 0.3, eps 0.05), the
    # others stay black; P4's side 2 becomes inactive and red.
    plates = "".join(
        f"GEOMETRY {name};\n{name} = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        "opt1 = BLK, opt2 = BLK);\n"
        for name in ("P1", "P2", "P3", "P4")
    )
    model, _ = build(
        tmp_path,
        "OPTICAL BLK;\nDEFINE_OPTICAL (optical = BLK, ir_emiss = 1.0, solar_absorb = 1.0);\n"
        "OPTICAL LOW;\nDEFINE_OPTICAL (optical = LOW, ir_emiss = 0.05, solar_absorb = 0.3);\n"
        + plates
        + "GEOMETRY G1;\nG1 = P1 + P2;\n"
        "DEFINE_GEOMETRY_ATTRIBUTES(geometry = G1, shell_surfaces = {1}, optical = LOW);\n"
        "DEFINE_GEOMETRY_ATTRIBUTES(geometry = P3, shell_surfaces = {2}, optical = LOW);\n"
        "DEFINE_GEOMETRY_ATTRIBUTES(geometry = P4, shell_surfaces = {2}, "
        'activity = "Inactive", colour = "RED");',
    )

    def optical(name: str, side: int) -> str:
        material = getattr(model.get_item(name).thermal_mesh, f"side{side}_optical")
        return material.name

    assert [optical("P1", 1), optical("P1", 2)] == ["LOW", "BLK"]
    assert [optical("P2", 1), optical("P2", 2)] == ["LOW", "BLK"]
    assert [optical("P3", 1), optical("P3", 2)] == ["BLK", "LOW"]
    mesh = model.get_item("P4").thermal_mesh
    assert mesh.is_side_active(1)
    assert not mesh.is_side_active(2)
    assert list(mesh.side2_color.rgb) == list(pcc.gmm.Color.get_rgb_from_color_palette("RED"))


def test_define_geometry_attributes_spells_the_mesh_its_own_way(tmp_path: Path) -> None:
    """It writes ``mesh_type1`` / ``mesh_positions1`` where a shell writes ``meshType1``."""
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 1);\n"
        "REAL cuts[2] = {0.25, 0.5};\n"
        'DEFINE_GEOMETRY_ATTRIBUTES(geometry = P, mesh_type1 = "positions", '
        "mesh_positions1 = cuts);",
    )
    assert list(model.get_item("P").thermal_mesh.dir1_mesh) == pytest.approx([0, 0.25, 0.5, 1])
    assert not diagnostics.codes()


def test_define_geometry_attributes_with_a_face_selection_is_skipped(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "OPTICAL LOW;\nDEFINE_OPTICAL (optical = LOW, ir_emiss = 0.05, solar_absorb = 0.3);\n"
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nodes1 = 2);\n"
        'DEFINE_GEOMETRY_ATTRIBUTES(geometry = R, faces = {"R:face1"}, optical = LOW);',
    )
    assert model.get_item("R").thermal_mesh.side1_optical is None
    assert "ERG_ATTRIBUTE_SELECTION" in diagnostics.codes()


def test_expressions_and_variables_are_evaluated(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "REAL side = 2.0;\nGEOMETRY R;\n"
        "R = SHELL_SCS_RECTANGLE(xmax = side * 3.0, ymax = SQRT(4.0));",
    )
    assert model.get_item("R").primitive.surface_area() == pytest.approx(12.0)


def test_named_points_are_resolved(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "POINT P1;\nP1 = [0.0, 0.0, 0.0];\nPOINT P2;\nP2 = [2.0, 0.0, 0.0];\n"
        "GEOMETRY T;\nT = SHELL_TRIANGLE(point1 = P1, point2 = P2, point3 = [0.0, 3.0, 0.0]);",
    )
    assert model.get_item("T").primitive.surface_area() == pytest.approx(3.0)


# -- diagnostics -----------------------------------------------------------


def test_inconsistent_optical_row_is_reported(tmp_path: Path) -> None:
    """Diffuse reflectivity is derived, so a stated value that disagrees is a defect."""
    _, diagnostics = build(
        tmp_path,
        "OPTICAL Bad;\nBad = [0.7, 0.9, 0.0, 0.95, 0.05, 0.0, 0.0, 0.0];",
    )
    assert "ERG_OPTICAL_INCONSISTENT" in diagnostics.codes()


def test_specular_optical_rows_are_consistent(tmp_path: Path) -> None:
    # emissivity + diffuse + transmissivity + specular = 1 in each band.
    model, diagnostics = build(
        tmp_path,
        "OPTICAL Mirror;\nMirror = [0.05, 0.0, 0.0, 0.1, 0.0, 0.0, 0.95, 0.9];\n"
        "OPTICAL Window;\nWindow = [0.8, 0.0, 0.0, 0.1, 0.1, 0.5, 0.2, 0.3];\n"
        "GEOMETRY M;\n"
        "M = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, opt1 = Mirror, opt2 = Window);",
    )
    assert "ERG_OPTICAL_INCONSISTENT" not in diagnostics.codes()
    mesh = model.get_item("M").thermal_mesh
    assert mesh.side1_optical.th_optical_properties == pytest.approx(
        [0.05, 0.95, 0.0, 0.1, 0.9, 0.0]
    )
    assert mesh.side2_optical.th_optical_properties == pytest.approx([0.8, 0.2, 0.0, 0.1, 0.3, 0.5])


def test_specular_optical_row_inconsistent_with_its_specular_part(tmp_path: Path) -> None:
    _, diagnostics = build(
        tmp_path, "OPTICAL Bad;\nBad = [0.05, 0.5, 0.0, 0.1, 0.0, 0.0, 0.95, 0.9];"
    )
    assert "ERG_OPTICAL_INCONSISTENT" in diagnostics.codes()


def test_rows_of_an_environment_not_selected_are_noted(tmp_path: Path) -> None:
    _, diagnostics = build(
        tmp_path,
        "OPTICAL Paint;\nPaint = [0.7, 0.3, 0.0, 0.95, 0.05, 0.0, 0.0, 0.0];\n"
        "Paint [EOL] = [0.5, 0.5, 0.0, 0.6, 0.4, 0.0, 0.0, 0.0];",
    )
    (note,) = [d for d in diagnostics if d.code == "ERG_PROPERTY_ENVIRONMENT"]
    assert note.severity.value == "info"
    assert "Paint[EOL]" in note.message


def test_strict_mode_raises_on_the_first_serious_diagnostic(tmp_path: Path) -> None:
    with pytest.raises(EsatanParseError):
        build(tmp_path, "GEOMETRY T;\nT = SHELL_SCS_TORUS(radius = 1.0);", strict=True)


def test_diagnostics_are_summarised_by_code(tmp_path: Path) -> None:
    _, diagnostics = build(
        tmp_path,
        'GEOMETRY A;\nA = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, label1 = "one");\n'
        'GEOMETRY B;\nB = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, label1 = "two");',
    )
    # One warning per file, counting the surfaces.
    assert diagnostics.counts()["ERG_DROPPED_LABEL"] == 1
    (label,) = [d for d in diagnostics.items if d.code == "ERG_DROPPED_LABEL"]
    assert label.message.startswith("2 surface(s)")
    assert "ERG_DROPPED_LABEL" in diagnostics.summary()


def test_a_callback_receives_every_diagnostic(tmp_path: Path) -> None:
    seen: list[str] = []
    path = tmp_path / "model.erg"
    path.write_text(
        "BEGIN_MODEL M\nGEOMETRY T;\nT = SHELL_SCS_TORUS(radius = 1.0);\nEND_MODEL\n",
        encoding="utf-8",
    )
    model = GeometryModel("M")
    model.io.read_esatan_erg(path, on_diagnostic=lambda d: seen.append(d.code))
    assert "ERG_UNSUPPORTED_PRIMITIVE" in seen


def test_reading_into_a_thermal_model_populates_its_geometry(tmp_path: Path) -> None:
    path = tmp_path / "model.erg"
    path.write_text(
        "BEGIN_MODEL M\nGEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\nEND_MODEL\n",
        encoding="utf-8",
    )
    thermal_model = ThermalModel("M")
    thermal_model.gmm.io.read_esatan_erg(path)
    assert isinstance(thermal_model.gmm.get_item("R"), GeometryItem)


def test_a_stray_comment_terminator_is_reported_and_skipped(tmp_path: Path) -> None:
    # A '*/' that closes no comment is reported, and the read goes on.
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY P;\nP = SHELL_SCS_DISC(rmax = 1.0);\n/* a note */ */\n"
        "GEOMETRY Q;\nQ = SHELL_SCS_DISC(rmax = 2.0);",
    )
    assert isinstance(model.get_item("P"), GeometryItem)
    assert isinstance(model.get_item("Q"), GeometryItem)
    stray = [d for d in diagnostics if d.code == "ERG_STRAY_COMMENT_END"]
    assert [d.line for d in stray] == [4]


def test_a_stray_comment_terminator_in_an_included_file(tmp_path: Path) -> None:
    (tmp_path / "part.erg").write_text(
        "/* a note */ */\nGEOMETRY Q;\nQ = SHELL_SCS_DISC(rmax = 2.0);\n", encoding="utf-8"
    )
    model, diagnostics = build(
        tmp_path, 'INCLUDE "part.erg"\nGEOMETRY P;\nP = SHELL_SCS_DISC(rmax = 1.0);'
    )
    assert isinstance(model.get_item("P"), GeometryItem)
    assert isinstance(model.get_item("Q"), GeometryItem)
    assert diagnostics.counts().get("ERG_STRAY_COMMENT_END") == 1


def test_a_stray_comment_terminator_raises_when_strict(tmp_path: Path) -> None:
    with pytest.raises(EsatanParseError, match="closes no comment"):
        build(tmp_path, "GEOMETRY P;\nP = SHELL_SCS_DISC(rmax = 1.0); */", strict=True)


def test_comment_terminators_inside_comments_and_strings_are_kept() -> None:
    text = 'A /* x */ B "a*/b" /* c\n*/ D */ E'
    blanked, lines = _blank_stray_comment_ends(text)
    assert blanked == 'A /* x */ B "a*/b" /* c\n*/ D    E'
    assert lines == [2]


def test_the_reader_package_can_be_imported_first() -> None:
    """Importing the reader before pycanha.gmm must not deadlock the imports.

    The model class pulls the reader in through its own io accessor, so the two
    packages reference each other; a fresh interpreter that reaches the reader
    first is what exposes a badly ordered import.
    """
    result = subprocess.run(
        [sys.executable, "-c", "import pycanha.io.esatan.geometry as g; print(g.read_erg_into)"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _plates(*names: str) -> str:
    return "".join(
        f"GEOMETRY {n};\n{n} = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n" for n in names
    )


def _built_items(model: GeometryModel) -> set[str]:
    return {g.name for g in model.children_recursive() if isinstance(g, GeometryItem)}


def test_delete_geometry(tmp_path: Path) -> None:
    # Nodes for P1, P3, P7 and P9 only: P2 leaves with its
    # definition, H's parts move out of the model geometry (recursive = FALSE),
    # and P8 keeps its name but loses its definition (unassign = TRUE).
    model, diagnostics = build(
        tmp_path,
        _plates("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9")
        + "GEOMETRY G;\nG = P1 + P2 + P3;\nGEOMETRY H;\nH = P4 + P5 + P6;\n"
        "GEOMETRY J;\nJ = P7 + P8 + P9;\nGEOMETRY M;\nM = G + H + J;\n"
        "DELETE_GEOMETRY(geometry = P2);\n"
        "DELETE_GEOMETRY(geometry = H, recursive = FALSE);\n"
        "DELETE_GEOMETRY(geometry = P8, unassign = TRUE);",
    )
    assert _built_items(model) == {"P1", "P3", "P7", "P9"}
    assert "ERG_UNHANDLED_STATEMENT" not in diagnostics.codes()


def test_released_parts_can_be_used_again(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        _plates("P4", "P5", "P6") + "GEOMETRY H;\nH = P4 + P5 + P6;\n"
        "DELETE_GEOMETRY(geometry = H, recursive = FALSE);\n"
        "GEOMETRY K;\nK = P4 + P5;\nGEOMETRY M;\nM = K;",
    )
    assert _built_items(model) == {"P4", "P5"}
    assert "ERG_REUSED_GEOMETRY" not in diagnostics.codes()


def test_delete_shell_and_a_missing_target(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        _plates("P1", "P2", "P3") + "GEOMETRY M;\nM = P1 + P2 + P3;\nDELETE_SHELL(shell = P1);\n"
        "DELETE_GEOMETRY(geometry = NOWHERE);",
    )
    assert _built_items(model) == {"P2", "P3"}
    assert "ERG_DELETE_TARGET" in diagnostics.codes()


def _plate(name: str, x0: float, x1: float, y1: float, nbase: int) -> str:
    return (
        f"GEOMETRY {name};\n{name} = SHELL_RECTANGLE(point1 = [{x0}, 0.0, 0.0], "
        f"point2 = [{x1}, 0.0, 0.0], point4 = [{x0}, {y1}, 0.0], nbase1 = {nbase});\n"
    )


def test_a_member_assigned_again_is_replaced_in_its_group(tmp_path: Path) -> None:
    # Groups hold their members by name: after P1 is assigned again, G holds
    # the new P1, placed by G's transformations: node 1001 (area 0.8) at
    # (0.5, 0.0, 1.4).
    model, diagnostics = build(
        tmp_path,
        _plate("P1", 0.0, 0.5, 0.5, 1001)
        + _plate("P2", 2.0, 2.5, 0.5, 2001)
        + "GEOMETRY G;\nG = P1 + P2;\nG = ROTATE(object_name = G, x_ang = 90.0, clear = TRUE);\n"
        "G = TRANSLATE(object_name = G, z_dist = 1.0);\n"
        + _plate("P1", 0.0, 1.0, 0.8, 1001).replace("GEOMETRY P1;\n", ""),
    )
    members = {child.name: child for child in model.get_group("G").children}
    assert members["P1"].primitive.surface_area() == pytest.approx(0.8)

    mesh = model.mesh
    vertices = np.asarray(mesh.vertices, dtype=float)
    numbers = np.asarray(mesh.node_numbers)
    face_ids = np.asarray(mesh.face_ids, dtype=np.int64)
    corners = [
        vertices[tri]
        for tri, face in zip(np.asarray(mesh.triangles), face_ids, strict=True)
        if numbers[face - face % 2] == 1001
    ]
    assert np.mean(np.concatenate(corners), axis=0) == pytest.approx([0.5, 0.0, 1.4], abs=1e-6)
    assert "ERG_MEMBER_REDEFINED" in diagnostics.codes()


def test_a_shell_assigned_again_before_joining_a_group(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        _plate("P1", 0.0, 0.5, 0.5, 1)
        + _plate("P1", 0.0, 1.0, 0.8, 1).replace("GEOMETRY P1;\n", "")
        + _plate("P2", 2.0, 2.5, 0.5, 2)
        + "GEOMETRY G;\nG = P1 + P2;",
    )
    members = {child.name: child for child in model.get_group("G").children}
    assert members["P1"].primitive.surface_area() == pytest.approx(0.8)
    assert "ERG_MEMBER_REDEFINED" not in diagnostics.codes()


def test_a_group_given_a_second_sum_holds_the_last_one(tmp_path: Path) -> None:
    """A name holds its last definition; what only the first sum held is in no group."""
    model, diagnostics = build(
        tmp_path,
        _plates("P1", "P2", "P3", "P4")
        + "GEOMETRY G;\nG = P1 + P2;\nG = P2 + P3;\nGEOMETRY M;\nM = G + P4;",
    )
    assert _built_items(model) == {"P2", "P3", "P4"}
    assert {child.name for child in model.get_group("G").children} == {"P2", "P3"}
    assert "ERG_REUSED_GEOMETRY" not in diagnostics.codes()
    assert "ERG_GROUP_REDEFINED" in diagnostics.codes()


def test_a_member_a_second_sum_gave_back_can_join_another(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        _plates("P1", "P2", "P3")
        + "GEOMETRY G;\nG = P1 + P2;\nG = P2 + P3;\nGEOMETRY M;\nM = G + P1;",
    )
    assert _built_items(model) == {"P1", "P2", "P3"}
    assert "ERG_REUSED_GEOMETRY" not in diagnostics.codes()


def test_a_sum_that_names_its_own_group_adds_to_it_once(tmp_path: Path) -> None:
    """``G = G + S`` extends G; S assigned again stays one member, as in a loop."""
    model, diagnostics = build(
        tmp_path,
        _plates("P1", "P2", "S")
        + "GEOMETRY G;\nG = P1 + P2;\nG = G + S;\n"
        + _plate("S", 3.0, 3.5, 0.5, 30).replace("GEOMETRY S;\n", "")
        + "G = G + S;\nGEOMETRY M;\nM = G;",
    )
    assert [child.name for child in model.get_group("G").children] == ["P1", "P2", "S"]
    assert model.get_item("S").thermal_mesh.node1_start == 30
    assert not {"ERG_REUSED_GEOMETRY", "ERG_SELF_SUM"} & diagnostics.codes()


def test_an_operand_added_to_a_cut_is_cut_too(tmp_path: Path) -> None:
    """``X = A - K; X = X + D`` is ``X = A + D - K``: one cut with both targets."""
    model, diagnostics = build(
        tmp_path,
        _plates("A", "D")
        + "GEOMETRY K;\nK = SHELL_BOX(point1 = [0.0, 0.0, -0.5], point2 = [0.5, 0.0, -0.5], "
        "point3 = [0.0, 1.0, -0.5], point4 = [0.0, 0.0, 0.5], sense = -1);\n"
        "GEOMETRY X;\nX = A - K;\nX = X + D;\nGEOMETRY M;\nM = X;",
    )
    cut = next(g for g in model.children_recursive() if g.name == "X")
    assert isinstance(cut, GeometryGroupCutted)
    assert [target.name for target in cut.targets] == ["A", "D"]
    assert len(cut.cutters) == 1
    assert "ERG_SELF_SUM" not in diagnostics.codes()


def test_an_operand_added_to_a_moved_group_is_moved_with_it(tmp_path: Path) -> None:
    """``G`` holds A, is moved, then ``G = G + D``: D joins G where G stands."""
    model, diagnostics = build(
        tmp_path,
        _plates("A", "D")
        + "GEOMETRY G;\nG = SINGLE_COMBINATION(geometry = A);\n"
        + "G = TRANSLATE(object_name = G, z_dist = 2.0);\nG = G + D;\nGEOMETRY M;\nM = G;",
    )
    group = model.get_group("G")
    assert [child.name for child in group.children] == ["A", "D"]
    assert list(np.asarray(group.transform.translation)) == pytest.approx([0.0, 0.0, 2.0])
    assert not diagnostics.codes() - {"ERG_AUTO_NODE_NUMBERS"}


def test_adding_to_a_name_that_holds_a_single_shell_is_refused(tmp_path: Path) -> None:
    """A sum can only be extended; a name holding one shell has no sum to extend."""
    model, diagnostics = build(
        tmp_path,
        _plates("T", "S") + "GEOMETRY ALL;\nALL = T;\nALL = ALL + S;\nGEOMETRY M;\nM = ALL;",
    )
    assert _built_items(model) == {"T"}
    assert "ERG_SELF_SUM" in diagnostics.codes()


def test_renamed_objects_are_moved_by_their_new_name(tmp_path: Path) -> None:
    # Nodes 1001, 2001 and 3001 where asserted below, on items labelled
    # PANEL_A, P2 and PANEL_C.
    def plate(name: str, x0: float, nbase: int) -> str:
        return (
            f"GEOMETRY {name};\n{name} = SHELL_RECTANGLE(point1 = [{x0}, 0.0, 0.0], "
            f"point2 = [{x0 + 0.5}, 0.0, 0.0], point4 = [{x0}, 0.5, 0.0], nbase1 = {nbase});\n"
        )

    (tmp_path / "part.gmm").write_text(
        plate("P1", 0.0, 1001) + plate("P2", 2.0, 2001) + "GEOMETRY GP;\nGP = P1 + P2;\n",
        encoding="utf-8",
    )
    model, diagnostics = build(
        tmp_path,
        'INCLUDE "part.gmm"\n'
        'RENAME(old_name = "P1", new_name = "PANEL_A");\n'
        'RENAME(old_name = "GP", new_name = "GROUP_B");\n'
        "PANEL_A = TRANSLATE(object_name = PANEL_A, x_dist = 0.25);\n"
        "GROUP_B = ROTATE(object_name = GROUP_B, x_ang = 90.0);\n"
        "GROUP_B = TRANSLATE(object_name = GROUP_B, z_dist = 1.0);\n"
        + plate("P3", 4.0, 3001)
        + 'RENAME(old_name = "P3", new_name = "PANEL_C");\n'
        "GEOMETRY M;\nM = GROUP_B + PANEL_C;",
    )
    items = {g.name for g in model.children_recursive() if isinstance(g, GeometryItem)}
    assert items == {"PANEL_A", "P2", "PANEL_C"}
    assert "ERG_TRANSFORM_TARGET" not in diagnostics.codes()

    mesh = model.mesh
    vertices = np.asarray(mesh.vertices, dtype=float)
    numbers = np.asarray(mesh.node_numbers)
    face_ids = np.asarray(mesh.face_ids, dtype=np.int64)
    triangles = np.asarray(mesh.triangles)
    for node, expected in {
        1001: (0.5, 0.0, 1.25),
        2001: (2.25, 0.0, 1.25),
        3001: (4.25, 0.25, 0.0),
    }.items():
        corners = [
            vertices[tri]
            for tri, face in zip(triangles, face_ids, strict=True)
            if numbers[face - face % 2] == node
        ]
        assert np.mean(np.concatenate(corners), axis=0) == pytest.approx(expected, abs=1e-6), node


def test_bulks_filled_by_assignments(tmp_path: Path) -> None:
    # Expected k / Cp / Dens of these bulks.
    plates = "".join(
        f"GEOMETRY P{k};\nP{k} = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, bulk = B{k}, "
        "thick = 0.002);\n"
        for k in (1, 2, 3)
    )
    model, diagnostics = build(
        tmp_path,
        'BULK AL;\nDEFINE_BULK (bulk = AL, density = 2700.0, sp_heat = 900.0, type = "Isotropic", '
        "cond = 150.0);\n"
        'BULK CU;\nDEFINE_BULK (bulk = CU, density = 8960.0, sp_heat = 385.0, type = "Isotropic", '
        "cond = 400.0);\n"
        "BULK B1;\nB1 = AL;\nB1.COND = 2.0 * AL.COND;\n"
        "BULK B2;\nB2 = AL;\nB2.DENSITY = (AL.DENSITY * 1.0e-3 + CU.DENSITY * 2.0e-3) / 3.0e-3;\n"
        "B2.SP_HEAT = 500.0;\nB2.COND = CU.COND / 4.0;\n"
        "BULK B3 = [1000.0, 1000.0, 1.0];\nB3.COND = 5.0;\n"
        + plates
        + "GEOMETRY M;\nM = P1 + P2 + P3;",
    )
    assert "ERG_UNKNOWN_BULK" not in diagnostics.codes()
    assert "ERG_UNRESOLVED_VALUE" not in diagnostics.codes()
    expected = {
        "P1": (2700.0, 900.0, 300.0),
        "P2": (6873.3333, 500.0, 100.0),
        "P3": (1000.0, 1000.0, 5.0),
    }
    for plate, triple in expected.items():
        bulk = model.get_item(plate).thermal_mesh.side1_material
        assert bulk is not None, plate
        assert (bulk.density, bulk.specific_heat, bulk.conductivity) == pytest.approx(
            triple, rel=1e-6
        ), plate


def test_a_bulk_field_set_after_its_shell_reaches_the_shell(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "BULK B = [1000.0, 1000.0, 1.0];\n"
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, bulk = B, thick = 0.002);\n"
        "B.COND = 5.0;",
    )
    bulk = model.get_item("P").thermal_mesh.side1_material
    assert bulk is not None
    assert bulk.conductivity == pytest.approx(5.0)


# -- members of a cut group, and edits that combine --------------------------

_CUT_OF_TWO = (
    "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0, nbase1 = 100);\n"
    "GEOMETRY Q;\nQ = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 200);\n"
    "Q = TRANSLATE(object_name = Q, x_dist = 6.0);\n"
    "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.5, hmin = -1.0, hmax = 1.0, sense = -1);\n"
    "GEOMETRY X;\nX = P + Q - C;\n"
)


def _item_names(model: GeometryModel) -> set[str]:
    return {g.name for g in model.children_recursive() if isinstance(g, GeometryItem)}


# X cuts a quarter of C's disc (radius 0.5, centred on P's corner) out of P, and
# Q lies clear of C: 16 - pi / 16 + 1.
_P_CUT = 16.0 - math.pi / 16.0


def test_a_part_of_a_cut_group_is_deleted(tmp_path: Path) -> None:
    # The cut group that loses Q is built again, and the group holding it
    # holds the new one.
    model, diagnostics = build(
        tmp_path,
        _CUT_OF_TWO + "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0);\n"
        "R = TRANSLATE(object_name = R, y_dist = 10.0);\n"
        "GEOMETRY M;\nM = X + R;\nDELETE_GEOMETRY(geometry = Q);",
    )
    assert _item_names(model) == {"P", "C", "R"}
    assert [target.name for target in model.get_cut_group("X").targets] == ["P"]
    assert _cut_area(model) == pytest.approx(_P_CUT, rel=1e-4)
    assert "ERG_DELETE_REFUSED" not in diagnostics.codes()


def test_the_cutter_of_a_cut_group_is_deleted(tmp_path: Path) -> None:
    model, _ = build(tmp_path, _CUT_OF_TWO + "DELETE_GEOMETRY(geometry = C);")
    assert _item_names(model) == {"P", "Q"}
    assert _cut_area(model) == pytest.approx(17.0, rel=1e-4)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (
            _plates("P1", "P2") + "GEOMETRY M;\nM = P1 + P2;\nDELETE_GEOMETRY(geometry = P1);",
            "one of the last two parts of 'M'",
        ),
        (
            _CUT_OF_TWO + "DELETE_GEOMETRY(geometry = Q);\nDELETE_GEOMETRY(geometry = C);",
            "one of the last two parts of 'X'",
        ),
        (
            _CUT_OF_TWO.replace("X = P + Q - C", "X = P - C - Q").replace(
                "SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 200)",
                "SHELL_SCS_SPHERE(radius = 0.5, sense = -1)",
            )
            + "DELETE_GEOMETRY(geometry = P);",
            "the only part 'X' cuts",
        ),
    ],
    ids=["combination", "cut", "last cut part"],
)
def test_a_deletion_leaves_what_a_combination_or_a_cut_needs(
    tmp_path: Path, body: str, reason: str
) -> None:
    model, diagnostics = build(tmp_path, body)
    (refused,) = [d for d in diagnostics if d.code == "ERG_DELETE_REFUSED"]
    assert reason in refused.message
    assert len(_item_names(model)) >= 2


def test_a_face_of_a_cut_group_part_is_removed(tmp_path: Path) -> None:
    model, diagnostics = build(tmp_path, _CUT_OF_TWO + 'REMOVE_FACE(face = "Q:face1");')
    assert _item_names(model) == {"P", "C"}
    assert _cut_area(model) == pytest.approx(_P_CUT, rel=1e-4)
    assert "ERG_FACE_REMOVED" in diagnostics.codes()


def test_a_cut_group_part_assigned_again_is_cut_in_its_new_form(tmp_path: Path) -> None:
    # The new Q, 2 x 2 on the origin, loses the same quarter disc as P.
    model, diagnostics = build(
        tmp_path, _CUT_OF_TWO + "Q = SHELL_SCS_RECTANGLE(xmax = 2.0, ymax = 2.0, nbase1 = 300);"
    )
    assert _cut_area(model) == pytest.approx(_P_CUT + 4.0 - math.pi / 16.0, rel=1e-4)
    (redefined,) = [d for d in diagnostics if d.code == "ERG_MEMBER_REDEFINED"]
    assert "now holds the new definition" in redefined.message


@pytest.mark.parametrize(
    ("cutter", "area", "kept"),
    [
        # A larger cylinder takes a larger quarter disc.
        (
            "SHELL_SCS_CYLINDER(radius = 1.0, hmin = -1.0, hmax = 1.0, sense = -1)",
            17.0 - math.pi / 4.0,
            False,
        ),
        # A plate cannot take a closed cutter's place: the cut keeps the cylinder.
        ("SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0)", _P_CUT + 1.0, True),
    ],
    ids=["cylinder", "plate"],
)
def test_a_cutter_assigned_again(tmp_path: Path, cutter: str, area: float, kept: bool) -> None:
    model, diagnostics = build(tmp_path, _CUT_OF_TWO + f"C = {cutter};")
    assert _cut_area(model) == pytest.approx(area, rel=1e-4)
    (redefined,) = [d for d in diagnostics if d.code == "ERG_MEMBER_REDEFINED"]
    assert ("keeps the earlier definition" in redefined.message) is kept


def test_a_renamed_cut_group_part_takes_its_new_name(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        _CUT_OF_TWO
        + 'RENAME(old_name = "Q", new_name = "QQ");\n'
        + "QQ = TRANSLATE(object_name = QQ, y_dist = 5.0);",
    )
    assert _item_names(model) == {"P", "QQ", "C"}
    assert np.asarray(model.get_item("QQ").transform.translation) == pytest.approx([6.0, 5.0, 0.0])
    assert "ERG_RENAME_KEEPS_NAME" not in diagnostics.codes()


def test_a_renamed_cut_group_takes_its_new_name(tmp_path: Path) -> None:
    model, _ = build(tmp_path, _CUT_OF_TWO + 'RENAME(old_name = "X", new_name = "Y");')
    assert model.get_cut_group("X") is None
    assert _cut_area(model, "Y") == pytest.approx(_P_CUT + 1.0, rel=1e-4)


def test_a_renamed_cut_target_group_keeps_its_items(tmp_path: Path) -> None:
    # Renaming the group a cut holds must not empty it.
    model, _ = build(
        tmp_path,
        _plate("P1", 0.0, 0.5, 0.5, 1)
        + _plate("P2", 2.0, 2.5, 0.5, 2)
        + "GEOMETRY G;\nG = P1 + P2;\n"
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.1, hmin = -1.0, hmax = 1.0, sense = -1);\n"
        "C = TRANSLATE(object_name = C, x_dist = 5.0);\n"
        "GEOMETRY X;\nX = G - C;\n"
        'RENAME(old_name = "G", new_name = "GG");',
    )
    assert {"P1", "P2"} <= _item_names(model)


def test_a_released_part_stays_out_after_a_rename(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        _plate("P1", 0.0, 0.5, 0.5, 1)
        + _plate("P2", 2.0, 2.5, 0.5, 2)
        + "GEOMETRY G;\nG = P1 + P2;\nDELETE_GEOMETRY(geometry = G, recursive = FALSE);\n"
        'RENAME(old_name = "P1", new_name = "R1");',
    )
    assert _item_names(model) == set()


def test_a_bulk_field_set_by_its_new_name(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "BULK AL = [2700.0, 900.0, 200.0];\n"
        'RENAME(old_name = "AL", new_name = "AL2");\nAL2.COND = 100.0;\n'
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, bulk = AL2, thick = 0.002);",
    )
    bulk = model.get_item("P").thermal_mesh.side1_material
    assert bulk is not None
    assert (bulk.density, bulk.specific_heat, bulk.conductivity) == pytest.approx(
        (2700.0, 900.0, 100.0)
    )


# -- flat cutters --------------------------------------------------------------

_PLATE_1M = (
    "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nodes1 = 4, nodes2 = 4, "
    "nbase = 1);\n"
)

# The plane x = 0.6, with surface 1 facing +x: point1 -> point2 runs along y and
# point1 -> point4 along z, and y x z = x.  Far smaller than the plate.
_WALL = (
    "GEOMETRY K;\nK = SHELL_RECTANGLE(point1 = [0.6, 0.4, -0.1], point2 = [0.6, 0.5, -0.1], "
    "point4 = [0.6, 0.4, 0.1]{sense});\n"
)


def _cut_area(model: GeometryModel, name: str = "X") -> float:
    return float(mesh_ops.compute_areas(model.get_cut_group(name).mesh).sum())


@pytest.mark.parametrize(
    ("sense", "left"), [("", 0.6), (", sense = 1", 0.6), (", sense = -1", 0.4)]
)
def test_a_flat_cutter_cuts_away_one_side_of_its_plane(
    tmp_path: Path, sense: str, left: float
) -> None:
    # sense = 1 (the default) takes away the side its surface 1 faces, -1 the other.
    model, diagnostics = build(
        tmp_path, _PLATE_1M + _WALL.format(sense=sense) + "GEOMETRY X;\nX = P - K;"
    )
    assert _cut_area(model) == pytest.approx(left)
    assert not {"ERG_CUTTER_SENSE", "ERG_CUTTER_NOT_SOLID"} & diagnostics.codes()


def test_a_flat_cutter_is_moved_with_its_plane(tmp_path: Path) -> None:
    # A small disc in z = 0, its surface 1 facing +z; turned to face +x and moved
    # to x = 0.25, well away from the plate along y: it cuts as the plane x = 0.25.
    model, _ = build(
        tmp_path,
        _PLATE_1M + "GEOMETRY K;\nK = SHELL_SCS_DISC(rmax = 0.1);\n"
        "K = ROTATE(object_name = K, y_ang = 90.0);\n"
        "K = TRANSLATE(object_name = K, x_dist = 0.25, y_dist = 5.0);\n"
        "GEOMETRY X;\nX = P - K;",
    )
    assert _cut_area(model) == pytest.approx(0.25)


def test_a_flat_cutter_is_a_tool_not_a_surface(tmp_path: Path) -> None:
    model, _ = build(tmp_path, _PLATE_1M + _WALL.format(sense="") + "GEOMETRY X;\nX = P - K;")
    # The shell itself is nowhere in the model; the cut holds the half-space.
    assert "K" not in _built_items(model)
    (cutter,) = model.get_cut_group("X").cutters
    assert cutter.name == "K_half_space"


# A half-space at height 0 is the plane z = 0; turned about y it is x = 0, with
# its default sense taking away x > 0, and moved it is x = 0.6.
_HALF_SPACE = (
    "GEOMETRY K;\nK = SHELL_HALF_SPACE({sense});\n"
    "K = ROTATE(object_name = K, y_ang = 90.0);\n"
    "K = TRANSLATE(object_name = K, x_dist = 0.6);\n"
)


@pytest.mark.parametrize(("sense", "left"), [("", 0.6), ("sense = 1", 0.6), ("sense = -1", 0.4)])
def test_a_half_space_cuts_away_one_side_of_its_plane(
    tmp_path: Path, sense: str, left: float
) -> None:
    model, diagnostics = build(
        tmp_path, _PLATE_1M + _HALF_SPACE.format(sense=sense) + "GEOMETRY X;\nX = P - K;"
    )
    assert _cut_area(model) == pytest.approx(left)
    assert not diagnostics.codes()
    assert "K" not in _built_items(model)


def test_a_half_space_cuts_every_target_it_is_taken_from(tmp_path: Path) -> None:
    # It only ever cuts, so using it twice takes nothing from the first cut.
    model, diagnostics = build(
        tmp_path,
        _PLATE_1M
        + "GEOMETRY Q;\nQ = SHELL_SCS_RECTANGLE(xmax = 1.0, ymin = 2.0, ymax = 3.0, nbase = 101);\n"
        + _HALF_SPACE.format(sense="")
        + "GEOMETRY X;\nX = P - K;\nGEOMETRY Y;\nY = Q - K;\nM = X + Y;",
    )
    assert _cut_area(model) == pytest.approx(0.6)
    assert _cut_area(model, "Y") == pytest.approx(0.6)
    assert not diagnostics.codes()


def test_a_half_space_added_to_a_group_is_left_out(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, _PLATE_1M + _HALF_SPACE.format(sense="") + "GEOMETRY X;\nX = P + K;"
    )
    (added,) = [note for note in diagnostics if note.code == "ERG_HALF_SPACE_ADDED"]
    assert added.severity.value == "warning"
    assert "'K'" in added.message
    assert _built_items(model) == {"P"}


def test_an_unused_half_space_is_not_part_of_the_model(tmp_path: Path) -> None:
    # Every other name nothing uses becomes part of the model; a half-space would
    # be a 1 km cube there, so it stays out.
    model, diagnostics = build(tmp_path, _PLATE_1M + _HALF_SPACE.format(sense=""))
    assert _built_items(model) == {"P"}
    assert diagnostics.codes() == {"ERG_HALF_SPACE_UNUSED"}


# -- the model root ------------------------------------------------------------


def _numbered_plates(count: int) -> str:
    return "".join(
        _plate(f"P{i}", 2.0 * i, 2.0 * i + 1.0, 1.0, 1000 * i) for i in range(1, count + 1)
    )


def test_the_model_is_what_the_geometry_named_like_it_reaches(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        _numbered_plates(6)
        + "GEOMETRY G;\nG = P1 + P2;\nGEOMETRY U;\nU = P3 + P4;\nGEOMETRY M;\nM = G + P5;",
    )
    assert _built_items(model) == {"P1", "P2", "P5"}
    (note,) = [d for d in diagnostics if d.code == "ERG_UNREACHED_GEOMETRY"]
    assert "U" in note.message
    assert "P6" in note.message


def test_an_alias_as_the_model_does_not_stop_the_read(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        _numbered_plates(2) + "GEOMETRY G;\nG = P1 + P2;\nGEOMETRY RT2;\nRT2 = P1;",
        name="RT2",
    )
    assert _built_items(model) == {"P1"}


def test_without_a_geometry_named_like_the_model_every_root_is_kept(tmp_path: Path) -> None:
    model, diagnostics = build(tmp_path, _numbered_plates(2), name="NONE")
    assert _built_items(model) == {"P1", "P2"}
    assert "ERG_MULTIPLE_ROOTS" in diagnostics.codes()


# -- names that differ only in case --------------------------------------------


def test_names_that_differ_only_in_case_are_two_objects(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        _plate("q", 0.0, 1.0, 1.0, 1000)
        + _plate("Q", 2.0, 3.0, 1.0, 2000)
        + "Q = TRANSLATE(object_name = Q, z_dist = 1.0);\n"
        "GEOMETRY M;\nM = q + Q;",
    )
    assert _built_items(model) == {"q", "Q__case1"}
    # The symbol keeps its own spelling: the move by "Q" reached the second plate.
    moved = model.get_item("Q__case1").transform.translation
    assert np.asarray(moved) == pytest.approx([0.0, 0.0, 1.0])
    assert "ERG_NAME_CASE" in diagnostics.codes()


# -- property environments -----------------------------------------------------

# A default row, an [EOL] row written before it and a BOL row by DEFINE_OPTICAL:
# IR emissivities 0.8 (default), 0.6 (EOL) and 0.7 (BOL).
_ENVIRONMENTS = (
    "OPTICAL Paint [EOL] = [0.6, 0.4, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0];\n"
    "Paint = [0.8, 0.2, 0.0, 0.3, 0.7, 0.0, 0.0, 0.0];\n"
    'DEFINE_OPTICAL(optical = Paint, prop_env = "BOL", ir_emiss = 0.7, solar_absorb = 0.4);\n'
    "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, opt1 = Paint, opt2 = Paint);\n"
)


def _read_with(tmp_path: Path, body: str, prop_env: str | None) -> tuple:
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    return model, model.io.read_esatan_erg(path, prop_env=prop_env)


@pytest.mark.parametrize(
    ("prop_env", "ir_emiss"),
    [(None, 0.8), ("default", 0.8), ("EOL", 0.6), ("eol", 0.6), ("BOL", 0.7)],
)
def test_prop_env_selects_the_rows_of_one_environment(
    tmp_path: Path, prop_env: str | None, ir_emiss: float
) -> None:
    model, _ = _read_with(tmp_path, _ENVIRONMENTS, prop_env)
    optical = model.get_item("P").thermal_mesh.side1_optical
    assert optical.emissivity_ir == pytest.approx(ir_emiss)


def test_an_optical_without_the_selected_environment_uses_its_default(tmp_path: Path) -> None:
    model, diagnostics = _read_with(
        tmp_path,
        "OPTICAL Plain = [0.9, 0.1, 0.0, 0.2, 0.8, 0.0, 0.0, 0.0];\n"
        "OPTICAL Paint [EOL] = [0.6, 0.4, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0];\n"
        "Paint = [0.8, 0.2, 0.0, 0.3, 0.7, 0.0, 0.0, 0.0];\n"
        "GEOMETRY P;\n"
        "P = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, opt1 = Plain, opt2 = Paint);\n",
        "EOL",
    )
    mesh = model.get_item("P").thermal_mesh
    assert mesh.side1_optical.emissivity_ir == pytest.approx(0.9)
    assert mesh.side2_optical.emissivity_ir == pytest.approx(0.6)
    assert "ERG_PROPERTY_ENVIRONMENT_MISSING" not in diagnostics.codes()


def test_an_environment_no_optical_has_is_reported(tmp_path: Path) -> None:
    model, diagnostics = _read_with(tmp_path, _ENVIRONMENTS, "HOT")
    assert model.get_item("P").thermal_mesh.side1_optical.emissivity_ir == pytest.approx(0.8)
    assert "ERG_PROPERTY_ENVIRONMENT_MISSING" in diagnostics.codes()


@pytest.mark.parametrize(
    ("given", "emissivity", "absorptivity"),
    [
        ("ir_emiss = 0.8", 0.8, 1.0),
        ("solar_absorb = 0.3", 1.0, 0.3),
        ("ir_transm = 0.0", 1.0, 1.0),
        ("ir_emiss = 0.0, solar_absorb = 0.0", 0.0, 0.0),
    ],
)
def test_an_optical_is_black_where_it_is_not_given(
    tmp_path: Path, given: str, emissivity: float, absorptivity: float
) -> None:
    """The format's defaults: 1 for what is absorbed, 0 for the rest."""
    model, _ = _read_with(
        tmp_path,
        f"OPTICAL Paint;\nDEFINE_OPTICAL(optical = Paint, {given});\nGEOMETRY P;\n"
        "P = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, opt1 = Paint, opt2 = Paint);\n",
        None,
    )
    optical = model.get_item("P").thermal_mesh.side1_optical
    assert optical.emissivity_ir == pytest.approx(emissivity)
    assert optical.absorptivity_solar == pytest.approx(absorptivity)


def test_an_optical_assigned_after_a_shell_uses_it_is_followed(tmp_path: Path) -> None:
    model, _ = _read_with(
        tmp_path,
        _ENVIRONMENTS + "Paint = [0.35, 0.65, 0.0, 0.2, 0.8, 0.0, 0.0, 0.0];\n",
        None,
    )
    assert model.get_item("P").thermal_mesh.side1_optical.emissivity_ir == pytest.approx(0.35)


# -- names from another model, empty geometries, the file of a diagnostic ------


def test_a_name_may_carry_the_model_it_came_from(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY VG:Face_0;\n"
        "VG:Face_0 = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 100);\n"
        "GEOMETRY M;\nM = VG:Face_0;",
    )
    assert _built_items(model) == {"VG:Face_0"}


def test_including_another_model_is_reported(tmp_path: Path) -> None:
    _, diagnostics = build(tmp_path, 'GEOMETRY Z;\nINCLUDE_MODEL(model_name = "OTHER", as = Z);')
    (note,) = [d for d in diagnostics if d.code == "ERG_INCLUDE_MODEL"]
    assert "'Z' stays empty" in note.message


def test_a_declared_geometry_never_defined_counts_as_empty(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, _plate("P1", 0.0, 1.0, 1.0, 100) + "GEOMETRY Dummy;\nGEOMETRY M;\nM = P1 + Dummy;"
    )
    assert _built_items(model) == {"P1"}
    assert "ERG_EMPTY_GEOMETRY" in diagnostics.codes()
    assert "ERG_UNKNOWN_GEOMETRY" not in diagnostics.codes()


def test_a_diagnostic_names_the_file_it_comes_from(tmp_path: Path) -> None:
    (tmp_path / "part.gmm").write_text(
        "GEOMETRY T;\nT = SHELL_SCS_TORUS(radius = 1.0);\n"
        "GEOMETRY B;\nB = SHELL_SCS_BOX(xmax = 1.0, ymax = 1.0, height = 1.0);\n",
        encoding="utf-8",
    )
    root = tmp_path / "model.erg"
    root.write_text(
        'BEGIN_MODEL M\nINCLUDE "part.gmm"\nGEOMETRY X;\nX = Q;\nEND_MODEL\n', encoding="utf-8"
    )
    report = GeometryModel("M").io.read_esatan_erg(root)
    by_code = {d.code: d for d in report}
    torus = by_code["ERG_UNSUPPORTED_PRIMITIVE"]
    assert (Path(torus.source).name, torus.line) == ("part.gmm", 2)
    # Reported at the end of the read, still from where the box was defined.
    box = by_code["ERG_BOX_DECOMPOSED"]
    assert (Path(box.source).name, box.line) == ("part.gmm", 4)
    unknown = by_code["ERG_UNKNOWN_GEOMETRY_VALUE"]
    assert (Path(unknown.source).name, unknown.line) == ("model.erg", 4)


# -- ROTATE / TRANSLATE assigned to another name: a copy ------------------------

_SOURCE = (
    "GEOMETRY A;\nA = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 100, thick = 0.002);\n"
    "A = TRANSLATE(object_name = A, z_dist = 1.0);\n"
)


def _translation(model: GeometryModel, name: str) -> list[float]:
    return [float(x) for x in np.asarray(model.get_item(name).transform.translation)]


@pytest.mark.parametrize(
    ("clear", "where"), [("FALSE", [2.0, 0.0, 1.0]), ("TRUE", [2.0, 0.0, 0.0])]
)
def test_an_assigned_translate_makes_a_moved_copy(
    tmp_path: Path, clear: str, where: list[float]
) -> None:
    # The copy starts where the source is, unless clear = TRUE drops that.
    model, diagnostics = build(
        tmp_path,
        _SOURCE + f"GEOMETRY B;\nB = TRANSLATE(object_name = A, x_dist = 2.0, clear = {clear});\n"
        "GEOMETRY M;\nM = A + B;",
    )
    assert _built_items(model) == {"A", "B"}
    assert _translation(model, "A") == pytest.approx([0.0, 0.0, 1.0])
    assert _translation(model, "B") == pytest.approx(where)
    assert "ERG_TRANSFORM_TARGET" not in diagnostics.codes()


def test_a_copy_has_the_attributes_of_its_source_and_its_own_afterwards(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        _SOURCE + "GEOMETRY B;\nB = ROTATE(object_name = A, z_ang = 90.0);\n"
        "DEFINE_GEOMETRY_ATTRIBUTES(geometry = B, shell_surfaces = {1}, nbase = 200);\n"
        "GEOMETRY M;\nM = A + B;",
    )
    a, b = model.get_item("A").thermal_mesh, model.get_item("B").thermal_mesh
    assert b.side1_thick == pytest.approx(a.side1_thick)
    assert b.side1_thick > 0.0
    assert (a.node1_start, b.node1_start) == (100, 200)


def test_a_copied_group_names_its_parts_after_the_copy(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        _plates("P1", "P2") + "GEOMETRY G;\nG = P1 + P2;\n"
        "GEOMETRY H;\nH = TRANSLATE(object_name = G, z_dist = 3.0);\nGEOMETRY M;\nM = G + H;",
    )
    assert _built_items(model) == {"P1", "P2", "H_P1", "H_P2"}
    assert "ERG_COPY_PART_NAMES" in diagnostics.codes()


def test_a_copied_box_cuts_where_the_copy_is(tmp_path: Path) -> None:
    # The 2 x 2 box moved by 2 along x overlaps the 4 x 4 plate over 1 x 2.
    model, _ = build(
        tmp_path,
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0);\n"
        "GEOMETRY B;\nB = SHELL_BOX(point1 = [1.0, 1.0, -1.0], point2 = [3.0, 1.0, -1.0], "
        "point3 = [1.0, 3.0, -1.0], point4 = [1.0, 1.0, 1.0], sense = -1);\n"
        "GEOMETRY K;\nK = TRANSLATE(object_name = B, x_dist = 2.0);\n"
        "GEOMETRY X;\nX = P - K;",
    )
    assert _cut_area(model) == pytest.approx(16.0 - 2.0)


def test_attribute_steps_are_per_direction_on_every_surface(tmp_path: Path) -> None:
    # In DEFINE_GEOMETRY_ATTRIBUTES, ndelta1 is the step along direction 1 of
    # every selected surface, not the step of surface 1.
    model, _ = build(
        tmp_path,
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nodes1 = 2, nodes2 = 2);\n"
        "DEFINE_GEOMETRY_ATTRIBUTES(geometry = P, shell_surfaces = {1,2}, nbase = 500, "
        "ndelta1 = 2);",
        name="P",
    )
    mesh = model.get_item("P").thermal_mesh
    for side in (1, 2):
        assert [mesh.node_of(i, j, side) for j in (0, 1) for i in (0, 1)] == [500, 502, 504, 506]


def test_moving_or_copying_a_skipped_solid_is_no_error(tmp_path: Path) -> None:
    # The solid's skip is reported once; moving it, copying it and summing the
    # copy add notes, not errors.
    model, diagnostics = build(
        tmp_path,
        _plates("P1") + "GEOMETRY S;\nS = SOLID_CYLINDER_PARAMS(radius = 1.0, hmax = 1.0);\n"
        "S = TRANSLATE(object_name = S, z_dist = 1.0);\n"
        "GEOMETRY T;\nT = TRANSLATE(object_name = S, z_dist = 1.0);\n"
        "GEOMETRY M;\nM = P1 + T;",
    )
    assert _built_items(model) == {"P1"}
    assert [d.code for d in diagnostics].count("ERG_SKIPPED_TRANSFORM") == 2
    assert "ERG_SKIPPED_OPERAND" in diagnostics.codes()
    assert not [d for d in diagnostics if d.severity == "error"]


# -- property tables, orthotropic bulks, through-thickness ------------------

# cp(T): 500 at -100, 800 at 0, 1000 at 100.
_CP_TABLE = (
    "REAL cp_data[3, 2] = {-100.0, 500.0, 0.0, 800.0, 100.0, 1000.0};\n"
    'PROPERTY cp = DEFINE_PROPERTY(data = cp_data, dependence = "TEMPERATURE");\n'
)


def _shell(bulk: str, extra: str = "") -> str:
    return (
        "GEOMETRY P;\n"
        f"P = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, bulk = {bulk}, thick = 0.001{extra});"
    )


def _read_bulk(tmp_path: Path, body: str, temperature_units: ErgTemperatureUnits = "C") -> tuple:
    """Read *body* with a plate P and return P's side-1 material and the diagnostics."""
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    diagnostics = model.io.read_esatan_erg(path, temperature_units=temperature_units)
    return model.get_item("P").thermal_mesh.side1_material, diagnostics


def _of(diagnostics: DiagnosticCollector, code: str) -> list[Diagnostic]:
    return [d for d in diagnostics.items if d.code == code]


def test_a_bulk_naming_a_property_follows_its_table(tmp_path: Path) -> None:
    material, diagnostics = _read_bulk(
        tmp_path,
        _CP_TABLE + "BULK A;\nDEFINE_BULK (bulk = A, density = 2700.0, sp_heat = cp, "
        'type = "Isotropic", cond = cp);\n' + _shell("A"),
    )
    assert (material.density, material.specific_heat, material.conductivity) == (
        2700.0,
        800.0,
        800.0,
    )
    # The numbers are the values at 0 degC; the model follows the table.
    assert (material.specific_heat_table, material.conductivity_table) == ("cp", "cp")
    assert not _of(diagnostics, "ERG_PROPERTY_FROZEN")
    # The table spans negative temperatures, so a Celsius axis is plausible.
    assert not _of(diagnostics, "ERG_PROPERTY_SCALE")


def test_a_kelvin_table_is_read_at_273_15(tmp_path: Path) -> None:
    # Linear between (200, 500) and (300, 1000): 500 + 73.15 * 5 = 865.75.
    table = (
        "REAL k_data[4] = {200.0, 500.0, 300.0, 1000.0};\n"
        'PROPERTY k = DEFINE_PROPERTY(data = k_data, dependence = "TEMPERATURE");\n'
    )
    body = table + "BULK A = [2700.0, k, 1.0];\n" + _shell("A")
    material, diagnostics = _read_bulk(tmp_path, body, temperature_units="K")
    assert material.specific_heat == pytest.approx(865.75)
    assert not _of(diagnostics, "ERG_PROPERTY_SCALE")
    # Read as Celsius, x = 0 lies below the table: its first value, and a
    # warning that the axis looks like kelvin.
    material, diagnostics = _read_bulk(tmp_path, body)
    assert material.specific_heat == 500.0
    (scale,) = _of(diagnostics, "ERG_PROPERTY_SCALE")
    assert 'temperature_units="K"' in scale.message


def test_a_celsius_table_read_as_kelvin_is_flagged(tmp_path: Path) -> None:
    _, diagnostics = _read_bulk(
        tmp_path, _CP_TABLE + "BULK A = [2700.0, cp, 1.0];\n" + _shell("A"), temperature_units="K"
    )
    assert _of(diagnostics, "ERG_PROPERTY_SCALE")


def test_a_step_wise_table_takes_the_step_it_is_on(tmp_path: Path) -> None:
    material, diagnostics = _read_bulk(
        tmp_path,
        "REAL d[3, 2] = {-100.0, 500.0, -10.0, 700.0, 50.0, 1000.0};\n"
        'PROPERTY cp = DEFINE_PROPERTY(data = d, dependence = "TEMPERATURE", '
        'interpolation = "step-wise");\n' + "BULK A = [2700.0, cp, 1.0];\n" + _shell("A"),
    )
    assert material.specific_heat == 700.0
    # A step is not a table the model follows: the value stays, and is reported.
    assert not material.specific_heat_table
    (frozen,) = _of(diagnostics, "ERG_PROPERTY_FROZEN")
    assert frozen.severity == "warning"
    assert "A.SP_HEAT = cp (700)" in frozen.message


def test_bulk_fields_and_triples_take_property_values(tmp_path: Path) -> None:
    material, _ = _read_bulk(
        tmp_path,
        _CP_TABLE + "BULK A;\nA = [10.0, 20.0, 30.0];\nA.COND = cp;\n" + _shell("A"),
    )
    assert (material.density, material.specific_heat, material.conductivity) == (
        10.0,
        20.0,
        800.0,
    )


def test_a_property_that_gives_no_value_is_an_error_not_a_silent_zero(tmp_path: Path) -> None:
    cases = {
        "density": _CP_TABLE + "BULK A = [cp, 900.0, 1.0];\n",
        "time": "REAL d[4] = {0.0, 1.0, 10.0, 2.0};\n"
        'PROPERTY cp = DEFINE_PROPERTY(data = d, dependence = "TIME");\n'
        "BULK A = [2700.0, cp, 1.0];\n",
        "undefined": "PROPERTY cp;\nBULK A = [2700.0, cp, 1.0];\n",
    }
    for case, body in cases.items():
        _, diagnostics = _read_bulk(tmp_path, body + _shell("A"))
        (unusable,) = _of(diagnostics, "ERG_PROPERTY_UNUSABLE")
        assert unusable.severity == "error", case
        assert "0 is used" in unusable.message, case


def test_a_define_bulk_value_that_is_not_a_number_is_reported(tmp_path: Path) -> None:
    material, diagnostics = _read_bulk(
        tmp_path,
        'BULK A;\nDEFINE_BULK (bulk = A, density = 2700.0, sp_heat = unknown, type = "Isotropic", '
        "cond = 1.0);\n" + _shell("A"),
    )
    assert material.specific_heat == 0.0
    assert any("sp_heat" in d.message for d in _of(diagnostics, "ERG_BAD_BULK"))


def test_a_negative_field_of_a_bulk_is_skipped(tmp_path: Path) -> None:
    """The core refuses it, which stopped the read of the whole file."""
    material, diagnostics = _read_bulk(
        tmp_path, "BULK A;\nA = [10.0, 20.0, 30.0];\nA.DENSITY = -2.0;\n" + _shell("A")
    )
    assert (material.density, material.specific_heat, material.conductivity) == (10.0, 20.0, 30.0)
    (said,) = _of(diagnostics, "ERG_BAD_BULK")
    assert "bulk 'A': density = -2 is negative" in said.message


def test_a_negative_bulk_written_in_a_shell_is_not_given(tmp_path: Path) -> None:
    material, diagnostics = _read_bulk(tmp_path, _shell("[-1.0, 900.0, 100.0]"))
    assert material is None
    (said,) = _of(diagnostics, "ERG_BAD_BULK")
    assert "density" in said.message


def test_an_orthotropic_bulk_keeps_cond1(tmp_path: Path) -> None:
    material, diagnostics = _read_bulk(
        tmp_path,
        "BULK O;\nDEFINE_BULK (bulk = O, density = 1900.0, sp_heat = 700.0, "
        'type = "Orthotropic", cond1 = 150.0, cond2 = 140.0, cond3 = 1.0);\n' + _shell("O"),
    )
    assert material.conductivity == 150.0
    (note,) = _of(diagnostics, "ERG_ORTHOTROPIC_BULK")
    assert "cond2 = 140" in note.message
    assert "cond3 = 1" in note.message


def test_conductance_and_emittance_under_bulk_are_no_through_thickness(tmp_path: Path) -> None:
    # Under BULK the source format ignores them too.
    _, diagnostics = _read_bulk(
        tmp_path,
        "BULK A = [2700.0, 900.0, 1.0];\n"
        + _shell("A", ', through_cond = "BULK", conductance = 5.0, emittance = 0.5'),
    )
    assert not _of(diagnostics, "ERG_THROUGH_THICKNESS")


def test_a_rebound_variable_is_reported_only_after_it_was_used(tmp_path: Path) -> None:
    _, diagnostics = _read_bulk(
        tmp_path,
        "REAL W = 1.0;\nW = 2.0;\nBULK A = [2700.0, 900.0, 1.0];\n" + _shell("A"),
    )
    assert not _of(diagnostics, "ERG_REBOUND_VARIABLE")
    _, diagnostics = _read_bulk(
        tmp_path,
        "REAL W = 1.0;\nBULK A = [2700.0, 900.0, W];\nW = 2.0;\n" + _shell("A"),
    )
    assert _of(diagnostics, "ERG_REBOUND_VARIABLE")


def test_temperature_units_must_be_c_or_k(tmp_path: Path) -> None:
    path = tmp_path / "model.erg"
    path.write_text("BEGIN_MODEL M\nEND_MODEL\n", encoding="utf-8")
    units = cast("ErgTemperatureUnits", "F")
    with pytest.raises(ValueError, match="temperature_units"):
        GeometryModel("M").io.read_esatan_erg(path, temperature_units=units)


# -- node numbers: per-direction steps, face selections, sub-models ---------


def _grid(name: str, n1: int, n2: int, extra: str = "") -> str:
    return (
        f"GEOMETRY {name};\n{name} = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        f"nodes1 = {n1}, nodes2 = {n2}{extra});\n"
    )


def _grid_numbers(model: GeometryModel, name: str, side: int = 1) -> list[int]:
    mesh = model.get_item(name).thermal_mesh
    n1, n2 = len(mesh.dir1_mesh) - 1, len(mesh.dir2_mesh) - 1
    return [mesh.node_of(i, j, side) for j in range(n2) for i in range(n1)]


def test_per_direction_steps_that_one_step_reproduces_are_kept(tmp_path: Path) -> None:
    # Face (i, j) is nbase + i * d1 + j * d2; one step is exact when d2 = d1 * n1,
    # on a single row (d2 unused) or a single column (d1 unused).
    model, diagnostics = build(
        tmp_path,
        _grid("A", 3, 2, ", nbase1 = 100, ndelta1_1 = 2, ndelta1_2 = 6")
        + _grid("B", 3, 1, ", nbase1 = 200, ndelta1_1 = 5, ndelta1_2 = 99")
        + _grid("C", 1, 3, ", nbase1 = 300, ndelta1_1 = 7, ndelta1_2 = 4")
        + _grid("D", 2, 2, ", nbase1 = 400, ndelta1_2 = 2"),
    )
    assert _grid_numbers(model, "A") == [100, 102, 104, 106, 108, 110]
    assert _grid_numbers(model, "B") == [200, 205, 210]
    assert _grid_numbers(model, "C") == [300, 304, 308]
    assert _grid_numbers(model, "D") == [400, 401, 402, 403]
    assert "ERG_PER_DIRECTION_NDELTA" not in diagnostics.codes()


def test_per_direction_steps_no_single_step_gives_are_kept(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, _grid("A", 2, 3, ", nbase1 = 1000, ndelta1_1 = 1, ndelta1_2 = 10")
    )
    assert _grid_numbers(model, "A") == [1000, 1001, 1010, 1011, 1020, 1021]
    assert "ERG_PER_DIRECTION_NDELTA" not in diagnostics.codes()


def _faces(name: str, face: int, base: int) -> str:
    return f"DEFINE_GEOMETRY_ATTRIBUTES(geometry = {name}, faces = {{{face}}}, nbase = {base});\n"


def test_face_selections_number_the_cells_they_name(tmp_path: Path) -> None:
    # Faces 2k - 1 and 2k are the two sides of cell k.
    body = _grid("R", 3, 1, ", nbase1 = 9, nbase2 = 9") + "".join(
        _faces("R", face, 100 + 2 * ((face - 1) // 2)) for face in range(1, 7)
    )
    model, diagnostics = build(tmp_path, body)
    assert _grid_numbers(model, "R", 1) == [100, 102, 104]
    assert _grid_numbers(model, "R", 2) == [100, 102, 104]
    assert "ERG_ATTRIBUTE_SELECTION" not in diagnostics.codes()


def test_face_selections_may_number_cells_downwards(tmp_path: Path) -> None:
    body = _grid("R", 3, 1, ", nbase1 = 9, nbase2 = 9") + "".join(
        _faces("R", face, 104 - 2 * ((face - 1) // 2)) for face in range(1, 7)
    )
    model, diagnostics = build(tmp_path, body)
    assert _grid_numbers(model, "R", 1) == [104, 102, 100]
    assert _grid_numbers(model, "R", 2) == [104, 102, 100]
    assert "ERG_ATTRIBUTE_SELECTION" not in diagnostics.codes()


def test_face_numbers_that_break_the_step_are_reported(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, _grid("R", 3, 1, ", nbase1 = 1, nbase2 = 11") + _faces("R", 3, 50)
    )
    (note,) = [d for d in diagnostics.items if d.code == "ERG_ATTRIBUTE_SELECTION"]
    assert "surface 1" in note.message
    # Side 1 keeps its own numbering; side 2 was not named.
    assert _grid_numbers(model, "R", 1) == [1, 2, 3]
    assert _grid_numbers(model, "R", 2) == [11, 12, 13]


def test_face_selections_with_other_attributes_stay_unapplied(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        _grid("R", 2, 1, ", nbase1 = 1")
        + "DEFINE_GEOMETRY_ATTRIBUTES(geometry = R, faces = {1}, nbase = 7, "
        + 'activity = "Conductive");\n'
        + "DEFINE_GEOMETRY_ATTRIBUTES(geometry = R, faces = {1, 3}, nbase = 7);",
    )
    assert [d.code for d in diagnostics.items].count("ERG_ATTRIBUTE_SELECTION") == 2
    assert _grid_numbers(model, "R", 1) == [1, 2]


def test_two_sub_models_on_one_node_number_is_an_error(tmp_path: Path) -> None:
    body = _grid("A", 1, 1, ', nbase1 = 1000, model1 = "SA"') + _grid(
        "B", 1, 1, ', nbase1 = 1000, model1 = "SB"'
    )
    _, diagnostics = build(tmp_path, body)
    (clash,) = [d for d in diagnostics.items if d.code == "ERG_SUBMODEL_NODE_CLASH"]
    assert clash.severity == "error"
    assert "1000 (SA, SB)" in clash.message
    _, diagnostics = build(tmp_path, body.replace('"SB"', '"SA"'))
    assert "ERG_SUBMODEL_NODE_CLASH" not in diagnostics.codes()


def test_dropped_side_attributes_are_counted_once_per_file(tmp_path: Path) -> None:
    _, diagnostics = build(
        tmp_path,
        _grid("A", 1, 1, ', label1 = "a", criticality1 = "HIGH", model1 = ""')
        + _grid("B", 1, 1, ', label1 = "b", label2 = "c", model1 = ""'),
    )
    (label,) = [d for d in diagnostics.items if d.code == "ERG_DROPPED_LABEL"]
    assert label.message.startswith("3 surface(s)")
    assert [d.code for d in diagnostics.items].count("ERG_DROPPED_CRITICALITY") == 1
    # An empty sub-model name is the top model: nothing is lost.
    assert "ERG_DROPPED_SUBMODEL" not in diagnostics.codes()
