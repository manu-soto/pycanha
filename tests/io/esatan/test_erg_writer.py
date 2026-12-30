"""Writing a GeometryModel back out as ESATAN geometry.

The strongest thing that can be asserted without another tool in the room is
that a model survives being written and read again: same items, same shapes,
same numbers.  That is what most of these do, because it catches the failures
that reading alone cannot -- a radius taken from the wrong place, an angle in
the wrong units, a name that ends up meaning two objects at once.

The tolerance throughout is the format's own precision, which is not tight: what
these are looking for are errors of a factor, not of a part per million.
"""

from __future__ import annotations

import math
import re
import tempfile
from pathlib import Path

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha.gmm import (
    ActiveSide,
    BulkMaterial,
    Cone,
    CutSense,
    GeometryGroup,
    GeometryGroupCutted,
    GeometryItem,
    GeometryModel,
    OpticalMaterial,
    Rectangle,
    ThermalMesh,
)
from pycanha.gmm.mesh import ops as mesh_ops

FEATURES = Path(__file__).resolve().parents[2] / "data" / "esatan" / "FEATURES.erg"

#: What the format's precision is worth as a relative tolerance.
#:
#: Eight significant digits *or* seven decimal places, whichever is coarser --
#: so a number a little above 0.01 keeps only about seven significant digits,
#: and a length written that way carries roughly 1e-6 of relative error into any
#: area computed from it.  This is the guarantee, not a margin for error.
FORMAT_PRECISION = 1e-6

#: The same, for a cone.
#:
#: The format gives a cone by its apex, which a frustum does not have: it is
#: extrapolated from the two end radii, and the closer they are the further away
#: the apex is, so the eight digits each radius keeps are magnified on the way
#: out.  Still tight enough to catch a wrong radius or an angle in the wrong
#: units, which are wrong by factors, not by parts per million.
CONE_PRECISION = 1e-5

_PAINT = "OPTICAL Paint;\nDEFINE_OPTICAL (optical = Paint, ir_emiss = 0.8, solar_absorb = 0.3);\n"


def read(path: Path, name: str = "M") -> GeometryModel:
    model = GeometryModel(name)
    model.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)
    return model


def round_trip(tmp_path: Path, body: str) -> tuple[GeometryModel, GeometryModel]:
    """Read a one-off model, write it, read it back; return both."""
    source = tmp_path / "source.erg"
    source.write_text(f"BEGIN_MODEL M\n{_PAINT}{body}\nEND_MODEL\n", encoding="utf-8")
    first = read(source)
    written = tmp_path / "written.erg"
    first.io.write_esatan_erg(written, name="M", on_diagnostic=lambda _note: None)
    return first, read(written)


def items(model: GeometryModel) -> dict[str, GeometryItem]:
    """Every leaf item in the model, by name."""
    found: dict[str, GeometryItem] = {}

    def walk(node: object) -> None:
        children = list(getattr(node, "children", []))
        parts = list(getattr(node, "targets", [])) + list(getattr(node, "cutters", []))
        if not children and not parts and isinstance(node, GeometryItem):
            found[node.name] = node
        for child in children + parts:
            walk(child)

    for child in model.children:
        walk(child)
    return found


def shape[T](item: GeometryItem, kind: type[T]) -> T:
    """The item's primitive as *kind*.

    ``GeometryItem.primitive`` is a union of every shape, so reaching for a
    radius or a corner point needs the shape pinned down first.  Which shape a
    round trip produced is half of what these tests are asserting anyway.  The
    core classes are the ones to name here: a reader builds its shapes in the
    core, and ``pycanha.gmm`` only wraps their constructors.
    """
    primitive = item.primitive
    assert isinstance(primitive, kind), f"{item.name}: expected a {kind.__name__}"
    return primitive


# -- the shape of the file -------------------------------------------------


def test_the_file_has_the_blocks_the_format_expects(tmp_path: Path) -> None:
    model = GeometryModel("M")
    out = tmp_path / "empty.erg"
    model.io.write_esatan_erg(out, name="EMPTY", on_diagnostic=lambda _note: None)
    text = out.read_text(encoding="utf-8")

    assert text.startswith("BEGIN_MODEL EMPTY WORKBENCH_V1 ESARAD_GENERATED")
    assert text.rstrip().endswith("END_MODEL")
    for name in ("independent variable", "bound variable", "primitive", "structure"):
        assert f"/* Start of {name} block */" in text
        assert f"/* End of {name} block - no errors */" in text


def test_an_empty_model_says_so_rather_than_writing_a_broken_file(tmp_path: Path) -> None:
    model = GeometryModel("M")
    out = tmp_path / "empty.erg"
    diagnostics = model.io.write_esatan_erg(out, on_diagnostic=lambda _note: None)
    assert "ERG_WRITE_EMPTY_MODEL" in diagnostics.codes()


def test_materials_are_written_once_each_however_many_surfaces_use_them(
    tmp_path: Path,
) -> None:
    body = (
        "BULK Alu;\nAlu = [2700.0, 900.0, 160.0];\n"
        "GEOMETRY A;\nA = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        "opt1 = Paint, opt2 = Paint, bulk = Alu, thick = 0.002);\n"
        "GEOMETRY B;\nB = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        "opt1 = Paint, opt2 = Paint, bulk = Alu, thick = 0.002);\n"
        "M = A + B;\n"
    )
    source = tmp_path / "source.erg"
    source.write_text(f"BEGIN_MODEL M\n{_PAINT}{body}\nEND_MODEL\n", encoding="utf-8")
    out = tmp_path / "written.erg"
    read(source).io.write_esatan_erg(out, name="M", on_diagnostic=lambda _note: None)
    text = out.read_text(encoding="utf-8")

    assert text.count("BULK Alu;") == 1
    assert text.count("OPTICAL Paint;") == 1
    assert text.count("DEFINE_BULK") == 1


def coated(name: str, at: float, mesh: ThermalMesh) -> GeometryItem:
    corners = [(at, 0.0, 0.0), (at + 0.5, 0.0, 0.0), (at, 1.0, 0.0)]
    return GeometryItem(name, Rectangle(*corners), mesh)


def test_two_materials_of_one_name_are_both_written(tmp_path: Path) -> None:
    """Three plates: two coatings and two alloys called alike, the third as the first."""
    model = GeometryModel("M")
    for at, (emissivity, conductivity) in enumerate([(0.8, 160.0), (0.1, 15.0), (0.8, 160.0)]):
        mesh = ThermalMesh()
        for side in (1, 2):
            setattr(mesh, f"side{side}_optical", OpticalMaterial("Coat", emissivity, 0.3))
            setattr(mesh, f"side{side}_thick", 0.001)
            alloy = BulkMaterial("Alu", 2700.0, conductivity, 900.0)
            setattr(mesh, f"side{side}_material", alloy)
        model.add(coated(f"P{at}", at, mesh))
    path = tmp_path / "written.erg"
    notes = [note for note in model.io.write_esatan_erg(path, name="M") if "RENAMED" in note.code]
    assert [note.message.split("'")[1::2] for note in notes] == [
        ["Coat", "Coat_2"],
        ["Alu", "Alu_2"],
    ]

    plates = [items(read(path))[f"P{at}"].thermal_mesh for at in range(3)]
    assert [plate.side1_optical.emissivity_ir for plate in plates] == pytest.approx([0.8, 0.1, 0.8])
    assert [plate.side2_material.conductivity for plate in plates] == pytest.approx([160, 15, 160])
    assert [plate.side1_optical.name for plate in plates] == ["Coat", "Coat_2", "Coat"]


def test_two_bulks_of_one_name_on_the_sides_of_a_shell_are_both_written(tmp_path: Path) -> None:
    mesh = ThermalMesh()
    mesh.side1_thick = mesh.side2_thick = 0.001
    mesh.side1_material = BulkMaterial("Alu", 2700.0, 160.0, 900.0)
    mesh.side2_material = BulkMaterial("Alu", 2700.0, 15.0, 900.0)
    model = GeometryModel("M")
    model.add(coated("P", 0.0, mesh))
    path = tmp_path / "written.erg"
    model.io.write_esatan_erg(path, name="M", on_diagnostic=lambda _note: None)
    back = items(read(path))["P"].thermal_mesh
    assert back.side1_material.conductivity == pytest.approx(160.0)
    assert back.side2_material.conductivity == pytest.approx(15.0)
    assert (back.side1_thick, back.side2_thick) == pytest.approx((0.001, 0.001))


def test_a_face_with_another_coating_of_the_same_name_keeps_it(tmp_path: Path) -> None:
    mesh = ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])
    mesh.side1_optical = OpticalMaterial("Coat", 0.8, 0.3)
    mesh.set_face_optical(1, 1, OpticalMaterial("Coat", 0.1, 0.3))
    model = GeometryModel("M")
    model.add(coated("P", 0.0, mesh))
    path = tmp_path / "written.erg"
    model.io.write_esatan_erg(path, name="M", on_diagnostic=lambda _note: None)
    back = items(read(path))["P"].thermal_mesh
    faces = [back.get_face_optical(pair, 1).emissivity_ir for pair in range(2)]
    assert faces == pytest.approx([0.8, 0.1])


def test_a_material_leaves_its_name_to_the_geometry(tmp_path: Path) -> None:
    """Also to a shell that comes later in the file, and without a warning: nothing is lost."""
    paint = ThermalMesh()
    paint.side1_optical = OpticalMaterial("Paint", 0.8, 0.3)
    model = GeometryModel("M")
    model.add(coated("P1", 0.0, paint))
    model.add(GeometryGroup("G", [coated("Paint", 1.0, ThermalMesh())]))
    path = tmp_path / "written.erg"
    notes = [note for note in model.io.write_esatan_erg(path, name="M") if "RENAMED" in note.code]
    assert [(note.severity.value, note.message.split("'")[1::2]) for note in notes] == [
        ("info", ["Paint", "Paint_2"])
    ]
    back = items(read(path))
    assert set(back) == {"P1", "Paint"}
    optical = back["P1"].thermal_mesh.side1_optical
    assert (optical.name, optical.emissivity_ir) == ("Paint_2", pytest.approx(0.8))


def test_materials_apart_by_rounding_are_one(tmp_path: Path) -> None:
    model = GeometryModel("M")
    for at, density in enumerate((2700.0, 2700.0 * (1.0 + 4e-16))):
        mesh = ThermalMesh()
        mesh.side1_material = mesh.side2_material = BulkMaterial("Alu", density, 160.0, 900.0)
        mesh.side1_thick = mesh.side2_thick = 0.001
        model.add(coated(f"P{at}", at, mesh))
    path = tmp_path / "written.erg"
    model.io.write_esatan_erg(path, name="M", on_diagnostic=lambda _note: None)
    assert re.findall(r"^BULK (.*);$", path.read_text("utf-8"), re.MULTILINE) == ["Alu"]


def test_every_name_in_the_file_is_one_the_format_reads(tmp_path: Path) -> None:
    """Letters, digits and underscores, and no name declared twice, whatever it is of."""
    mesh = ThermalMesh()
    mesh.side1_optical = mesh.side2_optical = OpticalMaterial("Al 6061-T6", 0.1, 0.3)
    mesh.side1_thick = mesh.side2_thick = 0.001
    mesh.side1_material = mesh.side2_material = BulkMaterial("Al 6061-T6", 2700.0, 160.0, 900.0)
    other = ThermalMesh()
    other.side1_optical = OpticalMaterial("2nd coat", 0.8, 0.3)
    model = GeometryModel("M")
    model.add(coated("Al 6061-T6", 0.0, mesh))
    model.add(coated("pañol", 1.0, other))
    path = tmp_path / "written.erg"
    model.io.write_esatan_erg(path, name="M", on_diagnostic=lambda _note: None)

    text = path.read_text(encoding="utf-8")
    declared = re.findall(r"^(?:GEOMETRY|BULK|OPTICAL) (.*);$", text, re.MULTILINE)
    assert declared
    assert all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) for name in declared), declared
    assert len(set(declared)) == len(declared) == 5
    back = [item.thermal_mesh for item in items(read(path)).values()]
    assert sorted(mesh.side1_optical.emissivity_ir for mesh in back) == pytest.approx([0.1, 0.8])
    assert back[0].side1_material.conductivity == pytest.approx(160.0)


# -- geometry survives -----------------------------------------------------


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("T", "T = SHELL_TRIANGLE(point1 = [0,0,0], point2 = [3,0,0], point3 = [0,4,0]"),
        ("R", "R = SHELL_SCS_RECTANGLE(xmax = 2.0, ymax = 3.0"),
        (
            "Q",
            "Q = SHELL_QUADRILATERAL(point1 = [0,0,0], point2 = [2,0,0], "
            "point3 = [2,1,0], point4 = [0,1,0]",
        ),
        ("D", "D = SHELL_SCS_DISC(rmax = 0.5, rmin = 0.1"),
        ("DS", "DS = SHELL_SCS_DISC(rmax = 0.5, angmax = 270.0"),
        ("C", "C = SHELL_SCS_CYLINDER(radius = 0.4, hmax = 1.2"),
        ("CS", "CS = SHELL_SCS_CYLINDER(radius = 0.4, hmax = 1.2, angmax = 90.0"),
        ("K", "K = SHELL_SCS_CONE(semi_ang = 25.0, hmin = 0.2, hmax = 1.0"),
        ("S", "S = SHELL_SCS_SPHERE(radius = 0.7"),
        ("ST", "ST = SHELL_SCS_SPHERE(radius = 0.7, lat_min = -40.0, lat_max = 55.0"),
        ("P", "P = SHELL_SCS_PARABOLOID(flength = 0.3, hmax = 0.9"),
    ],
)
def test_a_primitive_keeps_its_area_through_a_write(tmp_path: Path, name: str, source: str) -> None:
    """Area is the one number that moves if a radius or an angle is misread."""
    body = f"GEOMETRY {name};\n{source}, opt1 = Paint, opt2 = Paint);\nM = {name};\n"
    first, second = round_trip(tmp_path, body)
    before = items(first)[name].primitive.surface_area()
    after = items(second)[name].primitive.surface_area()
    tolerance = CONE_PRECISION if "CONE" in source else FORMAT_PRECISION
    assert after == pytest.approx(before, rel=tolerance)


def test_a_full_turn_is_not_written_as_a_narrow_sector(tmp_path: Path) -> None:
    """Angles are stored in radians; treating 2*pi as degrees loses 98% of the area."""
    body = (
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 1.0, hmax = 1.0, "
        "opt1 = Paint, opt2 = Paint);\nM = C;\n"
    )
    _, second = round_trip(tmp_path, body)
    assert items(second)["C"].primitive.surface_area() == pytest.approx(2 * math.pi)


def test_a_sector_keeps_its_opening_angle(tmp_path: Path) -> None:
    body = (
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 1.0, hmax = 1.0, angmax = 90.0, "
        "opt1 = Paint, opt2 = Paint);\nM = C;\n"
    )
    _, second = round_trip(tmp_path, body)
    cylinder = shape(items(second)["C"], pcc.gmm.Cylinder)
    assert cylinder.end_angle == pytest.approx(math.pi / 2, rel=FORMAT_PRECISION)
    assert cylinder.surface_area() == pytest.approx(math.pi / 2, rel=FORMAT_PRECISION)


def node_centres(model: GeometryModel) -> dict[int, tuple[float, np.ndarray]]:
    """Each side-1 node's area and centre in the model's frame, from the cut mesh."""
    mesh = model.mesh
    corners = np.asarray(mesh.vertices, dtype=float)[np.asarray(mesh.triangles, dtype=np.int64)]
    area = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    faces = np.asarray(mesh.face_ids, dtype=np.int64)
    owner = np.asarray(mesh.node_numbers, dtype=np.int64)[faces - faces % 2]
    centres = corners.mean(axis=1)
    return {
        int(node): (
            float(area[owner == node].sum()),
            np.average(centres[owner == node], axis=0, weights=area[owner == node]),
        )
        for node in np.unique(owner)
    }


@pytest.mark.parametrize(
    "source",
    [
        "SHELL_SCS_CYLINDER(radius = 1.0, hmax = 1.0",
        "SHELL_SCS_DISC(rmax = 1.0, rmin = 0.2",
        "SHELL_SCS_CONE(semi_ang = 25.0, hmin = 0.2, hmax = 1.0",
        "SHELL_SCS_SPHERE(radius = 0.7, lat_min = -40.0, lat_max = 55.0",
        "SHELL_SCS_PARABOLOID(flength = 0.3, hmax = 0.9",
    ],
)
@pytest.mark.parametrize("sweep", [(60.0, 90.0), (-30.0, 250.0), (90.0, 450.0)])
def test_a_sector_is_written_from_the_angle_it_starts_at(
    tmp_path: Path, source: str, sweep: tuple[float, float]
) -> None:
    """The datum was written as the start of the sweep: 60 to 90 degrees came back as 0 to 90.

    The nodes are compared where they are, so that a full turn which starts elsewhere keeps its
    divisions in place too.
    """
    angle = "long_" if "SPHERE" in source else "ang"
    body = (
        f"GEOMETRY S;\nS = {source}, {angle}min = {sweep[0]}, {angle}max = {sweep[1]}, "
        f"nodes1 = 3, nodes2 = 3, nbase1 = 1, nbase2 = 101, opt1 = Paint, opt2 = Paint);\n"
        "M = S;\n"
    )
    first, second = round_trip(tmp_path, body)
    before, after = node_centres(first), node_centres(second)
    assert len(before) == 9
    assert before.keys() == after.keys()
    for node, (area, centre) in before.items():
        assert after[node][0] == pytest.approx(area, rel=1e-4)
        np.testing.assert_allclose(after[node][1], centre, atol=1e-4)


def faces_by_node(item: GeometryItem) -> dict[int, tuple[float, np.ndarray, np.ndarray]]:
    """Area, centroid and mean normal of the faces of each node, side by side."""
    mesh = item.mesh
    corners = np.asarray(mesh.vertices)[np.asarray(mesh.triangles, dtype=int)]
    vectors = 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = np.linalg.norm(vectors, axis=1)
    pairs = np.asarray(mesh.face_ids, dtype=int) // 2
    rows = len(item.thermal_mesh.dir1_mesh) - 1
    found = {}
    for pair in range(item.thermal_mesh.num_face_pairs):
        of = pairs == pair
        area = areas[of].sum()
        centroid = (areas[of, None] * corners[of].mean(axis=1)).sum(axis=0) / area
        for side, sign in ((1, 1.0), (2, -1.0)):
            node = item.thermal_mesh.node_of(pair % rows, pair // rows, side)
            found[node] = (float(area), centroid, sign * vectors[of].sum(axis=0) / area)
    return found


@pytest.mark.parametrize("top", [0.3, 0.0], ids=["frustum", "pointed"])
@pytest.mark.parametrize("sweep", [(0.0, 2.0), (0.4, 1.9), (0.0, 2.0 * math.pi)])
def test_a_cone_that_narrows_keeps_its_surface_and_the_nodes_on_it(
    tmp_path: Path, top: float, sweep: tuple[float, float]
) -> None:
    """The format gives a cone from its apex, so this one is written from its far end."""
    mesh = ThermalMesh([0.0, 0.25, 1.0], [0.0, 0.2, 0.7, 1.0])
    mesh.node1_start, mesh.node1_step = 100, 1
    mesh.node2_start, mesh.node2_step = 500, 2
    cone = Cone((1.0, 0.0, 0.5), (1.0, 0.0, 2.5), (2.0, 0.0, 0.5), 1.0, top, *sweep)
    model = GeometryModel("M")
    model.add(GeometryItem("K", cone, mesh))
    path = tmp_path / "written.erg"
    model.io.write_esatan_erg(path, name="M", on_diagnostic=lambda _note: None)

    before, after = faces_by_node(items(model)["K"]), faces_by_node(items(read(path))["K"])
    assert set(after) == set(before) == {*range(100, 106), *range(500, 512, 2)}
    for node, (area, centroid, normal) in before.items():
        assert after[node][0] == pytest.approx(area, rel=1e-3), node
        assert after[node][1] == pytest.approx(centroid, abs=1e-3), node
        assert after[node][2] == pytest.approx(normal, abs=1e-3), node

    # Where a frustum starts is a point between the apex and the base.
    heights = {
        key: float(value.split(",")[2])
        for key, value in re.findall(r"(point[125])\s*=\s*\[([^\]]*)\]", path.read_text("utf-8"))
    }
    assert heights["point2"] == pytest.approx(0.5)
    assert heights.get("point5", 2.5) == pytest.approx(2.5)
    assert heights["point1"] == pytest.approx(0.5 + 2.0 / (1.0 - top), abs=1e-6)


def test_a_cone_that_narrows_is_written_with_the_coating_of_each_face(tmp_path: Path) -> None:
    paint, gold = (pcc.gmm.OpticalMaterial(name, 0.8, 0.2) for name in ("Paint", "Gold"))
    mesh = ThermalMesh([0.0, 0.25, 1.0], [0.0, 0.2, 0.7, 1.0])
    mesh.node1_start, mesh.node1_step = 100, 1
    mesh.side1_optical = mesh.side2_optical = paint
    mesh.set_face_optical(4, 1, gold)
    model = GeometryModel("M")
    cone = Cone((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0, 0.3, 0.0, 2.0)
    model.add(GeometryItem("K", cone, mesh))
    path = tmp_path / "written.erg"
    model.io.write_esatan_erg(path, name="M", on_diagnostic=lambda _note: None)

    back = items(read(path))["K"].thermal_mesh
    coats = {
        back.node_of(i, j, 1): back.get_face_optical(i + 2 * j, 1) for i, j in np.ndindex(2, 3)
    }
    assert {node: coat.name for node, coat in coats.items() if coat is not None} == {
        node: "Gold" if node == 104 else "Paint" for node in range(100, 106)
    }


def test_a_cone_that_narrows_keeps_the_steps_and_the_coating_of_each_face() -> None:
    from pycanha.io.esatan.geometry.writer import (  # noqa: PLC0415 - the turned item itself
        _wide_end_last,
    )

    paint, tape = (pcc.gmm.OpticalMaterial(name, 0.8, 0.2) for name in ("Paint", "Tape"))
    mesh = ThermalMesh([0.0, 0.25, 1.0], [0.0, 0.2, 0.7, 1.0])
    mesh.node1_start, mesh.node1_step, mesh.node1_dir2_step = 100, 10, 1
    mesh.side1_optical = paint
    mesh.set_face_optical(4, 1, tape)
    cone = Cone((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0, 0.3, 0.0, 2.0)
    item = GeometryItem("K", cone, mesh)
    turned = _wide_end_last(item)

    drawn = turned.thermal_mesh
    assert list(drawn.dir1_mesh) == pytest.approx([0.0, 0.75, 1.0])
    assert list(drawn.dir2_mesh) == pytest.approx([0.0, 0.3, 0.8, 1.0])
    for i, j in np.ndindex(2, 3):
        assert drawn.node_of(1 - i, 2 - j, 1) == mesh.node_of(i, j, 1) == 100 + 10 * i + j
    coats = [drawn.get_face_optical(pair, 1).name for pair in range(6)]
    assert coats == ["Paint", "Tape", "Paint", "Paint", "Paint", "Paint"]
    # One that widens is written as it is.
    assert _wide_end_last(turned) is turned


def test_a_cutter_that_narrows_removes_what_it_did(tmp_path: Path) -> None:
    """A cone 0.6 wide at the bottom and 0.2 at the top, through a panel half way."""
    panel = GeometryItem(
        "P", Rectangle((0.0, 0.0, 0.5), (2.0, 0.0, 0.5), (0.0, 2.0, 0.5)), ThermalMesh()
    )
    tool = GeometryItem(
        "T",
        Cone((1.0, 1.0, 0.0), (1.0, 1.0, 1.0), (2.0, 1.0, 0.0), 0.6, 0.2, 0.0, 2.0 * math.pi),
        ThermalMesh(),
    )
    model = GeometryModel("M")
    model.add(panel - tool)
    path = tmp_path / "written.erg"
    model.io.write_esatan_erg(path, name="M", on_diagnostic=lambda _note: None)
    for each in (model, read(path)):
        area = float(np.sum(mesh_ops.compute_areas(each.mesh)))
        assert area == pytest.approx(4.0 - math.pi * 0.4**2, rel=5e-3)


def test_a_shell_coordinate_primitive_keeps_its_radius(tmp_path: Path) -> None:
    """These carry a unit datum and a separate radius; measuring the frame is wrong."""
    body = (
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.1, hmax = 0.3, "
        "opt1 = Paint, opt2 = Paint);\nM = C;\n"
    )
    _, second = round_trip(tmp_path, body)
    assert shape(items(second)["C"], pcc.gmm.Cylinder).radius == pytest.approx(
        0.1, rel=FORMAT_PRECISION
    )


def test_a_placement_is_carried_into_the_points(tmp_path: Path) -> None:
    """Nothing writes ROTATE or TRANSLATE, so the transform must be baked in."""
    body = (
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 2.0, "
        "opt1 = Paint, opt2 = Paint);\n"
        "R = ROTATE(object_name = R, z_ang = 90.0);\n"
        "R = TRANSLATE(object_name = R, x_dist = 5.0);\nM = R;\n"
    )
    first, second = round_trip(tmp_path, body)
    before = np.asarray(shape(items(first)["R"], pcc.gmm.Rectangle).p2)
    before_world = np.asarray(items(first)["R"].transform.apply(before))
    after = np.asarray(shape(items(second)["R"], pcc.gmm.Rectangle).p2)
    after_world = np.asarray(items(second)["R"].transform.apply(after))
    assert after_world == pytest.approx(before_world, abs=1e-7)


# -- structure survives ----------------------------------------------------


def test_a_group_of_one_is_written_as_a_combination_not_an_alias(tmp_path: Path) -> None:
    """`A = B;` would give one object two names, and both would attach as roots."""
    body = (
        "GEOMETRY T;\nT = SHELL_TRIANGLE(point1 = [0,0,0], point2 = [1,0,0], "
        "point3 = [0,1,0], opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY S;\nS = SINGLE_COMBINATION(geometry = T);\n"
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        "opt1 = Paint, opt2 = Paint);\nM = S + R;\n"
    )
    source = tmp_path / "source.erg"
    source.write_text(f"BEGIN_MODEL M\n{_PAINT}{body}\nEND_MODEL\n", encoding="utf-8")
    out = tmp_path / "written.erg"
    read(source).io.write_esatan_erg(out, name="M", on_diagnostic=lambda _note: None)
    assert "SINGLE_COMBINATION" in out.read_text(encoding="utf-8")

    again = read(out, "BACK")
    assert isinstance(again.get_group("S"), GeometryGroup)


def test_a_cut_survives_with_its_cutters(tmp_path: Path) -> None:
    body = (
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmin = -2.0, xmax = 2.0, ymin = -2.0, "
        "ymax = 2.0, opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.5, hmin = -1.0, hmax = 1.0, "
        "sense = -1, opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY X;\nX = P - C;\nM = X;\n"
    )
    _, second = round_trip(tmp_path, body)
    # Walked rather than looked up: `get_group` does not return a cut group.
    cut = next(iter(second.children))
    assert isinstance(cut, GeometryGroupCutted)
    assert cut.name == "X"
    assert [c.name for c in cut.cutters] == ["C"]


def test_a_cut_with_several_targets_survives_as_one_expression(tmp_path: Path) -> None:
    """A cut group of several targets is written ``A + B - C`` and read back as one.

    The writer always joined the targets with ``+``, so this is the expression it
    has been emitting all along; the reader used to refuse it, which left pycanha
    writing a file it could not read. The round trip is what holds the two
    together.
    """
    body = (
        "GEOMETRY A;\nA = SHELL_SCS_RECTANGLE(xmin = -2.0, xmax = 2.0, ymin = -2.0, "
        "ymax = 2.0, opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY B;\nB = SHELL_SCS_RECTANGLE(xmin = -2.0, xmax = 2.0, ymin = -2.0, "
        "ymax = 2.0, opt1 = Paint, opt2 = Paint);\n"
        "B = TRANSLATE(object_name = B, z_dist = 1.0);\n"
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.5, hmin = -1.0, hmax = 1.0, "
        "sense = -1, opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY X;\nX = A + B - C;\nM = X;\n"
    )
    first, second = round_trip(tmp_path, body)
    for model in (first, second):
        cut = next(iter(model.children))
        assert isinstance(cut, GeometryGroupCutted)
        assert [target.name for target in cut.targets] == ["A", "B"]
        assert [cutter.name for cutter in cut.cutters] == ["C"]
    assert mesh_ops.compute_areas(second.children[0].mesh).sum() == pytest.approx(
        float(mesh_ops.compute_areas(first.children[0].mesh).sum()), rel=1e-6
    )


def test_a_cut_that_keeps_the_inside_is_written_as_one(tmp_path: Path) -> None:
    """Every cutter was written as one that cuts a hole, so a disc came back as a drilled plate."""
    body = (
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmin = -2.0, xmax = 2.0, ymin = -2.0, "
        "ymax = 2.0, opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.5, hmin = -1.0, hmax = 1.0, "
        "sense = 1, opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY D;\nD = SHELL_SCS_CYLINDER(radius = 0.2, hmin = -1.0, hmax = 1.0, "
        "sense = -1, opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY X;\nX = P - C - D;\nM = X;\n"
    )
    for model in round_trip(tmp_path, body):
        cut = next(iter(model.children))
        assert isinstance(cut, GeometryGroupCutted)
        assert [cutter.name for cutter in cut.cutters] == ["C", "D"]
        assert list(cut.cut_senses) == [CutSense.KEEP_INSIDE, CutSense.KEEP_OUTSIDE]
        area = float(mesh_ops.compute_areas(cut.mesh).sum())
        assert area == pytest.approx(math.pi * (0.5**2 - 0.2**2), rel=2e-2)


def test_a_cutter_is_written_with_the_sense_that_removes_material(tmp_path: Path) -> None:
    """The format's default keeps what the cutter encloses, so a hole has to say it is one."""
    body = (
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmin = -2.0, xmax = 2.0, ymin = -2.0, "
        "ymax = 2.0, opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.5, hmin = -1.0, hmax = 1.0, "
        "sense = -1, opt1 = Paint, opt2 = Paint);\n"
        "GEOMETRY X;\nX = P - C;\nM = X;\n"
    )
    source = tmp_path / "source.erg"
    source.write_text(f"BEGIN_MODEL M\n{_PAINT}{body}\nEND_MODEL\n", encoding="utf-8")
    out = tmp_path / "written.erg"
    read(source).io.write_esatan_erg(out, name="M", on_diagnostic=lambda _note: None)
    assert "sense = -1" in out.read_text(encoding="utf-8")

    again = GeometryModel("BACK")
    diagnostics = again.io.read_esatan_erg(out, on_diagnostic=lambda _note: None)
    assert "ERG_CUTTER_SENSE" not in diagnostics.codes()


#: A 4 x 4 plate with a prism straddling it, base triangle 2 x 2 at the corner.
PLATE_AND_PRISM = (
    "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 4.0, ymax = 4.0, "
    "opt1 = Paint, opt2 = Paint);\n"
    "GEOMETRY T;\nT = SHELL_TRIANGULAR_PRISM(\n"
    "    point1 = [1.0, 1.0, -1.0],\n"
    "    point2 = [3.0, 1.0, -1.0],\n"
    "    point3 = [1.0, 3.0, -1.0],\n"
    "    point4 = [1.0, 1.0, 1.0],\n"
    "    sense = -1);\n"
    "GEOMETRY X;\nX = P - T;\nM = X;\n"
)


def test_a_prism_cutter_is_written_as_the_four_points_that_define_it(tmp_path: Path) -> None:
    """A prism is the one solid whose points are simply the primitive's own.

    A box has to be taken apart into a corner and three edges before it can be
    written, and put back together on the way in; a prism carries its four
    corners in the model frame either way.  So the points in the file are the
    points in the model, and anything else means the frame was applied twice or
    not at all.
    """
    source = tmp_path / "source.erg"
    source.write_text(f"BEGIN_MODEL M\n{_PAINT}{PLATE_AND_PRISM}\nEND_MODEL\n", encoding="utf-8")
    out = tmp_path / "written.erg"
    diagnostics = read(source).io.write_esatan_erg(out, name="M", on_diagnostic=lambda _note: None)
    assert "ERG_WRITE_UNSUPPORTED_PRIMITIVE" not in diagnostics.codes()

    text = out.read_text(encoding="utf-8")
    assert "SHELL_TRIANGULAR_PRISM" in text
    for corner in ("[1.0, 1.0, -1.0]", "[3.0, 1.0, -1.0]", "[1.0, 3.0, -1.0]", "[1.0, 1.0, 1.0]"):
        assert corner in text, corner
    # Written as a tool, not as geometry: the default sense keeps what the
    # cutter encloses, and reading that back is refused.
    assert "sense = -1" in text


def test_a_prism_cutter_removes_the_same_material_after_a_round_trip(tmp_path: Path) -> None:
    """The corner *order* is the prism's orientation, and only area shows it.

    Reordering the base corners describes a prism extruded the other way, which
    reads back from the same four points and cuts nothing where this one cuts.
    A 4 x 4 plate less the base triangle's 2 is 14 either way round.
    """
    first, second = round_trip(tmp_path, PLATE_AND_PRISM)
    cut = next(iter(second.children))
    assert isinstance(cut, GeometryGroupCutted)
    tool = cut.cutters[0]
    assert isinstance(tool.primitive, pcc.gmm.TriangularPrism)

    before = float(mesh_ops.compute_areas(first.get_cut_group("X").mesh).sum())
    after = float(mesh_ops.compute_areas(cut.mesh).sum())
    assert before == pytest.approx(4.0 * 4.0 - 0.5 * 2.0 * 2.0)
    assert after == pytest.approx(before, rel=FORMAT_PRECISION)


def corner(*values: float) -> np.ndarray:
    return np.ascontiguousarray(np.array(values, dtype=np.float64))


def test_a_prism_that_leans_is_straightened_and_said_so(tmp_path: Path) -> None:
    """The format's prism is right, so a leaning one cannot be written as it is.

    A ``TriangularPrism`` takes any fourth point that leaves the base plane; the
    format takes only the height along the base's own normal.  Written out
    unchanged the file reads back as a straighter solid -- walls in different
    places and a third more area -- with nothing saying so.

    The height is the component along the normal, not the length of the leaning
    edge: a unit right triangle raised 1.0 while sliding 1.0 sideways is a prism
    1.0 tall, so the fourth corner comes back at the top of the normal.
    """
    prism = pcc.gmm.TriangularPrism(
        corner(0.0, 0.0, 0.0), corner(1.0, 0.0, 0.0), corner(0.0, 1.0, 0.0), corner(0.6, 0.8, 1.0)
    )
    plate = GeometryItem(
        "P",
        pcc.gmm.Rectangle(corner(-2.0, -2.0, 0.5), corner(2.0, -2.0, 0.5), corner(-2.0, 2.0, 0.5)),
        ThermalMesh(),
    )
    model = GeometryModel("LEAN")
    model.add(GeometryGroupCutted("X", [plate], [GeometryItem("T", prism, ThermalMesh())]))

    out = tmp_path / "leaning.erg"
    diagnostics = model.io.write_esatan_erg(out, name="LEAN", on_diagnostic=lambda _note: None)
    straightened = [note for note in diagnostics if note.code == "ERG_WRITE_STRAIGHTENED_PRISM"]
    assert len(straightened) == 1

    cut = next(iter(read(out, "BACK").children))
    assert isinstance(cut, GeometryGroupCutted)
    tool = shape(cut.cutters[0], pcc.gmm.TriangularPrism)
    assert list(tool.p4) == pytest.approx([0.0, 0.0, 1.0])


def test_a_right_prism_is_written_without_a_word(tmp_path: Path) -> None:
    """The mirror: straightening is reported only where it actually happens."""
    source = tmp_path / "source.erg"
    source.write_text(f"BEGIN_MODEL M\n{_PAINT}{PLATE_AND_PRISM}\nEND_MODEL\n", encoding="utf-8")
    diagnostics = read(source).io.write_esatan_erg(
        tmp_path / "written.erg", name="M", on_diagnostic=lambda _note: None
    )
    assert "ERG_WRITE_STRAIGHTENED_PRISM" not in diagnostics.codes()


# -- attributes survive ----------------------------------------------------


def test_node_numbering_survives(tmp_path: Path) -> None:
    body = (
        "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 1.0, hmax = 1.0, nodes1 = 2, "
        "nodes2 = 3, nbase1 = 100, ndelta1 = 1, nbase2 = 500, ndelta2 = 2, "
        "opt1 = Paint, opt2 = Paint);\nM = C;\n"
    )
    _, second = round_trip(tmp_path, body)
    mesh = items(second)["C"].thermal_mesh
    assert (mesh.node1_start, mesh.node1_step) == (100, 1)
    assert (mesh.node2_start, mesh.node2_step) == (500, 2)
    assert [[mesh.node_of(i, j, 1) for j in range(3)] for i in range(2)] == [
        [100, 102, 104],
        [101, 103, 105],
    ]


def test_a_step_along_each_direction_survives(tmp_path: Path) -> None:
    """The second direction's was left out: nodes 110 and 111 came back as 12 and 13."""
    body = (
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nodes1 = 2, nodes2 = 2, "
        "nbase1 = 10, ndelta1_1 = 1, ndelta1_2 = 100, nbase2 = 500, ndelta2 = 3, "
        "opt1 = Paint, opt2 = Paint);\nM = R;\n"
    )
    for model in round_trip(tmp_path, body):
        mesh = items(model)["R"].thermal_mesh
        assert [[mesh.node_of(i, j, 1) for i in range(2)] for j in range(2)] == [
            [10, 11],
            [110, 111],
        ]
        assert [[mesh.node_of(i, j, 2) for i in range(2)] for j in range(2)] == [
            [500, 503],
            [506, 509],
        ]


def test_the_optical_set_of_a_face_survives(tmp_path: Path) -> None:
    """Only the side's was written, and the face came back painted like the rest."""
    body = (
        "OPTICAL Gold;\nDEFINE_OPTICAL (optical = Gold, ir_emiss = 0.03, solar_absorb = 0.25);\n"
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 0.9, ymax = 0.4, nodes1 = 3, nodes2 = 2, "
        "nbase1 = 1, nbase2 = 11, opt1 = Paint, opt2 = Paint);\n"
        "DEFINE_GEOMETRY_ATTRIBUTES(geometry = R, faces = {2, 5, 11}, optical = Gold);\nM = R;\n"
    )
    gold = {(0, 2), (2, 1), (5, 1)}
    for model in round_trip(tmp_path, body):
        mesh = items(model)["R"].thermal_mesh
        for face_pair in range(6):
            for side in (1, 2):
                optical = mesh.get_face_optical(face_pair, side)
                assert optical is not None
                assert optical.name == ("Gold" if (face_pair, side) in gold else "Paint")
        gold_set = mesh.get_face_optical(0, 2)
        assert gold_set is not None
        assert gold_set.th_optical_properties[0] == pytest.approx(0.03)


def test_a_non_uniform_mesh_survives_as_explicit_positions(tmp_path: Path) -> None:
    body = (
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        'meshType1 = "regular", nodes1 = 3, ratio1 = 2.0, '
        "opt1 = Paint, opt2 = Paint);\nM = R;\n"
    )
    first, second = round_trip(tmp_path, body)
    before = list(items(first)["R"].thermal_mesh.dir1_mesh)
    after = list(items(second)["R"].thermal_mesh.dir1_mesh)
    assert after == pytest.approx(before, abs=1e-7)


def test_a_dual_composition_keeps_the_two_sides_apart(tmp_path: Path) -> None:
    body = (
        "BULK Alu;\nAlu = [2700.0, 900.0, 160.0];\n"
        "BULK Steel;\nSteel = [7900.0, 500.0, 15.0];\n"
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        'composition = "DUAL", bulk1 = Alu, thick1 = 0.001, bulk2 = Steel, '
        "thick2 = 0.003, opt1 = Paint, opt2 = Paint);\nM = R;\n"
    )
    _, second = round_trip(tmp_path, body)
    mesh = items(second)["R"].thermal_mesh
    assert (mesh.side1_thick, mesh.side2_thick) == pytest.approx((0.001, 0.003))
    assert mesh.side1_material.name == "Alu"
    assert mesh.side2_material.name == "Steel"


def test_a_single_thickness_survives_being_halved_and_put_back(tmp_path: Path) -> None:
    """Reading splits one thickness across two sides; writing has to undo that."""
    body = (
        "BULK Alu;\nAlu = [2700.0, 900.0, 160.0];\n"
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        "bulk = Alu, thick = 0.004, opt1 = Paint, opt2 = Paint);\nM = R;\n"
    )
    _, second = round_trip(tmp_path, body)
    mesh = items(second)["R"].thermal_mesh
    assert (mesh.side1_thick, mesh.side2_thick) == pytest.approx((0.002, 0.002))


def test_an_inactive_side_stays_inactive(tmp_path: Path) -> None:
    body = (
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        'side2 = "Inactive", opt1 = Paint, opt2 = Paint);\nM = R;\n'
    )
    _, second = round_trip(tmp_path, body)
    mesh = items(second)["R"].thermal_mesh
    assert mesh.radiative_active_side is ActiveSide.SIDE1
    assert mesh.conductive_active_side is ActiveSide.SIDE1


@pytest.mark.parametrize(
    ("activity", "radiative", "conductive"),
    [
        ("Active", True, True),
        ("Inactive", False, False),
        ("Radiative", True, False),
        ("Conductive", False, True),
    ],
)
def test_every_activity_survives_a_round_trip(
    tmp_path: Path, activity: str, radiative: bool, conductive: bool
) -> None:
    """All four ESATAN activities, out and back unchanged.

    A mesh holds one activity per calculation, so each of the four is a state
    the model can be in -- and the word it was written from is the word it
    comes back as.
    """
    body = (
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        f'side1 = "{activity}", side2 = "Active", opt1 = Paint, opt2 = Paint);\nM = R;\n'
    )
    first, second = round_trip(tmp_path, body)
    for model in (first, second):
        mesh = items(model)["R"].thermal_mesh
        assert mesh.is_radiative_active(1) is radiative
        assert mesh.is_conductive_active(1) is conductive
        # The other side is "Active" throughout, so a selector that had
        # collapsed the two calculations into one would show up here.
        assert mesh.is_radiative_active(2) is True
        assert mesh.is_conductive_active(2) is True
    written = (tmp_path / "written.erg").read_text(encoding="utf-8")
    assert f'side1 = "{activity}"' in written


# -- the whole feature model ----------------------------------------------


def test_the_feature_model_survives_a_write_intact() -> None:
    """Every item, every area: the broadest statement available without ESATAN."""
    source = FEATURES
    first = read(source, "FEATURES")

    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "written.erg"
        diagnostics = first.io.write_esatan_erg(
            out, name="WRITTEN", on_diagnostic=lambda _note: None
        )
        second = read(out, "BACK")

    # What the file does not carry: the palette name of a colour, and the table
    # of a conductivity over the temperature.
    assert diagnostics.codes() <= {"ERG_WRITE_NO_COLOUR", "ERG_WRITE_TABLE"}

    before, after = items(first), items(second)
    assert set(before) == set(after)
    for name, item in before.items():
        is_cone = type(item.primitive).__name__ == "Cone"
        assert after[name].primitive.surface_area() == pytest.approx(
            item.primitive.surface_area(),
            rel=CONE_PRECISION if is_cone else FORMAT_PRECISION,
        ), name


def test_what_the_file_cannot_carry_is_named(tmp_path: Path) -> None:
    """A lumped solid's volume nodes and a bulk's temperature tables stay behind."""
    bulk = pcc.gmm.BulkMaterial("B", 2700.0, 120.0, 900.0)
    bulk.conductivity_table = "K_OF_T"
    solid = pcc.gmm.LumpedSolid.box(
        "BLOCK",
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        [1, 1, 1],
        100,
        1,
        bulk,
    )
    model = GeometryModel("M")
    model.add(solid.surface_group())
    model.add_lumped_solid(solid)
    path = tmp_path / "written.erg"
    notes = {note.code: note.message for note in model.io.write_esatan_erg(path)}
    assert "'BLOCK'" in notes["ERG_WRITE_LUMPED_SOLID"]
    assert "K_OF_T" in notes["ERG_WRITE_TABLE"]


@pytest.mark.parametrize("table", ["emissivity_ir_table", "absorptivity_solar_table"])
def test_the_temperature_table_of_an_optical_is_named(tmp_path: Path, table: str) -> None:
    paint = pcc.gmm.OpticalMaterial("PAINT", 0.9, 0.2)
    setattr(paint, table, "E_OF_T")
    mesh = pcc.gmm.ThermalMesh()
    mesh.side1_optical = paint
    model = GeometryModel("M")
    corners = [np.array(point) for point in ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])]
    model.add(pcc.gmm.GeometryItem("PLATE", pcc.gmm.Rectangle(*corners), mesh))
    notes = {note.code: note.message for note in model.io.write_esatan_erg(tmp_path / "out.erg")}
    assert "'PAINT'" in notes["ERG_WRITE_TABLE"]
    assert "E_OF_T" in notes["ERG_WRITE_TABLE"]
