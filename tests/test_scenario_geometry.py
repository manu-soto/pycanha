"""The geometry of the thermal model in the file of a scenario."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha import gmm
from pycanha import scenario as sc
from pycanha.scenario import _geometry
from pycanha.tmm import ThermalMathematicalModel, keys

if TYPE_CHECKING:
    from collections.abc import Callable

DATA = Path(__file__).parent / "data" / "esatan"
THIRD = 1.0 / 3.0
#: How many settings each class of the core has.
SETTINGS = {
    pcc.gmm.Triangle: 3,
    pcc.gmm.Rectangle: 3,
    pcc.gmm.Quadrilateral: 4,
    pcc.gmm.Disc: 7,
    pcc.gmm.Cylinder: 6,
    pcc.gmm.Cone: 7,
    pcc.gmm.Sphere: 8,
    pcc.gmm.Paraboloid: 6,
    pcc.gmm.Cube: 3,
    pcc.gmm.TriangularPrism: 4,
    pcc.gmm.ThermalMesh: 21,
    pcc.gmm.BulkMaterial: 6,
    pcc.gmm.OpticalMaterial: 4,
    pcc.gmm.CoordinateTransformation: 2,
    pcc.gmm.MeshOptions: 1,
    pcc.gmm.NonGeometricNode: 7,
    pcc.gmm.EdgeInterface: 5,
    pcc.gmm.LumpedSolid: 3,
}
#: What two geometries that are the same do not share, and what is compared on its own.
NOT_COMPARED = {"id", "mesh", "root_group_mesh", "owning_model"}


def _plate(first_node: int = -1, **settings: Any) -> gmm.ThermalMesh:
    mesh = gmm.ThermalMesh([0.0, THIRD, 1.0], [0.0, 0.5, 1.0])
    for name, value in ({"node1_start": first_node, "node1_step": 1} | settings).items():
        setattr(mesh, name, value)
    return mesh


def _model() -> pc.ThermalModel:
    """A model with something of every kind that a geometry has."""
    model = pc.ThermalModel("sat", ThermalMathematicalModel("sat"), gmm.GeometryModel("Shape"))
    scene = model.gmm
    scene.default_mesh_options = gmm.MeshOptions(2e-3)
    aluminium = gmm.BulkMaterial("aluminium", 2700.0, 150.0 + THIRD, 900.0)
    aluminium.conductivity_table, aluminium.specific_heat_table = "k_al", "c_al"
    steel = gmm.BulkMaterial("steel", 7800.0, 15.0, 500.0)
    paint = gmm.OpticalMaterial("paint", [0.88, 0.0, 0.0, 0.2 + 0.1, 0.05, 0.0])
    paint.emissivity_ir_table, paint.absorptivity_solar_table = "eps_paint", "alpha_paint"
    # Another one with the same name.
    worn = gmm.OpticalMaterial("paint", 0.8, 0.5)
    sides = {"side1_material": aluminium, "side1_optical": paint, "side2_optical": worn}

    panel = _plate(
        100,
        **sides,
        side2_material=aluminium,
        side1_thick=1e-3,
        side2_thick=2e-3,
        through_emittance=-0.0,
        node1_step=2,
        node1_dir2_step=-7,
        node2_start=200,
        node2_step=1,
        node2_dir2_step=40,
        side1_color=gmm.Color(1, 2, 3),
        side2_color=gmm.Color("RED"),
        conductive_active_side=gmm.ActiveSide.SIDE1,
        through_thickness=gmm.ThroughThickness.EFFECTIVE,
        through_conductance=12.5,
    )
    # One is that of its side, which it keeps when the side changes.
    panel.set_face_optical(0, 1, paint)
    panel.set_face_optical(3, 1, worn)
    panel.set_face_optical(2, 2, paint)
    plate = gmm.GeometryItem("Plate", gmm.Rectangle((0, 0, 0), (THIRD, 0, 0), (0, 2, 0)), panel)
    turn = gmm.CoordinateTransformation.from_euler((0.1, THIRD, -2.0), (0.3, 0.2, 0.1))

    def point(*xyz: float) -> tuple[float, ...]:
        return tuple(x + 3.0 for x in xyz)

    axis = (point(0, 0, 0), point(0, 0, 1), point(1, 0, 0))
    shapes = [
        gmm.Triangle(*axis),
        gmm.Quadrilateral((0, 0, 9), (1, 0, 9), (1.5, 1, 9), (0, 1, 9)),
        gmm.Disc(*axis, 0.1, 0.5, 0.0, 3.0),
        gmm.Cylinder(*axis, 0.5, 0.1, 2.0),
        gmm.Cone(*axis, 0.5, 0.2, 0.0, 6.0),
        gmm.Sphere(*axis, 0.5, -0.4, 0.3, 0.0, 6.0),
        gmm.Paraboloid(*axis, 0.5, 0.0, 6.0),
    ]
    curved = [
        gmm.GeometryItem(f"shape{i}", shape, _plate(1000 + 10 * i, **sides), turn)
        for i, shape in enumerate(shapes)
    ]
    curved[2].mesh_options_override = gmm.MeshOptions(5e-4)
    scene.add(gmm.GeometryGroup("Outer", [gmm.GeometryGroup("inner", curved), plate], turn))

    full = 2.0 * np.pi
    cut = gmm.GeometryGroupCutted(
        "holes",
        [
            gmm.GeometryItem(
                "wall", gmm.Rectangle((0, 0, 0), (2, 0, 0), (0, 2, 0)), _plate(500, **sides)
            )
        ],
        [
            gmm.GeometryItem(
                "hole", gmm.Cylinder((1, 1, -1), (1, 1, 1), (2, 1, -1), 0.2, 0, full), _plate()
            ),
            gmm.GeometryItem(
                "window", gmm.Cube((1, 1, 0), (1.9, 1.9, 1), (0.9, 0.1, 0.2, 0.3)), _plate()
            ),
        ],
        cut_senses=[gmm.CutSense.KEEP_OUTSIDE, gmm.CutSense.KEEP_INSIDE],
    )
    prism = gmm.TriangularPrism((0, 0, -1), (0.4, 0, -1), (0, 0.4, -1), (0, 0, 1))
    again = gmm.GeometryGroupCutted(
        "cut_again", [cut], [gmm.GeometryItem("corner", prism, _plate())], turn
    )
    scene.add(again)
    # It takes a name.
    scene.add(gmm.GeometryItem("", gmm.Triangle((0, 0, 5), (1, 0, 5), (0, 1, 5)), _plate(600)))

    box = gmm.LumpedSolid.box(
        "block", (0, 0, 20), (1, 0, 20), (0, 1, 20), (0, 0, 21), [2, 1, 3], 2000, 1, steel
    )
    box.frame = "block_faces"
    sector = gmm.LumpedSolid.cylinder(
        "rod", (5, 0, 0), (5, 0, 1), (6, 0, 0), [4, 2, 2], 3000, 2, aluminium, (5, THIRD, 0)
    )
    sector.section_divisions = 12
    whole = gmm.LumpedSolid.cylinder(
        "bar", (9, 0, 0), (9, 0, 1), (9.5, 0, 0), [3, 1, 1], 4000, 1, steel
    )
    for solid in (box, sector, whole):
        scene.add_lumped_solid(solid)
        scene.add(solid.surface_group(paint))
    scene.add_non_geometric_node(gmm.NonGeometricNode("unit", 700, capacitance=THIRD, label="ñ"))
    scene.add_non_geometric_node(
        gmm.NonGeometricNode("tank", 701, volume=0.02, bulk=steel, position=(1, 2, THIRD))
    )
    scene.add_edge_interface(gmm.EdgeInterface("weld", "Plate", "wall", (0, 0, 0), (0, 2, 0)))
    for name in ("k_al", "c_al"):
        x, y = np.array([100.0, 300.0 + THIRD]), np.array([100.0, 160.0])
        scene.set_temperature_table(
            name,
            pcc.tmm.LookupTable1D(
                x, y, pcc.tmm.InterpolationMethod.LINEAR, pcc.tmm.ExtrapolationMethod.CONSTANT
            ),
        )
    scene.root_group.transform = gmm.CoordinateTransformation.from_translation((0, 0, THIRD))
    return model


def _saved(model: Any, tmp_path: Path) -> pc.ThermalModel:
    assert sc.Scenario().save(tmp_path / "case.json", model) == ()
    return sc.load_model(tmp_path / "case.json")


def _change(path: Path, change: Callable[[dict[str, Any]], object]) -> None:
    saved = json.loads(path.read_text(encoding="utf-8"))
    change(saved)
    path.write_text(json.dumps(saved), encoding="utf-8")


def _properties(kind: type) -> list[str]:
    found = [name for name in dir(kind) if isinstance(getattr(kind, name), property)]
    return [name for name in found if name not in NOT_COMPARED and name != "io"]


def _core_class(item: object) -> type:
    return next(k for k in type(item).__mro__ if k.__module__.startswith("pycanha_core"))


class _Same:
    """Compares everything that the core says of two geometries, to the last digit."""

    def __init__(self) -> None:
        self.pairs: dict[int, Any] = {}

    def __call__(self, one: Any, other: Any, where: str = "gmm") -> None:
        if isinstance(one, list | tuple):
            assert len(one) == len(other), where
            for i, (a, b) in enumerate(zip(one, other, strict=True)):
                self(a, b, f"{where}[{i}]")
        elif isinstance(one, dict):
            assert one.keys() == other.keys(), where
            self(list(one.values()), list(other.values()), where)
        elif isinstance(one, np.ndarray):
            np.testing.assert_array_equal(other, one, err_msg=where)
        elif isinstance(one, float):
            # Its text tells -0.0 from 0.0, and that of a number that is none is the same.
            assert repr(other) == repr(one), where
        elif one is None or isinstance(one, bool | int | str | Enum):
            assert other == one, where
        else:
            assert _core_class(other) is _core_class(one), where
            if isinstance(one, pcc.gmm.BulkMaterial | pcc.gmm.OpticalMaterial):
                # What shares a material still does, and nothing else.
                assert self.pairs.setdefault(id(one), other) is other, where
                assert self.pairs.setdefault(id(other), one) is one, where
            for name in _properties(type(one)):
                self(getattr(one, name), getattr(other, name), f"{where}.{name}")
            if isinstance(one, pcc.gmm.ThermalMesh):
                self(_face_opticals(one), _face_opticals(other), f"{where}.faces")


def _face_opticals(mesh: pcc.gmm.ThermalMesh) -> list[Any]:
    return [
        mesh.get_face_optical(pair, side) for pair in range(mesh.num_face_pairs) for side in (1, 2)
    ]


def _check_same(one: Any, other: Any) -> None:
    _Same()(one, other)
    assert other.format_tree().splitlines() == gmm.GeometryModel.format_tree(one).splitlines()
    for mesh in ("mesh", "root_group_mesh"):
        ours, theirs = getattr(one, mesh), getattr(other, mesh)
        for name in ("vertices", "triangles", "face_ids", "node_numbers"):
            np.testing.assert_array_equal(getattr(theirs, name), getattr(ours, name))
        assert [r[1:] for r in theirs.primitives] == [r[1:] for r in ours.primitives]


def test_everything_comes_back(tmp_path: Path) -> None:
    model = _model()
    loaded = _saved(model, tmp_path)
    assert (loaded.name, loaded.gmm.name) == ("sat", "Shape")
    _check_same(model.gmm, loaded.gmm)
    # Those of the core and those that this package adds.
    assert {type(g) for g in loaded.gmm.children_recursive()} == {
        gmm.GeometryItem,
        gmm.GeometryGroup,
        gmm.GeometryGroupCutted,
    }
    loaded.gmm.get_item("plate").thermal_mesh.side1_material.density = 1.0
    assert loaded.gmm.get_item("shape0").thermal_mesh.side1_material.density == 1.0


def test_it_saves_the_same_again(tmp_path: Path) -> None:
    path = tmp_path / "case.json"
    loaded = _saved(_model(), tmp_path)
    before = path.read_bytes()
    sc.Scenario().save(path, loaded)
    assert path.read_bytes() == before


def test_a_face_keeps_its_optical_when_its_side_changes(tmp_path: Path) -> None:
    mesh = _saved(_model(), tmp_path).gmm.get_item("plate").thermal_mesh
    assert mesh.num_face_opticals == 3
    paint = mesh.side1_optical
    mesh.side1_optical = None
    assert mesh.get_face_optical(0, 1) is paint
    assert mesh.get_face_optical(1, 1) is None


def test_the_network_built_from_it_is_the_same(tmp_path: Path) -> None:
    """Also when it is built again over the nodes in the file, which it knows as its own."""
    model = _model()
    path = tmp_path / "case.json"
    sc.Scenario().save(path, model)
    fresh = sc.load_model(path)
    model.build_tmm_from_gmm()
    fresh.build_tmm_from_gmm()
    again = _saved(model, tmp_path)
    report = again.build_tmm_from_gmm()
    assert report.existing.in_place
    for other in (fresh, again):
        assert other.tmm.nodes.num_nodes == model.tmm.nodes.num_nodes > 50
        for attribute in pcc.tmm.NodeAttribute.__members__.values():
            np.testing.assert_array_equal(
                other.tmm.nodes.get_values(attribute), model.tmm.nodes.get_values(attribute)
            )
        for name in ("conductive_couplings", "radiative_couplings"):
            ours, theirs = (keys.coupling_keys(getattr(m.tmm, name)) for m in (model, other))
            for one, two in zip(ours, theirs, strict=True):
                np.testing.assert_array_equal(two, one)


def test_what_a_raytracer_takes_is_the_same(tmp_path: Path) -> None:
    model = _model()
    loaded = _saved(model, tmp_path)
    ours, theirs = (m.gmm.material_table() for m in (model, loaded))
    _Same()(ours, theirs)
    for one, other in zip(
        model.gmm.mesh_parts(["Outer"]), loaded.gmm.mesh_parts(["Outer"]), strict=True
    ):
        np.testing.assert_array_equal(other.mesh.vertices, one.mesh.vertices)


@pytest.mark.parametrize("name", ["FEATURES.erg", "FEATURES.stp", "DISC/DISC.erg"])
def test_a_geometry_read_from_another_tool(tmp_path: Path, name: str) -> None:
    model = pc.ThermalModel("read")
    read = model.gmm.io.read_steptas if name.endswith("stp") else model.gmm.io.read_esatan_erg
    read(DATA / name)
    assert model.gmm.children
    _check_same(model.gmm, _saved(model, tmp_path).gmm)


def test_a_model_of_the_core(tmp_path: Path) -> None:
    model = _model().copy()
    assert type(model) is pcc.tmm.ThermalModel
    _check_same(model.gmm, _saved(model, tmp_path).gmm)


def _cubes() -> pc.ThermalModel:
    model = pc.ThermalModel("cubes")
    turns = [*np.random.default_rng(3).normal(size=(200, 4))]
    # Few quaternions give that of this one.
    turns.append(
        np.array(
            [-0.35540372569921813, 0.7245180384503283, -0.42698110024590125, -0.7731639359773783]
        )
    )
    for i, turn in enumerate(turns):
        cube = gmm.Cube((0, 0, 0), (1, 1, 1), turn)
        model.gmm.add(gmm.GeometryItem(f"cube{i}", cube, _plate()))
    return model


def test_the_orientation_of_a_cube_to_the_last_digit(tmp_path: Path) -> None:
    model = _cubes()
    _Same()(model.gmm, _saved(model, tmp_path).gmm)


def test_an_orientation_that_is_not_found_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_geometry, "_TRIES", 1)
    model = _cubes()
    said = sc.Scenario().save(tmp_path / "case.json", model)
    assert said[-1] == "the orientation of the cube cube200 to the last digit"
    loaded = sc.load_model(tmp_path / "case.json")
    changed = [
        f"the orientation of the cube {one.name} to the last digit"
        for one, other in zip(model.gmm.children, loaded.gmm.children, strict=True)
        if one.primitive.orientation.tolist() != other.primitive.orientation.tolist()
    ]
    assert changed == [*said]
    np.testing.assert_allclose(
        loaded.gmm.children[-1].primitive.orientation,
        model.gmm.children[-1].primitive.orientation,
        rtol=1e-15,
    )


def test_numbers_that_are_not_finite(tmp_path: Path) -> None:
    model = _model()
    plate = model.gmm.get_item("plate")
    plate.thermal_mesh.side1_material.density = np.inf
    plate.thermal_mesh.side1_material.conductivity = np.nan
    plate.primitive = gmm.Triangle((0, 0, np.nan), (1, 0, 0), (0, -np.inf, 0))
    _Same()(model.gmm, _saved(model, tmp_path).gmm)


def test_materials_without_a_name_or_with_the_same(tmp_path: Path) -> None:
    model = pc.ThermalModel("sat")
    for i, name in enumerate(["", "", "white", "white", "white (4)", "unnamed"]):
        optical = gmm.OpticalMaterial(name, 0.1 * i, 0.5)
        shape = gmm.Triangle((0, 0, 0), (1, 0, 0), (0, 1, 0))
        model.gmm.add(gmm.GeometryItem(f"item{i}", shape, _plate(side1_optical=optical)))
    _Same()(model.gmm, _saved(model, tmp_path).gmm)


def test_the_file_can_be_read_by_a_person(tmp_path: Path) -> None:
    path = tmp_path / "case.json"
    sc.Scenario().save(path, _model())
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["format_version"] == 2
    shape = saved["model"]["geometry"]
    assert shape["opticals"]["paint (2)"]["th_optical_properties"] == [0.8, 0, 0, 0.5, 0, 0]
    plate = shape["children"][0]["children"][1]
    assert plate["primitive"] == {
        "type": "Rectangle",
        "p1": [0.0, 0.0, 0.0],
        "p2": [THIRD, 0.0, 0.0],
        "p3": [0.0, 2.0, 0.0],
    }
    # What it does not say of its mesh is in that of the whole geometry.
    assert plate["thermal_mesh"]["side2_optical"] == "paint (2)"
    assert "radiative_active_side" not in plate["thermal_mesh"]
    assert shape["thermal_mesh"]["radiative_active_side"] == "BOTH"


def test_a_scenario_alone_or_with_a_network_has_the_first_version(tmp_path: Path) -> None:
    """Which a pycanha without the geometry reads."""
    for given in ((), (_model().tmm,)):
        sc.Scenario().save(tmp_path / "case.json", *given)
        saved = json.loads((tmp_path / "case.json").read_text(encoding="utf-8"))
        assert saved["format_version"] == 1


def test_a_file_from_before_the_geometry(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "case.json"
    model = _model()
    model.build_tmm_from_gmm()
    sc.Scenario().save(path, model)

    def as_before(saved: dict[str, Any]) -> None:
        saved["format_version"] = 1
        del saved["model"]["geometry"]
        saved["model"]["left_out"] = ["the geometry"]

    _change(path, as_before)
    loaded = sc.load_model(path)
    pc.log.flush()
    assert "does not have these of the model: the geometry" in caplog.text
    assert loaded.tmm.nodes.num_nodes == model.tmm.nodes.num_nodes
    assert (loaded.gmm.name, loaded.gmm.children) == ("sat", [])


def test_the_opticals_of_faces_that_are_no_longer_there(tmp_path: Path) -> None:
    model = _model()
    model.gmm.get_item("plate").thermal_mesh.dir2_mesh = [0.0, 1.0]
    (said,) = sc.Scenario().save(tmp_path / "case.json", model)
    assert said.startswith("the optical materials of the faces that Plate had before")
    mesh = sc.load_model(tmp_path / "case.json").gmm.get_item("plate").thermal_mesh
    assert mesh.num_face_opticals == 1
    mesh.side1_optical = None
    assert mesh.get_face_optical(0, 1).name == "paint"


def test_a_class_of_the_user_is_said(tmp_path: Path) -> None:
    class Panel(gmm.GeometryItem):
        pass

    class Tape(gmm.OpticalMaterial):
        pass

    model = pc.ThermalModel("sat")
    shape = gmm.Triangle((0, 0, 0), (1, 0, 0), (0, 1, 0))
    model.gmm.add(Panel("wing", shape, _plate(side1_optical=Tape("kapton", 0.7, 0.3))))
    assert sc.Scenario().save(tmp_path / "case.json", model) == (
        "that wing is of the class Panel, and not GeometryItem",
        "that kapton is of the class Tape, and not OpticalMaterial",
    )
    _Same()(model.gmm, sc.load_model(tmp_path / "case.json").gmm)


def test_there_is_nothing_else_in_a_geometry() -> None:
    """A core with something more fails here: the file has to keep it, or say that it does not.

    A new setting goes into the file on its own, but the files from before do not have it, and
    they are refused until they are read with what it was then.
    """
    core = pcc.gmm
    counted = {kind.__name__: len(_geometry._settings(kind)) for kind in SETTINGS}
    assert counted == {kind.__name__: number for kind, number in SETTINGS.items()}
    assert set(_properties(core.GeometryModel)) == {
        "children",
        "default_mesh_options",
        "edge_interfaces",
        "lumped_solids",
        "name",
        "non_geometric_nodes",
        "root_group",
        "temperature_tables",
    }
    assert set(_properties(core.GeometryItem)) == {
        "children",
        "mesh_options_override",
        "name",
        "primitive",
        "thermal_mesh",
        "transform",
    }
    assert set(_properties(core.GeometryGroupCutted)) == {
        "children",
        "cut_senses",
        "cutters",
        "name",
        "targets",
        "transform",
    }


def _without_a_name(model: pc.ThermalModel) -> None:
    model.gmm.rename("plate", "")


def _with_a_cutter_that_cuts_nothing(model: pc.ThermalModel) -> None:
    model.gmm.get_item("hole").primitive = gmm.Triangle((0, 0, 0), (1, 0, 0), (0, 1, 0))


def _with_an_item_in_two_groups(model: pc.ThermalModel) -> None:
    item = gmm.GeometryItem("", gmm.Triangle((0, 0, 0), (1, 0, 0), (0, 1, 0)), _plate())
    model.gmm.add(gmm.GeometryGroup("both", [gmm.GeometryGroup(n, [item]) for n in ("a", "b")]))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_without_a_name, "a geometry was renamed to an empty name"),
        (_with_a_cutter_that_cuts_nothing, "be read back: .*cutter primitive must be a closed"),
        (_with_an_item_in_two_groups, "be read back: .*'geo_1' already exists"),
    ],
)
def test_a_geometry_that_could_not_be_read(
    tmp_path: Path, change: Callable[[pc.ThermalModel], None], message: str
) -> None:
    model = _model()
    change(model)
    with pytest.raises(ValueError, match=message):
        sc.Scenario().save(tmp_path / "case.json", model)
    assert not list(tmp_path.iterdir())


def _plate_of(shape: dict[str, Any]) -> dict[str, Any]:
    plate: dict[str, Any] = shape["children"][0]["children"][1]
    return plate


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda g: g.pop("bulks"), "cannot be read: KeyError: 'bulks'"),
        (lambda g: g["opticals"].pop("paint"), "there is no paint in the opticals"),
        (lambda g: g["bulks"]["steel"].update(weight=1.0), "BulkMaterial has name.*, weight"),
        (lambda g: g["bulks"]["steel"].pop("density"), "one has name, conductivity"),
        (lambda g: g["bulks"]["steel"].update(density=True), "True is not a number"),
        (lambda g: g["bulks"]["steel"].update(density=None), "cannot be read: TypeError"),
        (lambda g: g["thermal_mesh"].pop("side1_thick"), "a ThermalMesh has dir1_mesh"),
        (lambda g: g["mesh_options"].clear(), "a MeshOptions has .*; this one has none"),
        (lambda g: g["children"][1].update(cut_senses=[]), "has 1 cutters and 0 cut_senses"),
        (lambda g: g["edge_interfaces"][0].pop("end"), "EdgeInterface has name, first, second"),
        (lambda g: g["children"].append(g["children"][0]), "name .* already exists"),
        (lambda g: _plate_of(g).update(type="Plane"), "Plate is a Plane, which this pycanha"),
        (lambda g: _plate_of(g).update(colour="red"), "Plate has colour, which it cannot have"),
        (lambda g: _plate_of(g)["primitive"].update(p4=[0, 0, 0]), "has p1, p2, p3, p4"),
        (lambda g: _plate_of(g)["primitive"].pop("p3"), "p3; this one has p1, p2"),
        (lambda g: _plate_of(g)["primitive"].update(p3=[0, 0, None]), "read: TypeError"),
        (lambda g: _plate_of(g)["primitive"].update(p3=[0, 0]), "cannot be read: TypeError"),
        (lambda g: _plate_of(g)["thermal_mesh"].update(side1_thick=-1.0), "must be >= 0"),
        (lambda g: _plate_of(g)["thermal_mesh"].update(dir1_mesh=[0, 2]), "Invalid ThermalMesh"),
        (lambda g: _plate_of(g)["face_opticals"].append([99, 1, "paint"]), "is out of range"),
        (lambda g: _plate_of(g)["face_opticals"].append([0, 1, "paint"]), "a face has two opt"),
        (lambda g: g["temperature_tables"].append(g["temperature_tables"][0]), "c_al is given"),
        (lambda g: g["lumped_solids"].append(g["lumped_solids"][0]), "'block' already exists"),
    ],
)
def test_a_file_changed_by_hand(
    tmp_path: Path, change: Callable[[dict[str, Any]], object], message: str
) -> None:
    path = tmp_path / "case.json"
    sc.Scenario().save(path, _model())
    _change(path, lambda saved: change(saved["model"]["geometry"]))
    with pytest.raises(ValueError, match=message):
        sc.load_model(path)


def test_a_file_that_lost_its_geometry(tmp_path: Path) -> None:
    path = tmp_path / "case.json"
    sc.Scenario().save(path, _model())
    _change(path, lambda saved: saved["model"].pop("geometry"))
    for read in (sc.load_model, sc.Scenario.load):
        with pytest.raises(ValueError, match="is format version 2 and has no geometry"):
            read(path)


def test_an_orientation_written_by_hand(tmp_path: Path) -> None:
    path = tmp_path / "case.json"
    sc.Scenario().save(path, _cubes())

    def turn(saved: dict[str, Any]) -> None:
        cube = saved["model"]["geometry"]["children"][0]["primitive"]
        cube["orientation"] = [0.7071, 0, 0, 0.7071]

    _change(path, turn)
    turned = sc.load_model(path).gmm.children[0].primitive.orientation
    np.testing.assert_allclose(turned, [np.sqrt(0.5), 0, 0, np.sqrt(0.5)], rtol=1e-15)
