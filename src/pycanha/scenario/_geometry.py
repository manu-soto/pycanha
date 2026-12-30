"""The geometry of a thermal model as the values of a JSON file, and back from them."""

from __future__ import annotations

import math
from enum import Enum
from functools import cache
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pycanha_core as pcc

from ..gmm import GeometryGroup, GeometryGroupCutted, GeometryItem, GeometryModel
from ._values import json_numbers, json_table, read_table

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import NDArray

#: The shapes an item may have, by name.
_PRIMITIVES: Final[dict[str, type]] = {
    kind.__name__: kind
    for kind in (
        pcc.gmm.Triangle,
        pcc.gmm.Rectangle,
        pcc.gmm.Quadrilateral,
        pcc.gmm.Disc,
        pcc.gmm.Cylinder,
        pcc.gmm.Cone,
        pcc.gmm.Sphere,
        pcc.gmm.Paraboloid,
        pcc.gmm.Cube,
        pcc.gmm.TriangularPrism,
    )
}
#: What the tree is made of; a geometry is of one of them.
_GEOMETRIES: Final[tuple[type, ...]] = (
    pcc.gmm.GeometryItem,
    pcc.gmm.GeometryGroupCutted,
    pcc.gmm.GeometryGroup,
)
#: The materials in the file. What has one gives its name there, so that two that share one still
#: do.
_MATERIALS: Final[dict[str, type]] = {
    "bulks": pcc.gmm.BulkMaterial,
    "opticals": pcc.gmm.OpticalMaterial,
}
#: The settings that are a material, and where it is.
_KEPT_IN: Final = {
    "bulk": "bulks",
    "side1_material": "bulks",
    "side2_material": "bulks",
    "side1_optical": "opticals",
    "side2_optical": "opticals",
}
#: Two of the th_optical_properties, by another name.
_REPEATED: Final = ("emissivity_ir", "absorptivity_solar")
#: How many quaternions to try for the orientation of a cube: one in a million needs more.
_TRIES: Final = 1 << 17
#: How far [-] a quaternion that is a unit one may come out from itself.
_ROUNDING: Final = 1e-15


@cache
def _settings(kind: type) -> tuple[str, ...]:
    """What can be set in an object of a class of the core, in the order it defines it."""
    return tuple(
        name
        for name, member in vars(kind).items()
        if isinstance(member, property) and member.fset is not None and name not in _REPEATED
    )


# ----------------------------------------------------------------------------- to the file


def encoded(gmm: pcc.gmm.GeometryModel) -> tuple[dict[str, Any], list[str]]:
    """Everything the file keeps of ``gmm``, and in words what it cannot."""
    saving = _Saving()
    tables = gmm.temperature_tables.items()
    rest = {
        "children": [saving.geometry(child) for child in gmm.children],
        "non_geometric_nodes": [
            saving.settings(pcc.gmm.NonGeometricNode, node) for node in gmm.non_geometric_nodes
        ],
        "edge_interfaces": [
            saving.settings(pcc.gmm.EdgeInterface, joint) for joint in gmm.edge_interfaces
        ],
        "lumped_solids": [saving.solid(solid) for solid in gmm.lumped_solids],
        "temperature_tables": [{"name": name, **json_table(table)} for name, table in tables],
    }
    head = {
        "name": gmm.name,
        "transform": saving.settings(pcc.gmm.CoordinateTransformation, gmm.root_group.transform),
        "mesh_options": saving.settings(pcc.gmm.MeshOptions, gmm.default_mesh_options),
        "thermal_mesh": saving.default_mesh,
    }
    materials = {
        where: {
            key: saving.settings(kind, material)
            for key, material in saving.materials[where].items()
        }
        for where, kind in _MATERIALS.items()
    }
    return head | materials | rest, saving.left_out


class _Saving:
    """What the objects of a geometry share while they are written."""

    def __init__(self) -> None:
        self.materials: dict[str, dict[str, Any]] = {where: {} for where in _MATERIALS}
        self.left_out: list[str] = []
        self._keys: dict[int, str] = {}
        self._unmoved = self.settings(
            pcc.gmm.CoordinateTransformation, pcc.gmm.CoordinateTransformation()
        )
        #: What an item leaves out of its thermal mesh.
        self.default_mesh = self.settings(pcc.gmm.ThermalMesh, pcc.gmm.ThermalMesh())

    def settings(self, kind: type, item: Any) -> dict[str, Any]:
        """Every setting of ``item``, an object of the class ``kind`` of the core."""
        return {name: self._value(name, getattr(item, name)) for name in _settings(kind)}

    def _value(self, name: str, value: Any) -> Any:
        if name in _KEPT_IN:
            return None if value is None else self._key(_KEPT_IN[name], value)
        if isinstance(value, np.ndarray | list):
            return json_numbers(np.asarray(value, dtype=np.float64))
        if isinstance(value, Enum):
            return value.name
        if isinstance(value, pcc.gmm.Color):
            return list(value.rgb)
        return repr(value) if isinstance(value, float) and not math.isfinite(value) else value

    def _changed(self, settings: Mapping[str, Any], usual: Mapping[str, Any]) -> dict[str, Any]:
        """The settings that are not the usual ones; -0.0 is not 0.0 here."""
        return {name: v for name, v in settings.items() if repr(v) != repr(usual[name])}

    def _check_class(self, kind: str, item: Any) -> None:
        """Say that the class of an object is of the user, which the file cannot keep."""
        cls = type(item)
        if cls.__module__.partition(".")[0] not in ("pycanha", "pycanha_core"):
            self.left_out.append(f"that {item.name} is of the class {cls.__name__}, and not {kind}")

    def _key(self, where: str, material: Any) -> str:
        """The name of a material in the file, with a number when another one has the same."""
        # Those that have a key are kept in the materials, so no two have the same id.
        if id(material) not in self._keys:
            key, others = material.name or "unnamed", self.materials[where]
            while key in others:
                key = f"{key} ({len(others) + 1})"
            others[key], self._keys[id(material)] = material, key
            self._check_class(_MATERIALS[where].__name__, material)
        return self._keys[id(material)]

    def geometry(self, geometry: Any) -> dict[str, Any]:
        """An item or a group, with what is in it."""
        if not geometry.name:
            msg = "the model cannot be saved: a geometry was renamed to an empty name"
            raise ValueError(msg)
        kind = next(cls.__name__ for cls in _GEOMETRIES if isinstance(geometry, cls))
        self._check_class(kind, geometry)
        saved: dict[str, Any] = {"type": kind, "name": geometry.name}
        transform = self.settings(pcc.gmm.CoordinateTransformation, geometry.transform)
        if self._changed(transform, self._unmoved):
            saved["transform"] = transform
        if isinstance(geometry, pcc.gmm.GeometryItem):
            return saved | self._item(geometry)
        if isinstance(geometry, pcc.gmm.GeometryGroupCutted):
            return saved | {
                "cut_senses": [sense.name for sense in geometry.cut_senses],
                "cutters": [self.geometry(cutter) for cutter in geometry.cutters],
                "targets": [self.geometry(target) for target in geometry.targets],
            }
        return saved | {"children": [self.geometry(child) for child in geometry.children]}

    def _item(self, item: pcc.gmm.GeometryItem) -> dict[str, Any]:
        primitive, mesh = item.primitive, item.thermal_mesh
        kind = type(primitive)
        settings = self.settings(pcc.gmm.ThermalMesh, mesh)
        saved: dict[str, Any] = {
            "primitive": {"type": kind.__name__, **self.settings(kind, primitive)},
            "thermal_mesh": self._changed(settings, self.default_mesh),
        }
        if isinstance(primitive, pcc.gmm.Cube) and not np.array_equal(
            _primitive(saved["primitive"]).orientation, primitive.orientation, equal_nan=True
        ):
            self.left_out.append(f"the orientation of the cube {item.name} to the last digit")
        if mesh.num_face_opticals:
            saved["face_opticals"] = self._face_opticals(item)
            if len(saved["face_opticals"]) < mesh.num_face_opticals:
                self.left_out.append(
                    f"the optical materials of the faces that {item.name} had before "
                    "its thermal mesh was changed"
                )
        if item.mesh_options_override is not None:
            saved["mesh_options"] = self.settings(pcc.gmm.MeshOptions, item.mesh_options_override)
        return saved

    def _face_opticals(self, item: pcc.gmm.GeometryItem) -> list[list[int | str]]:
        """The face pair, the side and the optical material of each face with one of its own."""
        # In a copy whose sides have none, so that no face gives that of its side.
        mesh = pcc.gmm.GeometryItem("", item.primitive, item.thermal_mesh).thermal_mesh
        mesh.side1_optical = mesh.side2_optical = None
        faces = (
            (pair, side, mesh.get_face_optical(pair, side))
            for pair in range(mesh.num_face_pairs)
            for side in (1, 2)
        )
        return [
            [pair, side, self._key("opticals", optical)]
            for pair, side, optical in faces
            if optical is not None
        ]

    def solid(self, solid: pcc.gmm.LumpedSolid) -> dict[str, Any]:
        """A lumped solid by what it is made with."""
        return {
            "name": solid.name,
            "shape": solid.shape.name,
            "points": [json_numbers(point) for point in solid.points],
            "cells": list(solid.cells),
            "first_node": solid.first_node,
            "node_step": solid.node_step,
            **self.settings(pcc.gmm.LumpedSolid, solid),
        }


# --------------------------------------------------------------------------- from the file


def decoded(saved: Mapping[str, Any]) -> GeometryModel:
    """The geometry that :func:`encoded` was given."""
    reading = _Reading(saved)
    gmm = GeometryModel(saved["name"])
    gmm.default_mesh_options = reading.mesh_options(saved["mesh_options"])
    gmm.root_group.transform = reading.transform(saved["transform"])
    for child in saved["children"]:
        gmm.add(reading.geometry(child))
    for given in saved["non_geometric_nodes"]:
        gmm.add_non_geometric_node(reading.filled(pcc.gmm.NonGeometricNode("", 0), given))
    for given in saved["edge_interfaces"]:
        joint = pcc.gmm.EdgeInterface("", "", "", np.zeros(3), np.zeros(3))
        gmm.add_edge_interface(reading.filled(joint, given))
    for given in saved["lumped_solids"]:
        gmm.add_lumped_solid(reading.solid(given))
    for given in saved["temperature_tables"]:
        if given["name"] in gmm.temperature_tables:
            msg = f"the temperature table {given['name']} is given twice"
            raise ValueError(msg)
        gmm.set_temperature_table(given["name"], read_table(given))
    return gmm


class _Reading:
    """What the objects of a geometry share while they are read."""

    def __init__(self, saved: Mapping[str, Any]) -> None:
        self._materials = {
            where: {key: self.filled(kind(), given) for key, given in saved[where].items()}
            for where, kind in _MATERIALS.items()
        }
        self._default_mesh = saved["thermal_mesh"]

    def filled(self, item: Any, given: Mapping[str, Any]) -> Any:
        """``item``, an object of the core, with every setting as it is given."""
        _check_names(type(item), given)
        for name, value in given.items():
            before = getattr(item, name)
            # The core does not take None for every setting that may be None.
            if value is not None or before is not None:
                setattr(item, name, self._value(name, before, value))
        return item

    def _value(self, name: str, before: Any, value: Any) -> Any:
        """A setting from what the file has, by the kind of thing that it was ``before``."""
        if name in _KEPT_IN:
            return None if value is None else self._material(_KEPT_IN[name], value)
        if isinstance(before, np.ndarray | list):
            return _array(value)
        if isinstance(before, Enum):
            return type(before)[value]
        if isinstance(before, pcc.gmm.Color):
            return pcc.gmm.Color(*value)
        return _number(value) if isinstance(before, float) else value

    def _material(self, where: str, key: str) -> Any:
        if key not in self._materials[where]:
            msg = f"there is no {key} in the {where}"
            raise ValueError(msg)
        return self._materials[where][key]

    def transform(self, given: Mapping[str, Any]) -> pcc.gmm.CoordinateTransformation:
        found: pcc.gmm.CoordinateTransformation = self.filled(
            pcc.gmm.CoordinateTransformation(), given
        )
        return found

    def mesh_options(self, given: Mapping[str, Any]) -> pcc.gmm.MeshOptions:
        found: pcc.gmm.MeshOptions = self.filled(pcc.gmm.MeshOptions(), given)
        return found

    def geometry(self, saved: Mapping[str, Any]) -> Any:
        """An item or a group, with what is in it."""
        given = dict(saved)
        name, kind = given.pop("name"), given.pop("type")
        transform = pcc.gmm.CoordinateTransformation()
        if "transform" in given:
            transform = self.transform(given.pop("transform"))
        found: pcc.gmm.Geometry
        if kind == "GeometryItem":
            mesh = self._mesh(given.pop("thermal_mesh"), given.pop("face_opticals", ()))
            item = GeometryItem(name, _primitive(given.pop("primitive")), mesh, transform)
            if "mesh_options" in given:
                item.mesh_options_override = self.mesh_options(given.pop("mesh_options"))
            found = item
        elif kind == "GeometryGroupCutted":
            targets = [self.geometry(target) for target in given.pop("targets")]
            cutters = [self.geometry(cutter) for cutter in given.pop("cutters")]
            senses = [pcc.gmm.CutSense[sense] for sense in given.pop("cut_senses")]
            if len(senses) != len(cutters):
                msg = f"{name} has {len(cutters)} cutters and {len(senses)} cut_senses"
                raise ValueError(msg)
            found = GeometryGroupCutted(name, targets, cutters, transform, senses)
        elif kind == "GeometryGroup":
            children = [self.geometry(child) for child in given.pop("children")]
            found = GeometryGroup(name, children, transform)
        else:
            msg = f"the geometry {name} is a {kind}, which this pycanha does not know"
            raise ValueError(msg)
        if given:
            msg = f"the {kind} {name} has {', '.join(given)}, which it cannot have"
            raise ValueError(msg)
        return found

    def _mesh(
        self, given: Mapping[str, Any], face_opticals: Sequence[list[Any]]
    ) -> pcc.gmm.ThermalMesh:
        mesh: pcc.gmm.ThermalMesh = self.filled(
            pcc.gmm.ThermalMesh(), {**self._default_mesh, **given}
        )
        for pair, side, key in face_opticals:
            mesh.set_face_optical(pair, side, self._material("opticals", key))
        if mesh.num_face_opticals != len(face_opticals):
            msg = "a face has two optical materials of its own"
            raise ValueError(msg)
        return mesh

    def solid(self, saved: Mapping[str, Any]) -> pcc.gmm.LumpedSolid:
        given = dict(saved)
        name, shape = given.pop("name"), pcc.gmm.LumpedSolid.Shape[given.pop("shape")]
        first, second, third, last = map(_array, given.pop("points"))
        rest = (
            given.pop("cells"),
            given.pop("first_node"),
            given.pop("node_step"),
            self._material("bulks", given["bulk"]),
        )
        if shape == pcc.gmm.LumpedSolid.Shape.BOX:
            solid = pcc.gmm.LumpedSolid.box(name, first, second, third, last, *rest)
        else:
            # The last point of a whole one is its third, which makes it whole.
            solid = pcc.gmm.LumpedSolid.cylinder(name, first, second, third, *rest, last)
        found: pcc.gmm.LumpedSolid = self.filled(solid, given)
        return found


def _check_names(kind: type, given: Mapping[str, Any]) -> None:
    """Refuse a setting that there is not, or that is not there."""
    known = _settings(kind)
    if set(given) != set(known):
        msg = f"a {kind.__name__} has {', '.join(known)}; this one has {', '.join(given) or 'none'}"
        raise ValueError(msg)


def _number(value: float | str) -> float:
    if isinstance(value, bool):
        msg = f"{value} is not a number"
        raise TypeError(msg)
    return float(value)


def _array(values: Iterable[Any]) -> NDArray[np.float64]:
    """Numbers, or rows of them."""
    listed = [_array(v) if isinstance(v, list) else _number(v) for v in values]
    return np.array(listed, dtype=np.float64)


def _primitive(saved: Mapping[str, Any]) -> Any:
    given = dict(saved)
    kind = _PRIMITIVES[given.pop("type")]
    _check_names(kind, given)
    primitive = kind(
        **{
            name: _array(value) if isinstance(value, list) else _number(value)
            for name, value in given.items()
        }
    )
    if isinstance(primitive, pcc.gmm.Cube):
        _orient(primitive, _array(given["orientation"]))
    return primitive


def _orient(cube: pcc.gmm.Cube, orientation: NDArray[np.float64]) -> None:
    """Give a cube its orientation to the last digit.

    The core makes the quaternion it is given a unit one, and one that is already may come out
    with another last digit. A multiple of it is the same orientation, rounded in another way.
    """
    for i in range(_TRIES):
        cube.orientation = orientation * (1.0 + i / _TRIES)
        if np.array_equal(cube.orientation, orientation):
            return
        if i == 0 and not np.allclose(cube.orientation, orientation, rtol=0.0, atol=_ROUNDING):
            # It was not a unit one: a person wrote it, and the core makes of it what it says.
            return
