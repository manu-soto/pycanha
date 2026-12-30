"""Emit a :class:`~pycanha.gmm.GeometryModel` as an ESATAN geometry file.

The writer is the reader's inverse wherever the reader is lossless, and says so
with a diagnostic wherever it is not.  Two decisions shape the output:

* **Primitives are written by points, in model coordinates.**  ESATAN has two
  spellings for most shapes -- one in the shell's own coordinate system plus a
  placement, and one giving the defining points outright.  pycanha stores a
  primitive in local coordinates *and* a transform, and the by-points spelling
  absorbs both, so no ``ROTATE`` or ``TRANSLATE`` has to be emitted and no
  rotation matrix has to be decomposed into angles.  It is also the only
  spelling that covers a quadrilateral.
* **A model does not record which spelling it was read from.**  A file written
  here will therefore differ from the file it was read from wherever that one
  used the other spelling.  That is a difference of expression, not of geometry.

Everything the model cannot supply -- a label, a sub-model name, a criticality
-- is simply absent from the output rather than guessed at.  A colour is the one
thing approximated instead: the format names one of thirty-two, a model holds an
arbitrary value, and the nearest name is a better answer than no colour.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

from ...materials import same_material
from ...shapes import Revolved, axis_of, full_turn, rim_of, unit_rim
from ..lang.diagnostics import DiagnosticCollector, Severity
from .canonical import (
    BLOCKS,
    block,
    format_real,
    format_vector,
    indent_arguments,
    sort_attributes,
)
from .mappings import activity_name
from .palette import DEFAULT_COLOUR, colour_of, nearest_name

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

    import numpy.typing as npt
    from pycanha_core.gmm import EdgeInterface, NonGeometricNode

    from pycanha.io.diagnostics import Diagnostic


__all__ = ["write_erg_from"]

#: Attribute name for each surface side, in the order ESATAN writes them.
_SIDES = (1, 2)

#: How far a prism's extrusion may lean off the base normal before it is worth
#: saying that writing it straightened it up.
_PRISM_SLANT_TOL = 1e-9

#: A placement taking primitive-local coordinates into model coordinates.
type Placement = pcc.gmm.CoordinateTransformation

#: ``key = value`` pairs, already rendered, in the order they are written.
type Arguments = list[tuple[str, str]]

#: An ESATAN function name and its arguments, or nothing if the shape has none.
type Spelling = tuple[str, Arguments] | None

#: Anything in the scene tree.
type Geometry = pcc.gmm.GeometryItem | pcc.gmm.GeometryGroup | pcc.gmm.GeometryGroupCutted

#: What turns one primitive into its spelling.
#:
#: Each builder takes one concrete primitive type, and the table erases which,
#: so this is the one place the correspondence cannot be expressed.
type PrimitiveWriter = Callable[[Any, Placement, DiagnosticCollector], Spelling]


def _placed(point: npt.ArrayLike, transform: Placement) -> list[float]:
    """Take a primitive-local point into model coordinates."""
    return [float(value) for value in transform.apply(np.asarray(point, dtype=float))]


def _rotated(
    vector: npt.NDArray[np.float64], axis: npt.NDArray[np.float64], angle: float
) -> npt.NDArray[np.float64]:
    """Rotate *vector* about *axis* by *angle* radians, anticlockwise (Rodrigues).

    Radians because that is what a primitive stores; the format writes degrees,
    but nothing here ever writes an angle -- the sector is expressed as a point.
    """
    unit = axis / np.linalg.norm(axis)
    rotated: npt.NDArray[np.float64] = (
        vector * np.cos(angle)
        + np.cross(unit, vector) * np.sin(angle)
        + unit * float(np.dot(unit, vector)) * (1.0 - np.cos(angle))
    )
    return rotated


#: What a mesh carries that does not depend on which way its faces run.
_MESH_ATTRIBUTES = (
    "conductive_active_side",
    "radiative_active_side",
    *(
        f"side{side}_{what}"
        for side in _SIDES
        for what in ("color", "material", "optical", "thick")
    ),
    "through_conductance",
    "through_emittance",
    "through_thickness",
)


def _wide_end_last(item: pcc.gmm.GeometryItem) -> pcc.gmm.GeometryItem:
    """*item*, or for a cone that narrows the same surface given from its other end.

    The format gives a cone from its apex to its base, so its axis always runs
    towards the wide end.  Seen along the reversed axis the sweep starts where
    it ended, and both directions of the mesh run the other way: the same faces
    in the opposite order, each with its own node and its own material.
    """
    cone = item.primitive
    if not isinstance(cone, pcc.gmm.Cone) or cone.radius1 <= cone.radius2:
        return item
    narrow: npt.NDArray[np.float64] = np.asarray(cone.p2, dtype=float)
    turned = pcc.gmm.Cone(
        narrow,
        np.asarray(cone.p1, dtype=float),
        narrow + _rotated(unit_rim(cone), axis_of(cone), float(cone.end_angle)),
        cone.radius2,
        cone.radius1,
        0.0,
        cone.end_angle - cone.start_angle,
    )
    mesh = item.thermal_mesh
    faces = pcc.gmm.ThermalMesh(
        [1.0 - cut for cut in reversed(list(mesh.dir1_mesh))],
        [1.0 - cut for cut in reversed(list(mesh.dir2_mesh))],
    )
    for name in _MESH_ATTRIBUTES:
        setattr(faces, name, getattr(mesh, name))
    last = (len(mesh.dir1_mesh) - 2, len(mesh.dir2_mesh) - 2)
    for side in _SIDES:
        if getattr(mesh, f"node{side}_start") >= 0:
            setattr(faces, f"node{side}_start", mesh.node_of(*last, side))
        setattr(faces, f"node{side}_step", -getattr(mesh, f"node{side}_step"))
        across = getattr(mesh, f"node{side}_dir2_step")
        setattr(faces, f"node{side}_dir2_step", None if across is None else -across)
        if mesh.num_face_opticals:
            for pair in range(mesh.num_face_pairs):
                optical = mesh.get_face_optical(mesh.num_face_pairs - 1 - pair, side)
                if optical is not None and optical != getattr(mesh, f"side{side}_optical"):
                    faces.set_face_optical(pair, side, optical)
    return pcc.gmm.GeometryItem(item.name, turned, faces)


def _through_thickness(mesh: pcc.gmm.ThermalMesh) -> Arguments:
    """How the two sides are joined, where that is not the format's ``"BULK"``.

    The core's default joins two sides that both conduct, which is ``"BULK"``;
    two sides of which one only radiates it leaves apart, which is ``"NONE"``.
    """
    modes = pcc.gmm.ThroughThickness
    mode = mesh.through_thickness
    if mode == modes.EFFECTIVE:
        return [
            ("through_cond", '"EFFECTIVE"'),
            ("conductance", format_real(float(mesh.through_conductance))),
            ("emittance", format_real(float(mesh.through_emittance))),
        ]
    conduct = all(mesh.is_conductive_active(side) for side in _SIDES)
    active = all(
        mesh.is_conductive_active(side) or mesh.is_radiative_active(side) for side in _SIDES
    )
    apart = mode == modes.CONDUCTIVE_SIDES and active and not conduct
    return [("through_cond", '"NONE"')] if mode == modes.NONE or apart else []


def _legal(raw: str) -> str:
    """*raw* with what the format does not read in a name replaced; nothing for no name."""
    name = "".join(
        char if char == "_" or (char.isascii() and char.isalnum()) else "_" for char in raw
    )
    return name if not name or name[0].isalpha() else f"G_{name}"


class _Writer:
    """One pass over a model, producing the lines of one file."""

    def __init__(self, model: pcc.gmm.GeometryModel, diagnostics: DiagnosticCollector) -> None:
        self.model = model
        self.diagnostics = diagnostics
        self.opticals: dict[str, pcc.gmm.OpticalMaterial] = {}
        self.bulks: dict[str, pcc.gmm.BulkMaterial] = {}
        self.primitives: list[str] = []
        self.structure: list[str] = []
        self._named: set[str] = set()
        #: The names of the model's geometry, which a material does not take:
        #: other files refer to a shell by its name.
        self._reserved: set[str] = set()
        self._anonymous = 0
        #: The names in the file of the materials of each kind that share a name
        #: in the model.
        self._materials_named: dict[tuple[bool, str], list[str]] = {}
        #: Each item's name in the file and its placement in the model, by its
        #: name in the model: what an edge interface refers to.
        self._written: dict[str, tuple[str, Placement]] = {}

    # -- entry point -------------------------------------------------------

    def run(self, name: str) -> list[str]:
        self._named.add(name)
        transform = identity = pcc.gmm.CoordinateTransformation()
        children = list(self.model.children)

        # `MODEL = a + b;` *is* the root geometry's declaration, and reading one
        # produces a group named after the model.  Writing that group out under
        # its own name and then aliasing the model to it would declare the same
        # object twice, so a single root group becomes the model statement
        # itself.  The names come back from the walk: asking for them again
        # would mint a second, suffixed name for something already written.
        # `isinstance`, not an exact type check: a model built through the
        # Python layer holds subclasses of the compiled types.
        if (
            len(children) == 1
            and isinstance(children[0], pcc.gmm.GeometryGroup)
            and not isinstance(children[0], pcc.gmm.GeometryGroupCutted)
        ):
            transform = identity.compose(children[0].transform)
            children = list(children[0].children)
        self._reserve(children)
        self._reserve(getattr(self.model, "non_geometric_nodes", ()))
        self._reserve(self.model.edge_interfaces)
        roots = [self._geometry(child, transform) for child in children]
        roots.extend(self._nodes())

        lines = [f"BEGIN_MODEL {name} WORKBENCH_V1 ESARAD_GENERATED", ""]
        bodies = {
            "bound variable": self._materials(),
            "primitive": self.primitives,
            "structure": [*self.structure, *self._root_assignment(name, roots)],
            "conductive interface": self._interfaces(),
        }
        self._report_not_written()
        for name_of_block in BLOCKS:
            lines.extend(block(name_of_block, bodies.get(name_of_block, ())))
            lines.append("")
        lines.append("END_MODEL")
        return lines

    def _root_assignment(self, model_name: str, roots: Sequence[str | None]) -> list[str]:
        """The statement naming what the model as a whole is."""
        kept = [root for root in roots if root]
        if not kept:
            self.diagnostics.warning(
                "ERG_WRITE_EMPTY_MODEL", "the model has no geometry, so nothing was written"
            )
            return []
        return ["", f"{model_name} = " + " + ".join(kept) + ";"]

    # -- naming ------------------------------------------------------------

    def _name_of(self, geometry: Geometry | NonGeometricNode | EdgeInterface) -> str:
        """A unique ESATAN identifier for *geometry*.

        Names have to be unique in a file and syntactically legal, and a pycanha
        model guarantees neither, so a name that would collide or would not
        parse is replaced rather than written out and rejected on load.
        """
        return self._identifier(getattr(geometry, "name", "") or "")

    def _reserve(self, parts: Iterable[Any]) -> None:
        """Keep the names of *parts*, and of what they hold, from the materials."""
        for part in parts:
            self._reserved.add(_legal(getattr(part, "name", "") or ""))
            self._reserve(getattr(part, "children", ()))

    def _identifier(
        self, raw: str, *, taken: Collection[str] = (), renamed: Severity = Severity.WARNING
    ) -> str:
        """*raw*, or the nearest name that the format reads and nothing has yet.

        Geometry, bulks and opticals share one set of names: the format refuses
        a file that declares one of them under the name of another.
        """
        candidate = _legal(raw)
        if not candidate:
            self._anonymous += 1
            candidate = f"G_{self._anonymous}"
        if candidate in self._named or candidate in taken:
            suffix = 2
            while f"{candidate}_{suffix}" in self._named or f"{candidate}_{suffix}" in taken:
                suffix += 1
            self.diagnostics.add(
                renamed,
                "ERG_WRITE_RENAMED",
                f"'{raw}' collides with another name of the file; it is written as "
                f"'{candidate}_{suffix}'",
            )
            candidate = f"{candidate}_{suffix}"
        elif candidate != raw:
            self.diagnostics.info(
                "ERG_WRITE_RENAMED",
                f"'{raw}' is not a legal identifier here; it is written as '{candidate}'",
            )
        self._named.add(candidate)
        return candidate

    def _material_name(self, material: pcc.gmm.OpticalMaterial | pcc.gmm.BulkMaterial) -> str:
        """The name of *material* in the file, which will declare it.

        A name is what a material is in this format.  Two materials that share
        one and differ in a value are therefore written under two names; the
        same values under the same name are one material.
        """
        is_optical = isinstance(material, pcc.gmm.OpticalMaterial)
        known: dict[str, Any] = self.opticals if is_optical else self.bulks
        sharing = self._materials_named.setdefault((is_optical, material.name), [])
        for name in sharing:
            if same_material(known[name], material):
                return name
        # Nothing is lost where only the format wants the names apart.
        renamed = Severity.WARNING if sharing else Severity.INFO
        name = self._identifier(material.name, taken=self._reserved, renamed=renamed)
        sharing.append(name)
        known[name] = material
        return name

    # -- the tree ----------------------------------------------------------

    def _geometry(
        self,
        geometry: Geometry,
        inherited: Placement,
        *,
        cut_sense: pcc.gmm.CutSense | None = None,
    ) -> str | None:
        """Write *geometry* and everything under it; return the name it got.

        *cut_sense* is what a cutter keeps, and None for anything else.
        """
        transform = geometry.transform.compose(inherited)
        if isinstance(geometry, pcc.gmm.GeometryItem):
            return self._item(geometry, transform, cut_sense=cut_sense)
        if isinstance(geometry, pcc.gmm.GeometryGroupCutted):
            return self._cut(geometry, transform)
        if isinstance(geometry, pcc.gmm.GeometryGroup):
            return self._group(geometry, transform)
        self.diagnostics.warning(
            "ERG_WRITE_UNKNOWN_NODE",
            f"{type(geometry).__name__} is not a geometry this writer knows; it was skipped",
        )
        return None

    def _group(self, group: pcc.gmm.GeometryGroup, transform: Placement) -> str | None:
        children = [self._geometry(child, transform) for child in group.children]
        kept = [child for child in children if child]
        if not kept:
            return None
        name = self._name_of(group)
        self.structure.append(f"GEOMETRY {name};")
        if len(kept) == 1:
            # `name = child;` would be a plain alias -- two names for one
            # object, not a group of one.  The format has a construct for
            # exactly this, and it is what reading one back produces.
            self.structure.append(f"{name} = SINGLE_COMBINATION (geometry = {kept[0]});")
        else:
            self.structure.extend(_wrap(f"{name} = ", " + ".join(kept)))
        self.structure.append("")
        return name

    def _cut(self, cut: pcc.gmm.GeometryGroupCutted, transform: Placement) -> str | None:
        targets = [self._geometry(target, transform) for target in cut.targets]
        cutters = [
            self._geometry(cutter, transform, cut_sense=sense)
            for cutter, sense in zip(cut.cutters, cut.cut_senses, strict=True)
        ]
        kept_targets = [target for target in targets if target]
        kept_cutters = [cutter for cutter in cutters if cutter]
        if not kept_targets:
            return None
        name = self._name_of(cut)
        expression = " + ".join(kept_targets)
        if kept_cutters:
            expression += " - " + " - ".join(kept_cutters)
        self.structure.append(f"GEOMETRY {name};")
        self.structure.extend(_wrap(f"{name} = ", expression))
        self.structure.append("")
        return name

    # -- primitives --------------------------------------------------------

    def _item(
        self,
        item: pcc.gmm.GeometryItem,
        transform: Placement,
        *,
        cut_sense: pcc.gmm.CutSense | None = None,
    ) -> str | None:
        drawn = _wide_end_last(item)
        arguments = _primitive_arguments(drawn.primitive, transform, self.diagnostics)
        if arguments is None:
            return None
        function, points = arguments
        name = self._name_of(item)
        self._written.setdefault(item.name, (name, transform))
        # `sense = 1` keeps what a cutter encloses, and is the format's default;
        # `sense = -1` cuts a hole.
        hole = cut_sense == pcc.gmm.CutSense.KEEP_OUTSIDE
        rest: Arguments = [("sense", "-1" if hole else "1")]
        rest.extend(self._attributes(drawn))
        # Points lead, in the order the shape defines them; everything else goes
        # into the order the format writes it, so a file can be compared against
        # a canonical file without the difference being one of arrangement.
        attributes = [*points, *sort_attributes(rest)]
        self.primitives.append(f"GEOMETRY {name};")
        self.primitives.extend(indent_arguments(f"{name} = {function}", attributes))
        self.primitives.append("")
        self._face_opticals(name, drawn.thermal_mesh)
        return name

    def _face_opticals(self, name: str, mesh: pcc.gmm.ThermalMesh) -> None:
        """The faces with an optical set of their own, one statement for each set.

        Faces are numbered as the format does: the two sides of a cell one after
        the other, direction 1 fastest.
        """
        if mesh.num_face_opticals == 0:
            return
        faces: dict[str, list[int]] = {}
        for pair in range(mesh.num_face_pairs):
            for side in _SIDES:
                optical = mesh.get_face_optical(pair, side)
                common = getattr(mesh, f"side{side}_optical")
                if optical is None or (common is not None and same_material(optical, common)):
                    continue
                faces.setdefault(self._material_name(optical), []).append(2 * pair + side)
        for optical_name, numbers in faces.items():
            selection = ", ".join(str(number) for number in numbers)
            self.primitives.extend(
                indent_arguments(
                    "DEFINE_GEOMETRY_ATTRIBUTES",
                    [
                        ("geometry", name),
                        ("faces", f"{{{selection}}}"),
                        ("optical", optical_name),
                    ],
                )
            )
            self.primitives.append("")

    def _nodes(self) -> list[str]:
        """The model's nodes without geometry, as NON_GEOMETRIC_THERMAL_NODE.

        The capacity is written as ``capacitance_override``, which ESATAN uses
        when it is given alone, so the node reads back with the same capacity.
        """
        names: list[str] = []
        for node in getattr(self.model, "non_geometric_nodes", ()):
            name = self._name_of(node)
            arguments: list[tuple[str, str]] = [
                ("node_number", str(node.node_number)),
                ("capacitance_override", format_real(node.capacity())),
                ("origin", "[" + ", ".join(format_real(part) for part in node.position) + "]"),
            ]
            if node.label:
                arguments.append(("label1", f'"{node.label}"'))
            self.primitives.append(f"GEOMETRY {name};")
            self.primitives.extend(
                indent_arguments(f"{name} = NON_GEOMETRIC_THERMAL_NODE", arguments)
            )
            self.primitives.append("")
            names.append(name)
        return names

    def _interfaces(self) -> list[str]:
        """The model's edge interfaces, as fused CONDUCTIVE_INTERFACEs.

        The ends are in the first item's own frame, here as in the format; a
        shell is written by points in model coordinates, so its frame is the
        model's and the ends go through its placement.
        """
        lines: list[str] = []
        for joint in self.model.edge_interfaces:
            missing = [side for side in (joint.first, joint.second) if side not in self._written]
            if missing:
                self.diagnostics.warning(
                    "ERG_WRITE_INTERFACE",
                    f"edge interface '{joint.name}' joins '{missing[0]}', which is not in the "
                    "file; it was skipped",
                )
                continue
            (first, placement), (second, _) = (
                self._written[joint.first],
                self._written[joint.second],
            )
            name = self._name_of(joint)
            lines.append(f"CONDUCTIVE_INTERFACE {name};")
            lines.extend(
                indent_arguments(
                    "DEFINE_CONDUCTIVE_INTERFACE",
                    [
                        ("conductive_interface", name),
                        ("primitiveA", first),
                        ("primitiveB", second),
                        ("start_point", format_vector(_placed(joint.start, placement))),
                        ("end_point", format_vector(_placed(joint.end, placement))),
                        ("connect_type", '"FUSED"'),
                    ],
                )
            )
            lines.append("")
        return lines

    def _report_not_written(self) -> None:
        """Name what the conduction build reads and this file does not carry."""
        for solid in self.model.lumped_solids:
            self.diagnostics.warning(
                "ERG_WRITE_LUMPED_SOLID",
                f"lumped solid '{solid.name}' is written as the shells of its surface: its volume "
                "nodes and their conductors are not in the file",
            )
        followed = [
            (f"bulk '{name}'", (bulk.conductivity_table, bulk.specific_heat_table))
            for name, bulk in sorted(self.bulks.items())
        ]
        followed += [
            (
                f"optical '{name}'",
                (optical.emissivity_ir_table, optical.absorptivity_solar_table),
            )
            for name, optical in sorted(self.opticals.items())
        ]
        for material, tables in followed:
            if any(tables):
                self.diagnostics.warning(
                    "ERG_WRITE_TABLE",
                    f"{material} is written with its numbers: its temperature tables "
                    f"({', '.join(table for table in tables if table)}) are not in the file",
                )

    def _attributes(self, item: pcc.gmm.GeometryItem) -> list[tuple[str, str]]:
        """The per-side attributes, in the order ESATAN writes them."""
        mesh = item.thermal_mesh
        if mesh is None:
            return []
        out: list[tuple[str, str]] = []

        for direction, cuts in ((1, mesh.dir1_mesh), (2, mesh.dir2_mesh)):
            positions = [float(value) for value in cuts]
            faces = len(positions) - 1
            if faces <= 0:
                continue
            if _is_uniform(positions):
                out.append((f"meshType{direction}", '"regular"'))
                out.append((f"nodes{direction}", str(faces)))
                # Not a default filled in for the sake of it: a uniform mesh has
                # a common ratio, and it is 1.
                out.append((f"ratio{direction}", format_real(1.0)))
            else:
                out.append((f"meshType{direction}", '"positions"'))
                interior = ", ".join(format_real(value) for value in positions[1:-1])
                out.append((f"meshPositions{direction}", f"{{{interior}}}"))

        for side in _SIDES:
            activity = activity_name(
                radiative=mesh.is_radiative_active(side),
                conductive=mesh.is_conductive_active(side),
            )
            out.append((f"side{side}", f'"{activity}"'))
            start = getattr(mesh, f"node{side}_start")
            if start is not None and start >= 0:
                out.append((f"nbase{side}", str(int(start))))
                step = str(int(getattr(mesh, f"node{side}_step")))
                across = getattr(mesh, f"node{side}_dir2_step")
                if across is None:
                    out.append((f"ndelta{side}", step))
                else:
                    out.append((f"ndelta{side}_1", step))
                    out.append((f"ndelta{side}_2", str(int(across))))
            optical = getattr(mesh, f"side{side}_optical")
            if optical is not None:
                out.append((f"opt{side}", self._material_name(optical)))
            colour = getattr(mesh, f"side{side}_color")
            if colour is not None and not _is_default_colour(colour, side):
                # The format names a colour rather than carrying one, so a model
                # holding an arbitrary colour is written as the closest of the
                # thirty-two the palette has.  A colour that came from the
                # palette comes back as the name it came from.
                out.append((f"colour{side}", f'"{nearest_name(colour)}"'))

        out.extend(self._composition(mesh))
        out.extend(_through_thickness(mesh))
        return out

    def _composition(self, mesh: pcc.gmm.ThermalMesh) -> list[tuple[str, str]]:
        """Thicknesses and bulks, as one pair or two."""
        first, second = mesh.side1_material, mesh.side2_material
        thick1, thick2 = mesh.side1_thick, mesh.side2_thick
        names = [None if bulk is None else self._material_name(bulk) for bulk in (first, second)]
        if names[0] == names[1] and thick1 == thick2:
            out = [("composition", '"SINGLE"')]
            if names[0] is not None:
                out.append(("bulk", names[0]))
            # ESATAN's single thickness is the whole shell's; the reader halves
            # it onto the two sides, so writing it back doubles the stored one.
            out.append(("thick", format_real(float(thick1) + float(thick2))))
            return out

        out = [("composition", '"DUAL"')]
        for side, name, thick in ((1, names[0], thick1), (2, names[1], thick2)):
            if name is not None:
                out.append((f"bulk{side}", name))
            out.append((f"thick{side}", format_real(float(thick))))
        return out

    # -- materials ---------------------------------------------------------

    def _materials(self) -> list[str]:
        lines: list[str] = []
        for name in sorted(self.bulks):
            bulk = self.bulks[name]
            lines.append(f"BULK {name};")
            lines.extend(
                indent_arguments(
                    "DEFINE_BULK",
                    [
                        ("bulk", name),
                        ("density", format_real(bulk.density)),
                        ("sp_heat", format_real(bulk.specific_heat)),
                        ("type", '"Isotropic"'),
                        ("cond", format_real(bulk.conductivity)),
                    ],
                )
            )
            lines.append("")
        for name in sorted(self.opticals):
            optical = self.opticals[name]
            row = [float(value) for value in optical.th_optical_properties]
            lines.append(f"OPTICAL {name};")
            lines.extend(
                indent_arguments(
                    "DEFINE_OPTICAL",
                    [
                        ("optical", name),
                        ("ir_emiss", format_real(row[0])),
                        ("ir_transm", format_real(row[2])),
                        ("solar_absorb", format_real(row[3])),
                        ("solar_transm", format_real(row[5])),
                        ("ir_spec_refl", format_real(row[1])),
                        ("solar_spec_refl", format_real(row[4])),
                    ],
                )
            )
            lines.append("")
        return lines


def _default_colours() -> tuple[pcc.gmm.Color | None, pcc.gmm.Color | None]:
    """The colour a fresh mesh carries on each side, resolved once."""
    fresh = pcc.gmm.ThermalMesh()
    return fresh.side1_color, fresh.side2_color


_DEFAULT_COLOURS = _default_colours()

#: The colour the format gives a side with no colour of its own.
_FORMAT_DEFAULT_COLOUR = colour_of(DEFAULT_COLOUR)


def _is_default_colour(colour: pcc.gmm.Color, side: int) -> bool:
    """Whether *colour* is the one a mesh has when nobody has chosen one.

    A mesh always carries a colour, so "nobody chose one" cannot be read off it
    directly -- and the two defaults do not agree: a fresh mesh is blue-cyan on
    one side and violet on the other, while the format defaults both to
    blue-cyan.  Writing the default out would therefore repaint the back of
    every surface nobody had coloured, which is a visible change to someone's
    model made for no reason.  Leaving it out lets the format apply its own.

    The format's own default is left out too: it is what a read gives a side
    the file did not colour, and what that side becomes again when read back.

    The cost is one palette entry per side: a surface deliberately coloured with
    the default is written without a colour and comes back as the format's.
    """
    defaults = (_DEFAULT_COLOURS[side - 1], _FORMAT_DEFAULT_COLOUR)
    return any(
        default is not None and tuple(colour.rgb) == tuple(default.rgb) for default in defaults
    )


def _is_uniform(positions: Sequence[float]) -> bool:
    """Whether the cuts divide the parameter range into equal pieces."""
    faces = len(positions) - 1
    if faces < 1:
        return True
    step = 1.0 / faces
    return all(abs(positions[index] - index * step) < 1e-12 for index in range(len(positions)))


def _wrap(prefix: str, expression: str, width: int = 96) -> list[str]:
    """Break a long ``A + B + C`` chain the way the format does."""
    words = expression.split(" ")
    lines: list[str] = []
    current = prefix
    for word in words:
        if len(current) + len(word) + 1 > width and current.strip() not in ("", prefix.strip()):
            lines.append(current.rstrip())
            current = "    "
        current += word + " "
    lines.append(current.rstrip() + ";")
    return lines


#: One builder per primitive, each returning the ESATAN function and its points.
#:
#: A table rather than a chain of branches: the compiled primitive types are
#: related by inheritance in places, so the order of the checks is part of the
#: meaning, and a table makes that order visible in one place.


def _points(primitive: Any, transform: Placement, names: Sequence[str]) -> Arguments:
    """``point1..N`` straight off the primitive's own attributes."""
    return [
        (f"point{index}", format_vector(_placed(getattr(primitive, attribute), transform)))
        for index, attribute in zip(names, ("p1", "p2", "p3", "p4"), strict=False)
    ]


def _triangle(
    primitive: pcc.gmm.Triangle, transform: Placement, _d: DiagnosticCollector
) -> Spelling:
    return "SHELL_TRIANGLE", _points(primitive, transform, ("1", "2", "3"))


def _rectangle(
    primitive: pcc.gmm.Rectangle, transform: Placement, _d: DiagnosticCollector
) -> Spelling:
    # The format names a rectangle's corners 1, 2 and 4; the third point stored
    # here is the one it calls point4.
    return "SHELL_RECTANGLE", _points(primitive, transform, ("1", "2", "4"))


def _quadrilateral(
    primitive: pcc.gmm.Quadrilateral, transform: Placement, _d: DiagnosticCollector
) -> Spelling:
    return "SHELL_QUADRILATERAL", _points(primitive, transform, ("1", "2", "3", "4"))


def _start_of_sweep(primitive: Revolved) -> npt.NDArray[np.float64]:
    """The unit radius direction at which the sweep starts.

    The format has no start angle: a sweep starts at the third point it is
    given.  That point is the primitive's datum turned by its start angle, for
    a full turn too, because the divisions around it are counted from there.
    """
    return _rotated(unit_rim(primitive), axis_of(primitive), float(primitive.start_angle))


def _revolved(primitive: Revolved, transform: Placement, radius: float) -> Arguments:
    """The frame shared by every surface of revolution, plus its sector limit."""
    origin: npt.NDArray[np.float64] = np.asarray(primitive.p1, dtype=float)
    start = origin + _start_of_sweep(primitive) * radius
    points = [
        ("point1", format_vector(_placed(primitive.p1, transform))),
        ("point2", format_vector(_placed(primitive.p2, transform))),
        ("point3", format_vector(_placed(start, transform))),
    ]
    points.extend(_sector_point(primitive, transform))
    return points


def _disc(primitive: pcc.gmm.Disc, transform: Placement, _d: DiagnosticCollector) -> Spelling:
    points = _revolved(primitive, transform, primitive.outer_radius)
    if primitive.inner_radius > 0.0:
        centre: npt.NDArray[np.float64] = np.asarray(primitive.p1, dtype=float)
        inner = centre + _start_of_sweep(primitive) * primitive.inner_radius
        points.append(("point5", format_vector(_placed(inner, transform))))
    return "SHELL_DISC", points


def _cylinder(
    primitive: pcc.gmm.Cylinder, transform: Placement, _d: DiagnosticCollector
) -> Spelling:
    return "SHELL_CYLINDER", _revolved(primitive, transform, primitive.radius)


def _paraboloid(
    primitive: pcc.gmm.Paraboloid, transform: Placement, _d: DiagnosticCollector
) -> Spelling:
    return "SHELL_PARABOLOID", _revolved(primitive, transform, primitive.radius)


def _sphere(primitive: pcc.gmm.Sphere, transform: Placement, _d: DiagnosticCollector) -> Spelling:
    points = _revolved(primitive, transform, primitive.radius)
    axis = axis_of(primitive)
    unit = axis / np.linalg.norm(axis)
    centre: npt.NDArray[np.float64] = np.asarray(primitive.p1, dtype=float)
    # The two truncations are given as points, at their height along the axis.
    for index, height in (("5", primitive.base_truncation), ("6", primitive.apex_truncation)):
        points.append((f"point{index}", format_vector(_placed(centre + unit * height, transform))))
    return "SHELL_SPHERE", points


def _prism(
    primitive: pcc.gmm.TriangularPrism, transform: Placement, diagnostics: DiagnosticCollector
) -> Spelling:
    """A prism, as its three base corners and the point the base extrudes to.

    A ``TriangularPrism`` only ever exists as a cutting tool -- as geometry a
    prism is three wall rectangles and no end caps, and those are separate items
    by the time anything reaches here -- so this is always written as a cutter
    and read back as the closed solid it was.

    The three base corners go out in the primitive's own order, which already
    holds the format's requirement that the edge to the fourth point leave the
    base plane on the side its winding normal points to.  Reordering them
    describes a prism turned inside out, which is a different solid from the
    same points.

    The format's prism is a **right** one: the fourth point supplies the height
    along the base's own normal and nothing else, so a prism that leans cannot
    be said here at all.  Writing its fourth corner out unchanged would produce
    a file that reads back as a different, straighter solid without a word, so
    the corner is put on the normal and the difference is reported.
    """
    base = [
        np.asarray(corner, dtype=np.float64)
        for corner in (primitive.p1, primitive.p2, primitive.p3)
    ]
    apex = np.asarray(primitive.p4, dtype=np.float64)
    normal = np.cross(base[1] - base[0], base[2] - base[0])
    axis = normal / np.linalg.norm(normal)
    extrusion = apex - base[0]
    height = float(np.dot(extrusion, axis))
    slant = float(np.linalg.norm(extrusion - axis * height))
    if slant > _PRISM_SLANT_TOL:
        diagnostics.warning(
            "ERG_WRITE_STRAIGHTENED_PRISM",
            f"the prism's extrusion leans {slant:.3g} off the base normal; the format has no "
            "oblique prism, so the fourth corner was put on the normal",
        )
    corners = [*base, base[0] + axis * height]
    return "SHELL_TRIANGULAR_PRISM", [
        (f"point{index}", format_vector(_placed(corner, transform)))
        for index, corner in enumerate(corners, start=1)
    ]


def _box(primitive: pcc.gmm.Cube, transform: Placement, _d: DiagnosticCollector) -> Spelling:
    """A box, as one corner and the three corners adjacent to it."""
    extent = np.asarray(primitive.extent, dtype=np.float64)
    frame = _matrix_of_quaternion(primitive.orientation)
    edges = [frame[:, index] * extent[index] for index in range(3)]
    origin = np.asarray(primitive.center, dtype=np.float64) - sum(edges) / 2.0
    corners = [origin, *(origin + edge for edge in edges)]
    return "SHELL_BOX", [
        (f"point{index}", format_vector(_placed(corner, transform)))
        for index, corner in enumerate(corners, start=1)
    ]


def _spellings() -> tuple[tuple[type, PrimitiveWriter], ...]:
    """Built lazily so the compiled types are only looked up once, at import."""
    return (
        (pcc.gmm.Triangle, _triangle),
        (pcc.gmm.Rectangle, _rectangle),
        (pcc.gmm.Quadrilateral, _quadrilateral),
        (pcc.gmm.Disc, _disc),
        (pcc.gmm.Cylinder, _cylinder),
        (pcc.gmm.Sphere, _sphere),
        (pcc.gmm.Paraboloid, _paraboloid),
        (pcc.gmm.Cone, _cone_arguments),
        (pcc.gmm.Cube, _box),
        (pcc.gmm.TriangularPrism, _prism),
    )


#: Bound after the builders exist; the order is the isinstance order.
_SPELLINGS: tuple[tuple[type, PrimitiveWriter], ...] = ()


def _primitive_arguments(
    primitive: Any,
    transform: Placement,
    diagnostics: DiagnosticCollector,
) -> Spelling:
    """The ESATAN function and defining points for *primitive*, in model space."""
    for kind, build in _SPELLINGS:
        if isinstance(primitive, kind):
            return build(primitive, transform, diagnostics)

    diagnostics.warning(
        "ERG_WRITE_UNSUPPORTED_PRIMITIVE",
        f"{type(primitive).__name__} has no ESATAN spelling here and was skipped",
    )
    return None


def _matrix_of_quaternion(quaternion: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Rotation matrix for a ``(w, x, y, z)`` quaternion, columns being the axes.

    A cube carries its orientation as a quaternion rather than a frame, and the
    by-points spelling of a box wants the three edge directions, so the columns
    are what is needed here.
    """
    w, x, y, z = (float(value) for value in np.asarray(quaternion, dtype=np.float64))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _sector_point(primitive: Revolved, transform: Placement) -> Arguments:
    """``point4``, the sector limit, for anything less than a full turn."""
    if full_turn(primitive):
        return []
    axis = axis_of(primitive)
    origin: npt.NDArray[np.float64] = np.asarray(primitive.p1, dtype=float)
    limit = origin + _rotated(rim_of(primitive), axis, float(primitive.end_angle))
    return [("point4", format_vector(_placed(limit, transform)))]


def _cone_arguments(
    primitive: pcc.gmm.Cone,
    transform: pcc.gmm.CoordinateTransformation,
    diagnostics: DiagnosticCollector,
) -> tuple[str, list[tuple[str, str]]] | None:
    """A cone that widens, given apex first -- which a frustum has to have extrapolated.

    pycanha stores the two end radii; ESATAN wants the apex the sides converge
    on, plus ``point5`` for where the frustum actually starts.  The apex is
    where the radius reaches zero, found by similar triangles.
    """
    top = np.asarray(primitive.p1, dtype=np.float64)
    base = np.asarray(primitive.p2, dtype=np.float64)
    radius_top = float(primitive.radius1)
    radius_base = float(primitive.radius2)
    axis = base - top

    if abs(radius_base - radius_top) < 1e-12:
        diagnostics.warning(
            "ERG_WRITE_DEGENERATE_CONE",
            "a cone with equal end radii is a cylinder and has no apex; it was skipped",
        )
        return None

    # Distance from the top rim back to the apex, along the axis.
    reach = radius_top / (radius_base - radius_top)
    apex = top - axis * reach
    points = [
        ("point1", format_vector(_placed(apex, transform))),
        ("point2", format_vector(_placed(base, transform))),
        (
            "point3",
            format_vector(_placed(base + _start_of_sweep(primitive) * radius_base, transform)),
        ),
    ]
    points.extend(_sector_point(primitive, transform))
    if radius_top > 0.0:
        points.append(("point5", format_vector(_placed(top, transform))))
    return "SHELL_CONE", points


def write_erg_from(
    model: pcc.gmm.GeometryModel,
    path: str | Path,
    *,
    name: str = "",
    strict: bool = False,
    on_diagnostic: Callable[[Diagnostic], None] | None = None,
) -> DiagnosticCollector:
    """Write *model* to *path* as an ESATAN geometry file."""
    target = Path(path)
    diagnostics = DiagnosticCollector(
        source=target.name,
        strict=strict,
        operation="Wrote ESATAN geometry",
        on_diagnostic=on_diagnostic,
    )
    writer = _Writer(model, diagnostics)
    lines = writer.run(name or model.name or "MODEL")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    diagnostics.report()
    return diagnostics


_SPELLINGS = _spellings()
