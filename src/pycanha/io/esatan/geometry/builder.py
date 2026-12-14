"""Interpret an ESATAN statement stream into a :class:`~pycanha.gmm.GeometryModel`.

The interpretation is a single forward pass with a symbol table, because the
language itself is sequential: a name must be declared before it is assigned,
and a shell must exist before it is combined or cut.

Everything the format can express that pycanha cannot is *dropped with a
diagnostic* rather than guessed at or silently approximated; the diagnostics
carry stable codes so a caller can tell an expected reduction from a surprise.

Three behaviours of the format are not obvious from a file alone and are worth
stating outright, because getting any of them backwards silently misplaces
geometry rather than raising:

* ``ROTATE`` applies three rotations about the **fixed** global axes in the
  order X, Y, Z, and composes with whatever transformation the object already
  carries -- so a rotation after a translation rotates that translation too.
* ``clear = TRUE`` discards the accumulated transformation **entirely**,
  translation included, before applying the new rotation.
* Within a surface, faces run with **parametric direction 1 varying fastest**,
  which is the order both ESATAN and STEP-TAS use, so ``nbase`` and ``ndelta``
  land on the same faces here as they do in the source.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pycanha_core as pcc

from pycanha.gmm.interfaces import EdgeInterface

# Imported from the defining modules rather than from `pycanha.gmm`: a model
# reaches this package through its own `io` accessor, so going through the
# package __init__ would close an import cycle.
from pycanha.gmm.materials import Color, OpticalMaterial
from pycanha.gmm.nongeometric import NonGeometricNode as ModelNode
from pycanha.gmm.scene import GeometryGroup, GeometryGroupCutted, GeometryItem
from pycanha.gmm.solids import LumpedSolid
from pycanha.gmm.thermalmesh import ThermalMesh, with_side
from pycanha.gmm.through import ThroughThickness as ThroughThicknessSetting
from pycanha.gmm.transformations import CoordinateTransformation

from ..includes import IncludeResolver
from ..lang import ast
from ..lang.diagnostics import DiagnosticCollector
from ..lang.evaluate import EvaluationError, as_float, as_int, as_vector, evaluate
from ..lang.interpreter import Interpreter
from ..lang.parser import INCLUDE_SUFFIXES as _INCLUDE_SUFFIXES
from ..lang.parser import parse_file
from .deferred import (
    DEFERRED_CALLS,
    ConductiveInterface,
    Deferred,
    FaceAttributes,
    GeometryReferenceGroup,
    KeepInsideCut,
    NonGeometricNode,
    SideLabel,
    SolidPrimitive,
    ThroughThickness,
)
from .mappings import (
    ACTIVITY,
    ACTIVITY_ALIASES,
    BOXES,
    GEOMETRY_ALTERING_PROCEDURES,
    OPTICAL_PROPERTIES,
    OPTICAL_ROW,
    PRIMITIVES,
    PRISMS,
    UNSET_VALUE,
    UNSUPPORTED_CONSTRUCTS,
    UNSUPPORTED_PRIMITIVES,
    Arguments,
    Note,
    SolidFace,
    box_faces,
    box_solid,
    bulk_from_triple,
    esatan_mesh_to_cuts,
    is_uninitialised_bulk,
    prism_faces,
    prism_solid,
    split_thickness,
)
from .palette import DEFAULT_COLOUR, colour_of
from .solids import (
    SurfacePatch,
    box_cells,
    cylinder_cells,
    cylinder_links_not_built,
    sector_sweep,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    import numpy.typing as npt

    from pycanha.gmm.through import ThroughThicknessKind
    from pycanha.io.diagnostics import Diagnostic

    from ..lang.evaluate import Value
    from .mappings import BoxAxes, PrismCorners

__all__ = ["read_erg_into"]

#: Declaration keywords that introduce a geometry symbol.
_GEOMETRY_KINDS = frozenset({"GEOMETRY", "SHELL", "ASSEMBLY"})

#: The fields of a BULK value, as the language names them, and their place in the
#: ``[density, specific heat, conductivity]`` triple.
_BULK_FIELDS = {"density": 0, "sp_heat": 1, "cond": 2}

#: Declaration keywords whose value is a plain number, string or point.
_VALUE_KINDS = frozenset({"REAL", "INTEGER", "LOGICAL", "STRING", "POINT", "COORDINATE"})

#: The variable kinds a shell keeps a reference to and follows when they change.
_FOLLOWED_KINDS = frozenset({"REAL", "POINT"})

#: The shell attributes, as opposed to shape parameters, that follow a variable.
_FOLLOWED_THICKNESS = frozenset({"thick", "thick1", "thick2"})

#: Solids read as lumped volume and surface nodes (the other solids are refused).
_LUMPED_SOLIDS = frozenset({"SOLID_RECTANGLE_POINTS", "SOLID_CYLINDER_POINTS"})

#: The through-thickness kinds the conduction build applies (pycanha.gmm.through).
_THROUGH_KINDS = frozenset({"BULK", "NONE", "EFFECTIVE"})

#: A model's temperatures are in degrees Celsius; tables are held in kelvin.
_CELSIUS_TO_KELVIN = 273.15

#: A cutter's sense, on a core whose cut groups hold one per cutter (None on
#: one without: there only a box or a prism can keep what it encloses).
_CUT_SENSE: Any = getattr(pcc.gmm, "CutSense", None)
_KEEP_INSIDE: Any = None if _CUT_SENSE is None else _CUT_SENSE.KEEP_INSIDE
_KEEP_OUTSIDE: Any = None if _CUT_SENSE is None else _CUT_SENSE.KEEP_OUTSIDE

#: Statements that transform an already-built object rather than creating one.
_TRANSFORMS = frozenset({"ROTATE", "TRANSLATE"})

#: Both surfaces, in the order ESATAN numbers them.
_BOTH_SIDES = (1, 2)

#: Where each attribute sits in a POINT's and a COORDINATE's value, lower-cased.
#: A COORDINATE holds its three angles first, then its origin.
_VALUE_PARTS: dict[str, dict[str, int]] = {
    "POINT": {"x": 0, "y": 1, "z": 2},
    "COORDINATE": {"angle_1": 0, "angle_2": 1, "angle_3": 2, "x": 3, "y": 4, "z": 5},
}

#: The attributes an edit of a built shell applies (or reports as dropped);
#: any other one -- a shape parameter such as XMAX or POINT2 -- is not applied.
_SHELL_ATTRIBUTE = re.compile(
    r"(?:nodes|ratio|meshtype|meshpositions)[123]|(?:side|opt|colour|label|model|criticality"
    r"|insulation)[12]|(?:bulk|thick|nbase|ndelta)[12]?|ndelta[12]_[12]|composition"
    r"|analysis_type|through_cond|conductance|emittance"
)

#: The two per-calculation activity selectors, in the order ACTIVITY pairs them.
_ACTIVITY_ATTRIBUTES = ("radiative_active_side", "conductive_active_side")

#: DEFINE_GEOMETRY_ATTRIBUTES names its per-surface attributes without a side
#: number and applies them to the surfaces listed in ``shell_surfaces``; these
#: are the side-numbered spellings the primitives use for the same attributes.
_SIDELESS_ATTRIBUTES = {
    "optical": "opt",
    "colour": "colour",
    "activity": "side",
    "label": "label",
    "criticality": "criticality",
    "insulation": "insulation",
    "model": "model",
}


#: The primitives that are flat, and so cut as the plane they lie in.
_FLAT_PRIMITIVES = (pcc.gmm.Rectangle, pcc.gmm.Triangle, pcc.gmm.Quadrilateral, pcc.gmm.Disc)

#: Edge of the box that stands for a half-space when a flat shell cuts (m).  It
#: only has to reach past every model this reads.
_HALF_SPACE_SIZE = 1.0e3

#: Largest cosine between two box edges read as a right angle.
_RIGHT_ANGLE_TOL = 1.0e-9


#: The environment of an optical row that names none.
_DEFAULT_ENVIRONMENT = "default"


def _environment_key(environment: str | None) -> str | None:
    """A property environment as compared: stripped and lower-cased."""
    if environment is None:
        return None
    return environment.strip().lower() or None


def _frame_with_z(direction: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """A rotation whose third axis is *direction* (normalised)."""
    z = direction / float(np.linalg.norm(direction))
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, z)
    x /= float(np.linalg.norm(x))
    return np.column_stack([x, np.cross(z, x), z])


def _rotation_matrix(x_ang: float, y_ang: float, z_ang: float) -> npt.NDArray[np.float64]:
    """Rotation for ESATAN's three angles, in radians.

    The three rotations are anticlockwise about the **fixed** global axes and
    are applied in the order X, then Y, then Z, so the combined matrix is
    ``Rz @ Ry @ Rx``.  This is not what a naive "XYZ Euler angles" helper
    produces -- most build the reverse product -- so the matrix is written out
    rather than delegated.
    """
    cx, sx = math.cos(x_ang), math.sin(x_ang)
    cy, sy = math.cos(y_ang), math.sin(y_ang)
    cz, sz = math.cos(z_ang), math.sin(z_ang)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return np.asarray(rot_z @ rot_y @ rot_x, dtype=np.float64)


def _transformation(
    translation: npt.ArrayLike, rotation: npt.ArrayLike
) -> pcc.gmm.CoordinateTransformation:
    """Build a transformation, meeting the core's array layout requirements."""
    return CoordinateTransformation(
        np.asarray(translation, dtype=np.float64),
        np.asfortranarray(rotation, dtype=np.float64),
    )


@dataclasses.dataclass
class _Binding:
    """A shell that follows the REAL and POINT variables it was given by name."""

    item: GeometryItem
    call: ast.Call
    keys: dict[str, str]
    """Each argument given a variable by name, and that variable."""
    inputs: dict[str, Value]
    """Every name the call read, with the value it had when the shell was built."""
    overridden: set[str] = dataclasses.field(default_factory=set)
    """Arguments set on the shell itself since, which no longer follow."""


@dataclasses.dataclass
class _LanguageState:
    """What the builder tracks about the language itself rather than the geometry."""

    shell_inputs: set[str] = dataclasses.field(default_factory=set)
    """The variables a shell was built from and does not follow (see ``_Builder._store_value``)."""
    bindings: dict[str, list[_Binding]] = dataclasses.field(default_factory=dict)
    """The shells that follow each variable (see ``_Builder._follow``)."""
    vectors: dict[str, int] = dataclasses.field(default_factory=dict)
    """Geometry vectors (``GEOMETRY c[3];``) and their sizes."""
    node_aliases: dict[str, str] = dataclasses.field(default_factory=dict)
    """Geometry names given a node without geometry (``G = N;``), and that node's name."""
    tables: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = dataclasses.field(
        default_factory=dict
    )
    """DEFINE_PROPERTY tables over the temperature, by name, as (T [K], value)."""


class _Builder:
    """One pass over the statements of one model."""

    def __init__(
        self,
        model: pcc.gmm.GeometryModel,
        diagnostics: DiagnosticCollector,
        *,
        prop_env: str | None = None,
    ) -> None:
        self.model = model
        self.diagnostics = diagnostics
        #: The property environment whose optical rows are used, lower-cased;
        #: None for the default rows.
        selected = _environment_key(prop_env)
        self.prop_env = None if selected == _DEFAULT_ENVIRONMENT else selected
        self.geometries: dict[str, GeometryItem | GeometryGroup | GeometryGroupCutted] = {}
        self.bulks: dict[str, pcc.gmm.BulkMaterial | None] = {}
        #: Every bulk's ``[density, specific heat, conductivity]`` as last set,
        #: so that one field can be assigned (``X.COND = ...``) or read.
        self.bulk_values: dict[str, list[float]] = {}
        self.opticals: dict[str, OpticalMaterial] = {}
        #: Every optical row read, by optical and then by environment (lower-cased,
        #: "default" for the default row), as the six values a material holds.
        self._optical_rows: dict[str, dict[str, list[float]]] = {}
        #: Rows of an environment other than the selected one, as written.
        self._unused_rows: list[str] = []
        self.variables: dict[str, Value] = {}
        self.declared: dict[str, str] = {}
        #: Arrays under construction, as ``name -> elements``.  Held as lists so
        #: an element write stays O(1); frozen into the tuple :attr:`variables`
        #: holds each time one changes, which is what expressions read.
        self.arrays: dict[str, list[Value]] = {}
        #: Elements of each array that no assignment has reached yet, so that
        #: reading one can be reported.
        self.unassigned: dict[str, set[int]] = {}
        #: Arrays declared with more than one dimension, with their extents.
        #: Their elements are held in :attr:`arrays` row by row (the last
        #: subscript runs fastest), which is how an initialiser fills them.
        self.multi_dim: dict[str, tuple[int, ...]] = {}
        self.senses: dict[str, int] = {}
        self.box_axes: dict[str, BoxAxes] = {}
        self.prism_corners: dict[str, PrismCorners] = {}
        self.consumed: set[str] = set()
        self.unhandled: list[ast.Statement] = []
        self._order: list[str] = []
        self._boxes: dict[str, tuple[int, bool, str | None]] = {}
        """Boxes still read as geometry, as (definition line, is meshed, file)."""
        self._prisms: dict[str, tuple[int, int, bool, str | None]] = {}
        """Prisms still read as geometry, as (line, wall count, is meshed, file)."""
        self._skipped: dict[str, str] = {}
        """Names deliberately not built, and the construct that each one was."""
        #: SHELL_HALF_SPACE names (planes that only ever cut), and the names
        #: whose cut was made of half spaces placed where they stood then.
        self._half_spaces: set[str] = set()
        self._plane_cutters: set[str] = set()
        self._removed: list[GeometryItem] = []
        """Geometries taken out by REMOVE_FACE (whole face pairs).  The objects
        themselves are kept: an id() of a dropped wrapper can be reused."""
        self._faces: dict[str, list[GeometryItem]] = {}
        """The faces of each decomposed box / prism, in ESATAN's order, as built
        (REMOVE_FACE counts face pairs over all of them, removed or not)."""
        self._released: set[str] = set()
        """Parts DELETE_GEOMETRY moved out of the hierarchy: free to be used
        again, but outside the model geometry until they are."""
        self._deleted: list[GeometryItem | GeometryGroup | GeometryGroupCutted] = []
        """Geometries DELETE_GEOMETRY took out, kept alive but never attached."""
        self._rebound: list[object] = []
        """Group members replaced by a later definition of their name (kept alive)."""
        self._retired: list[object] = []
        """Objects replaced by a renamed copy (kept alive, never attached)."""
        self.deferred = Deferred()
        """Statements understood but not applied to the model, kept as records."""
        self._core_names: dict[str, str] = {}
        """The name in the model of each name the file uses (see _core_name)."""
        self._taken_names: set[str] = set()
        """Every name given in the model so far, lower-cased."""
        #: NON_GEOMETRIC_THERMAL_NODE symbols, by name, and for each the sum
        #: that last named it with the node's place among that sum's shapes.
        self._nodes: dict[str, ModelNode] = {}
        self._node_owners: dict[str, tuple[str, int]] = {}
        #: The language's own bookkeeping, kept in one place.
        self._language = _LanguageState()

    # -- entry point -------------------------------------------------------

    def run(self, parsed: ast.ModelFile, *, number_automatically: bool = True) -> None:
        """Interpret every statement, then attach whatever ended up at the top."""
        # The interpreter runs the control flow and hands every other statement
        # to `execute`; diagnostics name the file each statement comes from.
        Interpreter(self, self.diagnostics, prefix="ERG").run(parsed.statements)
        self.diagnostics.current_source = None
        self._number_automatically(self._attach_roots(parsed.name), apply=number_automatically)
        self._attach_nodes(parsed.name)
        self._report_partial_edges()
        self._report_through_thickness()
        for name, (line, _meshed, source) in self._boxes.items():
            # Reported here rather than where the box was built, because until
            # every statement has been seen it is not known whether the box was
            # geometry or a cutting tool -- and a cutter's faces never exist.
            # The faces and their cells are numbered in ESATAN's order
            # (box_faces), so no node-order warning is needed.
            self.diagnostics.info(
                "ERG_BOX_DECOMPOSED",
                f"'{name}' is a box; it becomes a group of six flat faces, one geometry each, "
                "so a reference to the box as a single primitive will not resolve",
                line=line,
                source=source,
            )
        for name, (line, walls, _meshed, source) in self._prisms.items():
            # Deferred for the same reason as the box above: a prism used as a
            # cutter is read as a closed solid, and never had these walls.  The
            # walls P1P2, P2P3, P3P1 with the height second are ESATAN's order.
            self.diagnostics.info(
                "ERG_PRISM_DECOMPOSED",
                f"'{name}' is a triangular prism; it becomes a group of {walls} side walls, "
                "with no end caps -- the prism has none",
                line=line,
                source=source,
            )
        self._report_environments()
        self.deferred.apply(self.diagnostics)
        self._report_unhandled()

    def _report_environments(self) -> None:
        """Say which optical rows went unused, and whether the selection matched any."""
        if self._unused_rows:
            selected = f"'{self.prop_env}'" if self.prop_env else "the default rows"
            self.diagnostics.info(
                "ERG_PROPERTY_ENVIRONMENT",
                f"{len(self._unused_rows)} optical row(s) of another environment are not used "
                f"(prop_env selects {selected}): {', '.join(self._unused_rows[:5])}"
                + (" ..." if len(self._unused_rows) > 5 else ""),
            )
        if self.prop_env and not any(self.prop_env in rows for rows in self._optical_rows.values()):
            self.diagnostics.warning(
                "ERG_PROPERTY_ENVIRONMENT_MISSING",
                f"no optical has a row for the environment '{self.prop_env}'; every optical "
                "uses its default row",
            )

    def _report_unhandled(self) -> None:
        """Name every statement the dispatch had no branch for.

        Without this the list is collected and forgotten, which is the one
        outcome the reader is not allowed to produce: a statement that changes
        the model, skipped in silence.  Naming them is also how an unrecognised
        construct becomes a mapping to write rather than a mystery.
        """
        if not self.unhandled:
            return
        kinds = sorted({_describe_statement(statement) for statement in self.unhandled})
        self.diagnostics.warning(
            "ERG_UNHANDLED_STATEMENT",
            f"{len(self.unhandled)} statement(s) had no reader mapping and were ignored: "
            f"{', '.join(kinds)}",
        )

    def _attach_roots(
        self, model_name: str
    ) -> list[GeometryItem | GeometryGroup | GeometryGroupCutted]:
        """Register the model's geometry; return what was attached, in order.

        That is the geometry named like the model, when the file defines one.
        A file without it gets every geometry nothing else took ownership of.
        A plain alias (``A = B;``) gives one object two names, and both are
        unconsumed, so the same object can reach here twice.  Attaching it twice
        is an error in the core, and the file that produced it is perfectly
        legal, so the second name is skipped rather than allowed to raise.
        """
        roots = [
            name
            for name in self._order
            if name not in self.consumed
            and name not in self._released
            and name not in self._half_spaces
        ]
        unused = sorted(name for name in self._half_spaces if name not in self.consumed)
        if unused:
            self.diagnostics.warning(
                "ERG_HALF_SPACE_UNUSED",
                f"{len(unused)} half space(s) cut nothing; a half space has no surface, so "
                f"nothing of it is in the model: {', '.join(unused[:5])}",
            )
        main = self.geometries.get(model_name) if model_name else None
        if main is not None and not self._is_removed(main):
            # The model is what the geometry named like it reaches; everything
            # else the file builds stays out of it.
            self.model.add(main)
            unreached = [name for name in roots if self.geometries[name] is not main]
            if unreached:
                count = (
                    "1 top-level geometry is"
                    if len(unreached) == 1
                    else f"{len(unreached)} top-level geometries are"
                )
                self.diagnostics.info(
                    "ERG_UNREACHED_GEOMETRY",
                    f"{count} not part of '{model_name}', the geometry named like the model, "
                    f"and left out: {', '.join(unreached[:5])}"
                    + (" ..." if len(unreached) > 5 else ""),
                )
            return [main]
        attached: dict[int, GeometryItem | GeometryGroup | GeometryGroupCutted] = {}
        for name in roots:
            geometry = self.geometries[name]
            if id(geometry) in attached or self._is_removed(geometry):
                continue
            attached[id(geometry)] = geometry
            self.model.add(geometry)
        if len(roots) > 1:
            self.diagnostics.info(
                "ERG_MULTIPLE_ROOTS",
                f"{model_name or 'the model'} has {len(roots)} unreferenced top-level "
                f"geometries, all attached to the root: {', '.join(roots)}",
            )
        return list(attached.values())

    def _number_automatically(
        self,
        roots: Sequence[GeometryItem | GeometryGroup | GeometryGroupCutted],
        *,
        apply: bool = True,
    ) -> None:
        """Number every active side that has no ``nbase``, as ESATAN does.

        ESATAN walks the model hierarchy in order -- the operands of each
        combination as written, depth first -- and gives such a side one number
        per face pair, from 1 and then on from the last number it gave.  A
        surface's numbers are one unbroken run: when the next numbers are
        broken by one a side of the model states, the run starts after it, and
        the numbers it passed over stay unused.  A shell with neither side
        numbered takes the same numbers on both.  A node without geometry and
        without ``node_number`` takes the next number where it stands in the
        model, in the same sequence; a stated node number is skipped as a
        stated side number is.  The numbers are not in the
        file, so they are ESATAN's only for a file read whole, and only when
        nothing ESATAN would number too was left out of the read: both are
        reported.  Without *apply* the sides stay unnumbered, and are reported.
        """
        entries = self._in_model_order(roots)
        pending: list[tuple[GeometryItem | ModelNode, list[int]]] = []
        for entry in entries:
            if isinstance(entry, GeometryItem):
                sides = _unnumbered_sides(entry.thermal_mesh)
                if sides:
                    pending.append((entry, sides))
            elif entry.node_number <= 0:
                pending.append((entry, []))
        if not pending:
            return
        if not apply:
            self.diagnostics.warning(
                "ERG_NO_NODE_NUMBERS",
                f"{len(pending)} surface(s) or node(s) have no node number and were left "
                "unnumbered: "
                + ", ".join(entry.name for entry, _ in pending[:5])
                + (" ..." if len(pending) > 5 else ""),
            )
            return
        stated = {
            number
            for entry in entries
            if isinstance(entry, GeometryItem)
            for number in _stated_numbers(entry.thermal_mesh)
        }
        stated.update(node.node_number for node in self._nodes.values() if node.node_number > 0)
        following = 1
        for entry, sides in pending:
            count = entry.thermal_mesh.num_face_pairs if isinstance(entry, GeometryItem) else 1
            start = following
            clash = [number for number in range(start, start + count) if number in stated]
            while clash:
                start = clash[-1] + 1
                clash = [number for number in range(start, start + count) if number in stated]
            if isinstance(entry, GeometryItem):
                for side in sides:
                    setattr(entry.thermal_mesh, f"node{side}_start", start)
                    setattr(entry.thermal_mesh, f"node{side}_step", 1)
            else:
                entry.node_number = start
            following = start + count
        self.diagnostics.info(
            "ERG_AUTO_NODE_NUMBERS",
            f"{len(pending)} surface(s) or node(s) have no node number and were numbered as "
            f"ESATAN numbers them, from 1 to {following - 1} in the order of the model; the "
            "numbers are ESATAN's for this file read whole",
        )
        if self._skipped:
            self.diagnostics.warning(
                "ERG_AUTO_NUMBERS_UNCERTAIN",
                "ESATAN numbers what this read left out too, in its place in the model, so the "
                "automatic numbers after it may differ: "
                + ", ".join(f"{name} ({kind})" for name, kind in list(self._skipped.items())[:5])
                + (" ..." if len(self._skipped) > 5 else ""),
            )

    def _in_model_order(
        self, roots: Sequence[GeometryItem | GeometryGroup | GeometryGroupCutted]
    ) -> list[GeometryItem | ModelNode]:
        """Every surface and node without geometry the model holds, in its order, depth first.

        A sum lists its operands as written, so a node sits among the shapes
        of the sum that names it, where it was named; a node no sum names
        comes last.
        """
        names = {id(geometry): name for name, geometry in self.geometries.items()}
        held: dict[str, list[tuple[int, ModelNode]]] = {}
        free: list[ModelNode] = []
        for name, node in self._nodes.items():
            owner = self._node_owners.get(name)
            if owner is None:
                free.append(node)
            else:
                held.setdefault(owner[0], []).append((owner[1], node))
        entries: list[GeometryItem | ModelNode] = []
        seen: set[int] = set()

        def walk(geometry: object) -> None:
            if id(geometry) in seen:
                return
            seen.add(id(geometry))
            if isinstance(geometry, GeometryItem):
                entries.append(geometry)
                return
            children: list[object] = []
            if isinstance(geometry, GeometryGroupCutted):
                children = list(geometry.targets)
            elif isinstance(geometry, GeometryGroup):
                children = list(geometry.children)
            nodes = [
                (min(at, len(children)), node)
                for at, node in held.get(names.get(id(geometry), ""), [])
            ]
            for place, child in enumerate([*children, None]):
                entries.extend(node for at, node in nodes if at == place)
                if child is not None:
                    walk(child)

        for root in roots:
            walk(root)
        return [*entries, *free]

    # -- statement dispatch ------------------------------------------------

    def execute(self, statement: ast.Statement) -> None:
        """Apply one statement that is not control flow (:class:`Executor`)."""
        if self._language.vectors:
            # An element of a geometry vector is an object of its own, named
            # as the source model labels it: `c[2]`.  The subscript is
            # evaluated here, where the statement runs, as it may be a loop's.
            named = self._with_vector_elements(statement)
            if named is None:
                return
            statement = named
        self._statement(statement)

    def _with_vector_elements(self, statement: ast.Statement) -> ast.Statement | None:
        """*statement* with every element of a geometry vector named; None if refused."""
        line = statement.line
        if isinstance(statement, ast.Assignment):
            target = statement.target
            if target.subscript and target.name in self._language.vectors:
                element = self._vector_element(target.name, target.subscript, line)
                if element is None:
                    return None
                target = dataclasses.replace(
                    target, path=(element, *target.element_path), subscript=(), element_path=()
                )
            value = self._vector_refs(statement.value, line)
            return dataclasses.replace(statement, target=target, value=value)
        if isinstance(statement, ast.CallStmt):
            return dataclasses.replace(
                statement,
                args={key: self._vector_refs(arg, line) for key, arg in statement.args.items()},
                positional=tuple(self._vector_refs(arg, line) for arg in statement.positional),
            )
        if isinstance(statement, ast.Declaration) and statement.init is not None:
            return dataclasses.replace(statement, init=self._vector_refs(statement.init, line))
        if isinstance(statement, ast.Delete):
            names = list(statement.names)
            for name, subscript in statement.elements:
                if name in self._language.vectors:
                    element = self._vector_element(name, subscript, line)
                    names.extend([element] if element is not None else [])
            rest = tuple(
                item for item in statement.elements if item[0] not in self._language.vectors
            )
            return dataclasses.replace(statement, names=tuple(names), elements=rest)
        return statement

    def _vector_element(self, name: str, subscript: Sequence[ast.Expr], line: int) -> str | None:
        """The name of element ``name[k]`` of a geometry vector, or None (reported)."""
        count = self._language.vectors[name]
        position = self._evaluate(subscript[0], line) if len(subscript) == 1 else None
        try:
            index = as_int(position) if position is not None else 0
        except EvaluationError:
            index = 0
        if not 1 <= index <= count:
            self.diagnostics.error(
                "ERG_ARRAY_INDEX_RANGE",
                f"an element of '{name}' outside the declared {name}[1..{count}] is named; "
                "the statement was skipped",
                line=line,
            )
            return None
        return f"{name}[{index}]"

    def _vector_refs(self, expr: ast.Expr, line: int) -> ast.Expr:
        """*expr* with each ``c[k]`` of a geometry vector replaced by the element's name."""
        if (
            isinstance(expr, ast.Index)
            and expr.name in self._language.vectors
            and len(expr.target.path) == 1
        ):
            element = self._vector_element(expr.name, expr.indices, line)
            name = element if element is not None else f"{expr.name}[?]"
            return ast.Ref((name,), line=expr.line, end_line=expr.end_line, source=expr.source)
        if isinstance(expr, ast.BinOp):
            return dataclasses.replace(
                expr,
                left=self._vector_refs(expr.left, line),
                right=self._vector_refs(expr.right, line),
            )
        if isinstance(expr, ast.UnaryOp):
            return dataclasses.replace(expr, operand=self._vector_refs(expr.operand, line))
        if isinstance(expr, ast.Vector | ast.Array):
            return dataclasses.replace(
                expr, items=tuple(self._vector_refs(item, line) for item in expr.items)
            )
        if isinstance(expr, ast.Call):
            return dataclasses.replace(
                expr,
                args={key: self._vector_refs(arg, line) for key, arg in expr.args.items()},
                positional=tuple(self._vector_refs(arg, line) for arg in expr.positional),
            )
        return expr

    def value(self, expr: ast.Expr, line: int, *, quiet: bool = False) -> Value | None:
        """Evaluate a test or a loop's inputs for the interpreter (:class:`Executor`)."""
        return self._evaluate(expr, line, quiet=quiet)

    def _statement(self, statement: ast.Statement) -> None:
        if isinstance(statement, ast.Declaration):
            self._declaration(statement)
        elif isinstance(statement, ast.Assignment):
            self._assignment(statement)
        elif isinstance(statement, ast.CallStmt):
            self._call_statement(statement)
        elif isinstance(statement, ast.Delete):
            for name in statement.names:
                self._delete(name, statement.line)
            for name, _subscript in statement.elements:
                self.diagnostics.unsupported(
                    "ERG_DELETE_ELEMENT",
                    f"DELETE of '{name}[...]' was not applied: deleting one element or one "
                    "property environment is not read",
                    line=statement.line,
                )
        elif isinstance(statement, ast.Include):
            # parse_file already spliced the included statements in.
            pass
        elif isinstance(statement, ast.ProcedureDef):
            self.diagnostics.unsupported(
                "ERG_USER_PROCEDURE",
                f"'{statement.name}' is a user-defined procedure: it is not run, so a call to "
                "it is not applied",
                line=statement.line,
            )
        elif isinstance(statement, ast.Define):
            self.diagnostics.unsupported(
                "ERG_DEFINE",
                f"DEFINE {statement.symbol} needs a textual substitution pass, which is not "
                "performed; occurrences of the symbol will not be replaced",
                line=statement.line,
            )
        else:
            self.unhandled.append(statement)

    def _declaration(self, statement: ast.Declaration) -> None:
        kind = statement.kind.upper()
        if statement.name in self.declared:
            self.diagnostics.warning(
                "ERG_REDECLARED",
                f"'{statement.name}' is declared more than once",
                line=statement.line,
            )
        self.declared[statement.name] = kind
        if statement.dims and kind in _VALUE_KINDS:
            self._declare_array(statement, kind)
            return
        if statement.dims and kind in _GEOMETRY_KINDS:
            self._declare_vector(statement, kind)
            return
        if statement.init is None:
            return
        init = statement.init
        if kind in _VALUE_KINDS:
            self._store_value(statement.name, init, statement.line)
        elif kind == "BULK":
            self._store_bulk(statement.name, init, statement.line)
        elif kind == "OPTICAL":
            environment = (
                statement.dims[0].name
                if len(statement.dims) == 1
                and isinstance(statement.dims[0], ast.Ref)
                and len(statement.dims[0].path) == 1
                else None
            )
            self._store_optical(statement.name, init, environment, statement.line)
        elif kind == "GROUP":
            self._defer_group(statement.name, init)
        elif isinstance(init, ast.Call) and init.name.upper() in DEFERRED_CALLS:
            self._assign_call(statement.name, init, statement.line)
        else:
            self.unhandled.append(statement)

    def _declare_vector(self, statement: ast.Declaration, kind: str) -> None:
        """``GEOMETRY c[3];``: elements c[1] to c[3], each a geometry of its own."""
        size = self._evaluate(statement.dims[0], statement.line) if len(statement.dims) == 1 else 0
        try:
            count = as_int(size) if size is not None else 0
        except EvaluationError:
            count = 0
        if count <= 0:
            self.diagnostics.unsupported(
                "ERG_GEOMETRY_VECTOR",
                f"'{statement.name}' is a {len(statement.dims)}-dimensional set of geometries "
                "or has no size that could be read: none of its elements is in the model",
                line=statement.line,
            )
            return
        self._language.vectors[statement.name] = count
        for index in range(1, count + 1):
            self.declared[f"{statement.name}[{index}]"] = kind

    def _assignment(self, statement: ast.Assignment) -> None:
        target = statement.target
        if target.element_path:
            self.diagnostics.unsupported(
                "ERG_ELEMENT_ATTRIBUTE",
                f"'{target.name}[...].{'.'.join(target.element_path)}' was not applied: an "
                "attribute of one array element is not read",
                line=statement.line,
            )
            return
        if target.attribute is not None:
            self._dotted_override(statement)
            return
        if target.subscript and self._subscripted_assignment(statement):
            return

        name = target.name
        kind = self.declared.get(name, "")
        value = statement.value

        if kind == "BULK":
            self._store_bulk(name, value, statement.line)
        elif kind == "OPTICAL":
            self._store_optical(name, value, None, statement.line)
        elif kind == "GROUP":
            self._defer_group(name, value)
        elif isinstance(value, ast.Call):
            self._assign_call(name, value, statement.line)
        elif isinstance(value, ast.BinOp) and value.op in "+-" and kind not in _VALUE_KINDS:
            # A sum given to a number or a point is arithmetic, not a combination.
            self._assign_composition(name, value, statement.line)
        elif isinstance(value, ast.Ref) and value.name in self.geometries:
            # `MODEL = X;` and other plain aliases name an existing object
            # rather than creating one; ESATAN drops such names on export too.
            # The new name takes the old one's place: whatever the alias ends up
            # inside, the object is inside it, and leaving the old name looking
            # like a top-level geometry would attach that object a second time.
            self._register(name, self.geometries[value.name])
            self.consumed.add(value.name)
        elif isinstance(value, ast.Ref) and (node := self._node_name(value.name)) is not None:
            # `G = N;` with N a node without geometry: G names the node, and a
            # sum that takes G takes the node.
            self._language.node_aliases[name] = node
        elif kind in _GEOMETRY_KINDS:
            self.diagnostics.unsupported(
                "ERG_UNKNOWN_GEOMETRY_VALUE",
                f"cannot build geometry '{name}' from this expression",
                line=statement.line,
            )
        else:
            self._store_value(name, value, statement.line)

    def _subscripted_assignment(self, statement: ast.Assignment) -> bool:
        """``X[...] = value``: an array element, or a row of a property environment.

        The two are spelled identically and only the declaration separates
        them: an array element where the name was declared as an array, a
        property environment everywhere else.  Returns False for a subscript
        that is neither, which is then read as a plain assignment.
        """
        target = statement.target
        if target.name in self.arrays:
            self._assign_element(statement, target.name)
        elif self.declared.get(target.name) in _GEOMETRY_KINDS:
            self.diagnostics.unsupported(
                "ERG_GEOMETRY_VECTOR",
                f"an element of '{target.name}' was not built: vectors of geometries are not read",
                line=statement.line,
            )
        elif target.name in self.multi_dim:
            self.diagnostics.unsupported(
                "ERG_ARRAY_DIMENSIONS",
                f"'{target.name}' is a multi-dimensional array whose extents could not be "
                "read, so the assignment was skipped",
                line=statement.line,
            )
        elif target.environment is not None and self.declared.get(target.name) == "OPTICAL":
            self._store_optical(target.name, statement.value, target.environment, statement.line)
        elif target.environment is not None:
            # Only optical properties have environments.
            self.diagnostics.warning(
                "ERG_PROPERTY_ENVIRONMENT",
                f"property environment '{target.environment}' on '{target.name}' ignored: "
                "only an OPTICAL has environments",
                line=statement.line,
            )
        else:
            return False
        return True

    def _node_name(self, name: str) -> str | None:
        """The node without geometry *name* stands for, itself or by an alias; else None."""
        if name in self._nodes:
            return name
        return self._language.node_aliases.get(name)

    def _assign_call(self, name: str, call: ast.Call, line: int) -> None:
        function = call.name.upper()
        if function in PRIMITIVES or function in BOXES or function in PRISMS:
            followed = self._followed_arguments(call) if function in PRIMITIVES else {}
            unfollowed = [expr for key, expr in call.args.items() if key not in followed]
            self._language.shell_inputs.update(_names_read(*unfollowed, *call.positional))
            self._build_shell(function, name, call, line)
        elif function == "SHELL_HALF_SPACE":
            self._half_space(name, call, line)
        elif function in UNSUPPORTED_PRIMITIVES:
            self._skipped[name] = call.name
            self.diagnostics.unsupported(
                "ERG_UNSUPPORTED_PRIMITIVE",
                f"{call.name} ('{name}') was skipped: {UNSUPPORTED_PRIMITIVES[function]}",
                line=line,
            )
        elif function in _TRANSFORMS:
            self._apply_transform(function, call, line, name)
        elif function == "SINGLE_COMBINATION":
            self._single_combination(name, call, line)
        elif function == "ASSEMBLE":
            self._assemble(name, call, line)
        elif function == "NON_GEOMETRIC_THERMAL_NODE":
            self._defer_construct(name, call, line)
            self._non_geometric_node(name, call, line)
        elif function in UNSUPPORTED_CONSTRUCTS or function.startswith("SOLID_"):
            self._solid_or_refusal(name, call, line)
        elif function == "DEFINE_PROPERTY":
            self._property_table(name, call, line)
        elif function in DEFERRED_CALLS:
            self.deferred.add_call(
                name, call.name, self._record_arguments(call), source=call.source, line=line
            )
        else:
            self._store_value(name, call, line)

    def _build_shell(self, function: str, name: str, call: ast.Call, line: int) -> None:
        """A shell primitive, a box or a prism, by the table that names it."""
        if function in PRIMITIVES:
            self._build_item(name, call, line)
        elif function in BOXES:
            self._build_box(name, call, line)
        else:
            self._build_prism(name, call, line)

    def _solid_or_refusal(self, name: str, call: ast.Call, line: int) -> None:
        """A lumped solid this reader builds, or a construct it refuses by name."""
        function = call.name.upper()
        if function in _LUMPED_SOLIDS and self._lumped_solid(name, call, line):
            return
        # A solid is meshed in volume, which has no representation here; read
        # as a value it would vanish with only a note that it did.
        reason = UNSUPPORTED_CONSTRUCTS.get(
            function, "a solid is meshed in volume, which is not represented"
        )
        self._skipped[name] = call.name
        self.diagnostics.unsupported(
            "ERG_UNSUPPORTED_CONSTRUCT",
            f"{call.name} ('{name}') was skipped: {reason}",
            line=line,
        )
        self._defer_construct(name, call, line)

    def _lumped_solid(self, name: str, call: ast.Call, line: int) -> bool:
        """A lumped-parameter box or cylinder: surface shells here, volume nodes in the model.

        The surface nodes are one shell per boundary cell face, radiating from
        side 1 only, with no thickness (so no capacity) and no conduction of
        their own; they form a group under *name*, so the solid is summed and
        moved like any shape.  The volume nodes and the conductors go to the
        model's lumped solids.  A cylinder's conductors around the axis are not
        built until their factors are known, and that is reported.  Returns False, building
        nothing, for a form this does not read (refused as before).
        """
        holder: list[LumpedSolid] | None = getattr(self.model, "lumped_solids", None)
        args = self._arguments(call)
        counts = (args.integer("nodes1", 1), args.integer("nodes2", 1), args.integer("nodes3", 1))
        uniform = all(
            args.text(f"meshtype{d}", "regular").lower() == "regular"
            and args.real(f"ratio{d}", 1.0) == 1.0
            for d in (1, 2, 3)
        )
        bulk = self._lookup_bulk(call, args, "bulk", line) if "bulk" in call.args else None
        if (
            holder is None
            or bulk is None
            or not uniform
            or min(counts) < 1
            or "nbasevolume" not in args
            or not args.text("analysis_type", "Lumped Parameter").lower().startswith("lumped")
        ):
            return False
        base, step = args.integer("nbasevolume", 0), args.integer("ndeltavolume", 1)
        sweep = 2.0 * math.pi
        try:
            if call.name.upper() == "SOLID_RECTANGLE_POINTS":
                corner = args.point("point1")
                edges = tuple(args.point(f"point{p}") - corner for p in (2, 4, 5))
                cells = box_cells(corner, (edges[0], edges[1], edges[2]), counts, base, step)
            else:
                ends = (args.point("point1"), args.point("point2"), args.point("point3"))
                if "point4" in args:
                    sweep = sector_sweep(*ends, args.point("point4"))
                cells = cylinder_cells(*ends, counts, base, step, sweep)
        except EvaluationError:
            return False
        optical = self._lookup_optical(call, "optical", line) if "optical" in call.args else None
        items = [self._solid_face(name, face, bulk, optical) for face in cells.faces]
        self._register(name, GeometryGroup(self._core_name(name), items))
        solid = LumpedSolid(name, bulk, cells.volume_nodes, cells.links)
        missing = (
            cylinder_links_not_built(counts, sector=sweep < 2.0 * math.pi - 1e-12)
            if call.name.upper() == "SOLID_CYLINDER_POINTS"
            else []
        )
        if missing:
            self.diagnostics.unsupported(
                "ERG_SOLID_CONDUCTORS",
                f"some conductors of the solid cylinder '{name}' are not built, their factors "
                f"not being known: {', '.join(missing)}; its nodes and the rest are",
                line=line,
            )
        holder.append(solid)
        return True

    def _solid_face(
        self,
        name: str,
        face: SurfacePatch,
        bulk: pcc.gmm.BulkMaterial,
        optical: OpticalMaterial | None,
    ) -> GeometryItem:
        """The shell of one surface node of a lumped solid."""
        first, second, third = face.points
        if face.kind == "rectangle":
            primitive: Any = pcc.gmm.Rectangle(first, second, third)
        elif face.kind == "cylinder":
            primitive = pcc.gmm.Cylinder(first, second, third, face.radius, *face.angles)
        else:
            primitive = pcc.gmm.Disc(first, second, third, *face.radii, *face.angles)
        mesh = ThermalMesh()
        mesh.node1_start = mesh.node2_start = face.node_number
        mesh.side1_material = mesh.side2_material = bulk
        if optical is not None:
            mesh.side1_optical = mesh.side2_optical = optical
        mesh.radiative_active_side = pcc.gmm.ActiveSide.SIDE1
        mesh.conductive_active_side = pcc.gmm.ActiveSide.NONE
        return GeometryItem(self._core_name(f"{name}_s{face.node_number}"), primitive, mesh)

    def _defer_construct(self, name: str, call: ast.Call, line: int) -> None:
        """Keep a non-geometric node or a solid as a record."""
        function = call.name.upper()
        arguments = self._record_arguments(call)
        if function == "NON_GEOMETRIC_THERMAL_NODE":
            number = arguments.get("node_number")
            self.deferred.non_geometric_nodes.append(
                NonGeometricNode(
                    name=name,
                    function=call.name,
                    arguments=arguments,
                    source=call.source,
                    line=line,
                    node_number=int(number)
                    if isinstance(number, int | float) and not isinstance(number, bool)
                    else None,
                )
            )
        elif function.startswith("SOLID_"):
            self.deferred.solid_primitives.append(
                SolidPrimitive(
                    name=name,
                    function=call.name,
                    arguments=arguments,
                    source=call.source,
                    line=line,
                )
            )

    def _non_geometric_node(self, name: str, call: ast.Call, line: int) -> None:
        """``NON_GEOMETRIC_THERMAL_NODE``: a thermal node with no surface.

        Its capacity is the volume times the bulk's density and specific heat
        when both are given -- ESATAN then ignores a ``capacitance_override``
        -- and the override otherwise; with neither ESATAN refuses the node.
        It is drawn at ``origin``; it has no area.
        """
        args = self._arguments(call)
        given = {key for key in ("bulk", "volume", "capacitance_override") if key in call.args}
        node = ModelNode(name, 0)
        reason = ""
        try:
            node.node_number = args.integer("node_number", 0)
            node.label = args.text("label1", "")
            if "origin" in args:
                x, y, z = as_vector(args.raw("origin") or ())
                node.position = (x, y, z)
            if {"bulk", "volume"} <= given:
                node.bulk = self._lookup_bulk(call, args, "bulk", line)
                node.volume = args.real("volume", 0.0)
            elif "capacitance_override" in given:
                node.capacitance = args.real("capacitance_override")
        except EvaluationError as exc:
            reason = f"{exc} (a property table as capacitance_override is not read)"
        if not ({"bulk", "volume"} <= given or "capacitance_override" in given):
            reason = "it needs a bulk and a volume, or a capacitance_override, for its capacity"
        elif {"bulk", "volume"} <= given and node.bulk is None and not reason:
            reason = "its bulk is not defined"
        if reason:
            self._skipped[name] = call.name
            self.diagnostics.error(
                "ERG_NON_GEOMETRIC_NODE", f"'{name}' was left out: {reason}", line=line
            )
            return
        if {"bulk", "volume", "capacitance_override"} <= given:
            self.diagnostics.info(
                "ERG_NON_GEOMETRIC_OVERRIDE",
                f"'{name}' gives a bulk and a volume, so its capacity is volume x density x "
                "specific heat; its capacitance_override is not used, as in ESATAN",
                line=line,
            )
        if "model_name" in args:
            self.diagnostics.warning(
                "ERG_DROPPED_SUBMODEL",
                f"'{name}': sub-model name ({args.raw('model_name')!r}) is dropped",
                line=line,
            )
        self._nodes[name] = node

    def _attach_nodes(self, model_name: str) -> None:
        """Hand the model its nodes without geometry: those its geometry reaches.

        With a geometry named like the model, a node counts when a sum inside it
        names the node; without one, every node no sum took counts too, as the
        shapes do.
        """
        main = self.geometries.get(model_name) if model_name else None
        reached = {id(node) for node in _subtree(main)} if main is not None else set()
        kept: list[ModelNode] = []
        left: list[str] = []
        for name, node in self._nodes.items():
            owner = self.geometries.get((self._node_owners.get(name) or ("", 0))[0])
            if node.node_number <= 0:
                # Left without a number: automatic numbering was turned off.
                left.append(name)
            elif (owner is not None and (main is None or id(owner) in reached)) or (
                main is None and name not in self._node_owners
            ):
                kept.append(node)
            else:
                left.append(name)
        if left:
            self.diagnostics.info(
                "ERG_UNREACHED_GEOMETRY",
                f"{len(left)} node(s) without geometry are not part of '{model_name}' and are "
                f"left out: {', '.join(left[:5])}" + (" ..." if len(left) > 5 else ""),
            )
        if not kept:
            return
        holder: list[ModelNode] | None = getattr(self.model, "non_geometric_nodes", None)
        if holder is None:
            self.diagnostics.unsupported(
                "ERG_NON_GEOMETRIC_NODE",
                f"{len(kept)} node(s) without geometry were left out: this model has no place "
                "for them (pycanha.gmm.GeometryModel keeps them in non_geometric_nodes)",
            )
            return
        holder.extend(kept)

    def _defer_group(self, name: str, value: ast.Expr) -> None:
        """``GROUP g = {"a", "b:face2", ...};``: keep the references as a record."""
        items = value.items if isinstance(value, ast.Array | ast.Vector) else (value,)
        self.deferred.groups.append(
            GeometryReferenceGroup(
                name=name,
                function="GROUP",
                arguments={},
                source=value.source,
                line=value.line,
                members=tuple(_name_of(item) for item in items),
            )
        )

    def _record_arguments(self, call: ast.Call) -> dict[str, Value]:
        """*call*'s arguments for a record: evaluated, or the name an argument gives.

        An argument that names a geometry, a property or a bulk does not
        evaluate to a value; the record keeps the name, as written.
        """
        values: dict[str, Value] = {}
        for key, expr in call.args.items():
            is_name = isinstance(expr, ast.Ref)
            value = self._evaluate(expr, call.line, quiet=is_name)
            if value is None and is_name:
                value = _name_of(expr)
            if value is not None:
                values[key] = value
        return values

    def _call_statement(self, statement: ast.CallStmt) -> None:
        function = statement.name.upper()
        call = ast.Call(
            statement.name,
            statement.args,
            statement.positional,
            line=statement.line,
            end_line=statement.end_line,
            source=statement.source,
        )
        if function == "DEFINE_OPTICAL":
            self._define_optical(call)
        elif function == "DEFINE_BULK":
            self._define_bulk(call)
        elif function in ("DEFINE_GEOMETRY_ATTRIBUTES", "SET_ATTRIBUTE_RECURSIVE"):
            self._override(call)
        elif function in _TRANSFORMS:
            self._apply_transform(function, call, statement.line)
        elif function in ("DELETE_GEOMETRY", "DELETE_SHELL"):
            self._delete_geometry(call)
        elif function in ("RENAME", "RENAME_GEOMETRY"):
            self._rename(call)
        elif function in ("INCLUDE_MODEL", "INCLUDE_GEOMETRY"):
            target = _name_of(call.args.get("as"))
            self.diagnostics.unsupported(
                "ERG_INCLUDE_MODEL",
                f"{statement.name} was not applied: the geometry of another model is not "
                f"read this way, so '{target}' stays empty",
                line=statement.line,
            )
        elif function == "DEFINE_CONDUCTIVE_INTERFACE" and self._edge_interface(call):
            pass
        elif function == "DEFINE_CONDUCTIVE_INTERFACE":
            self.deferred.conductive_interfaces.append(
                ConductiveInterface(
                    name=_name_of(call.args.get("conductive_interface")),
                    function=call.name,
                    arguments=self._record_arguments(call),
                    source=call.source,
                    line=call.line,
                    primitive_a=_name_of(call.args.get("primitivea")),
                    primitive_b=_name_of(call.args.get("primitiveb")),
                )
            )
        elif function in GEOMETRY_ALTERING_PROCEDURES:
            if function == "REMOVE_FACE" and self._remove_face(call):
                return
            self.diagnostics.error(
                "ERG_FACE_EDIT",
                f"{statement.name} was not applied: {GEOMETRY_ALTERING_PROCEDURES[function]}",
                line=statement.line,
            )
        else:
            self.unhandled.append(statement)

    def _edge_interface(self, call: ast.Call) -> bool:
        """A fused edge interface between two shells, given to the model to join.

        Returns False, keeping it as a record, for any other connection type,
        for a name that is not a shell, or for a model that holds no joints.
        """
        args = self._arguments(call)
        first = self.geometries.get(_name_of(call.args.get("primitivea")))
        second = self.geometries.get(_name_of(call.args.get("primitiveb")))
        holder: list[EdgeInterface] | None = getattr(self.model, "edge_interfaces", None)
        if (
            holder is None
            or args.text("connect_type", "").upper() != "FUSED"
            or not isinstance(first, GeometryItem)
            or not isinstance(second, GeometryItem)
        ):
            return False
        try:
            start, end = args.point("start_point"), args.point("end_point")
        except EvaluationError:
            return False
        holder.append(
            EdgeInterface(
                name=_name_of(call.args.get("conductive_interface")),
                first=first.name,
                second=second.name,
                start=(float(start[0]), float(start[1]), float(start[2])),
                end=(float(end[0]), float(end[1]), float(end[2])),
            )
        )
        return True

    def _report_partial_edges(self) -> None:
        """Name the edge interfaces with cell pairs that share part of an edge only.

        The source format scales such a pair's factors by a ratio that is not
        known here, so the build leaves the pair unjoined.
        """
        if not getattr(self.model, "edge_interfaces", None):
            return
        # Imported where used: the conduction package reaches back into io.
        partial_edge_pairs = import_module("pycanha.conduction.interfaces").partial_edge_pairs
        for joint, count in partial_edge_pairs(self.model).items():
            self.diagnostics.unsupported(
                "ERG_INTERFACE_PARTIAL_EDGE",
                f"conductive interface '{joint}': {count} pair(s) of edge cells share part of "
                "an edge only and are not joined (the factor over part of an edge is not known)",
            )

    def _report_through_thickness(self) -> None:
        """Name the shells whose through-thickness setting the build leaves out.

        A cut shell whose sides do not both conduct, or one whose sides take a
        conductivity table, keeps the conductor the core builds through it.
        """
        if not getattr(self.model, "through_thickness", None):
            return
        # Imported where used: the conduction package reaches back into io.
        left_out = import_module("pycanha.conduction.through").through_thickness_left_out
        for name in left_out(self.model):
            self.diagnostics.unsupported(
                "ERG_THROUGH_THICKNESS",
                f"'{name}': its through-thickness setting is not applied (a cut shell whose "
                "sides do not both conduct, or a side with a conductivity table); the build "
                "keeps its own conductor",
            )

    def _remove_face(self, call: ast.Call) -> bool:
        """``REMOVE_FACE(face = "shell:faceN")``: take a face pair out of the model.

        REMOVE_FACE removes the named face and the one behind it, and the pair "takes
        no part in any calculations"; ``faceN`` counts the faces of the shell
        side 1 / side 2 alternately, so face pair ``(N - 1) // 2`` in the
        shell's own face order (for a box, across its six faces in ESATAN's
        order).  A face pair that is a whole geometry here -- a face of a box
        meshed 1 x 1, or an unmeshed shell -- is dropped from its group.  Making
        it transparent instead is not equivalent: a transparent face lying in
        the plane of a kept face hides that face from rays.  Returns False when
        the pair is one cell of a meshed face, which needs a per-face-pair mask
        in the core; the caller then reports the statement as not applied.
        """
        args = self._arguments(call)
        name, _, face = args.text("face", "").partition(":")
        name = name.strip()
        number = face.strip().lower().removeprefix("face")
        geometry = self.geometries.get(name)
        if geometry is None or not number.isdigit() or int(number) < 1:
            return False
        pair = (int(number) - 1) // 2
        items = self._faces.get(name) or list(_items_of(geometry))
        for item in items:
            count = item.thermal_mesh.num_face_pairs
            if pair >= count:
                pair -= count
                continue
            if count != 1:
                return False
            if self._is_removed(item):
                return True
            holder = self._holder_of(item)
            if isinstance(holder, GeometryGroupCutted):
                # A cut group's targets are fixed when it is built.
                return False
            if holder is not None:
                holder.remove_child(item)
            self._removed.append(item)
            self.diagnostics.info(
                "ERG_FACE_REMOVED",
                f"'{name}:face{number}' removed: geometry '{item.name}' is left out",
                line=call.line,
            )
            return True
        return False

    def _is_removed(self, geometry: object) -> bool:
        return any(geometry is removed for removed in self._removed)

    def _holder_of(self, geometry: object) -> GeometryGroup | GeometryGroupCutted | None:
        """The group or cut group that holds *geometry* directly, if any.

        Searched under every registered geometry, so a holder without a name
        (the combination ``A + B`` that ``A + B - C`` cuts) is found too.
        """
        seen: set[int] = set()
        for root in self.geometries.values():
            for node in _subtree(root):
                if id(node) in seen:
                    continue
                seen.add(id(node))
                if isinstance(node, GeometryGroupCutted):
                    parts = [*node.targets, *node.cutters]
                elif isinstance(node, GeometryGroup):
                    parts = list(node.children)
                else:
                    continue
                if any(part is geometry for part in parts):
                    return node
        return None

    def _delete_geometry(self, call: ast.Call) -> None:
        """``DELETE_GEOMETRY(geometry = X [, recursive = L] [, unassign = L])``.

        DELETE_GEOMETRY takes X out of the model hierarchy. By default its constituent
        parts go with it; with ``recursive = FALSE`` they move to the top of the
        hierarchy, outside the model geometry, where they can be used again;
        with ``unassign = TRUE`` X keeps its name but loses its definition.
        Either way nothing X held gets a node. ``DELETE_SHELL`` is the older
        spelling, with ``shell =``.
        """
        expr = call.args.get("geometry", call.args.get("shell"))
        if not isinstance(expr, ast.Ref) or expr.name not in self.geometries:
            self.diagnostics.warning(
                "ERG_DELETE_TARGET",
                f"{call.name} names no geometry that exists",
                line=call.line,
            )
            return
        args = self._arguments(call)
        recursive = bool(args.raw("recursive")) if "recursive" in args else True
        name = expr.name
        holder = self._holder_of(self.geometries[name])
        if isinstance(holder, GeometryGroupCutted):
            # A cut group's targets and cutters are fixed when it is built.
            self.diagnostics.unsupported(
                "ERG_DELETE_IN_CUT",
                f"{call.name} was not applied: '{name}' is part of the cut group '{holder.name}'",
                line=call.line,
            )
            return
        geometry = self.geometries.pop(name)
        if name in self._order:
            self._order.remove(name)
        self.consumed.discard(name)
        self._released.discard(name)
        self._half_spaces.discard(name)
        self._plane_cutters.discard(name)
        self._deleted.append(geometry)
        if holder is not None:
            holder.remove_child(geometry)
        if not recursive and isinstance(geometry, GeometryGroup):
            for child in list(geometry.children):
                geometry.remove_child(child)
                for known_name, known in self.geometries.items():
                    if known is child:
                        self.consumed.discard(known_name)
                        self._released.add(known_name)

    def _delete(self, name: str, line: int) -> None:
        """``DELETE name;``: the symbol is gone, and its name free to declare again.

        A geometry leaves the model as with DELETE_GEOMETRY; one that is part
        of the hierarchy keeps its name, unassigned, as the language does.  A
        material already given to a shell stays on it.
        """
        if name in self.geometries:
            in_hierarchy = name in self.consumed
            reference = ast.Ref((name,), line=line, source=self.diagnostics.current_source or "")
            self._delete_geometry(ast.Call("DELETE", {"geometry": reference}, line=line))
            if not in_hierarchy and name not in self.geometries:
                self.declared.pop(name, None)
            return
        tables: tuple[dict[str, Any], ...] = (
            self.declared,
            self.variables,
            self.arrays,
            self.unassigned,
            self.bulks,
            self.bulk_values,
            self.opticals,
            self._optical_rows,
        )
        if not any(name in table for table in tables):
            self.diagnostics.warning(
                "ERG_DELETE_TARGET",
                f"DELETE names a symbol that does not exist ('{name}')",
                line=line,
            )
            return
        for table in tables:
            table.pop(name, None)
        self.multi_dim.pop(name, None)
        self._language.bindings.pop(name, None)

    def _rename(self, call: ast.Call) -> None:
        """``RENAME(old_name = "X", new_name = "Y")``, and the older
        ``RENAME_GEOMETRY(geometry = X, new_name = "Y")``.

        RENAME renames the symbol: from there on the object is Y -- moved,
        combined and labelled under that name -- and X no longer exists.  A
        geometry is rebuilt under the new name, since the core fixes a name at
        construction, and put back where the old object was; any other symbol
        keeps its value under the new name.
        """
        args = self._arguments(call)
        if call.name.upper() == "RENAME_GEOMETRY":
            ref = call.args.get("geometry")
            old = ref.name if isinstance(ref, ast.Ref) else ""
        else:
            old = args.text("old_name", "")
        new = args.text("new_name", "")
        known = any(
            old in table
            for table in (self.geometries, self.declared, self.variables, self.opticals, self.bulks)
        )
        if not old or not new or not known:
            self.diagnostics.warning(
                "ERG_RENAME_TARGET",
                f"{call.name} names a symbol that does not exist ('{old}' -> '{new}')",
                line=call.line,
            )
            return
        _move_key(self.variables, old, new)
        _move_key(self.opticals, old, new)
        _move_key(self._optical_rows, old, new)
        _move_key(self.bulks, old, new)
        _move_key(self.bulk_values, old, new)
        _move_key(self.arrays, old, new)
        _move_key(self.unassigned, old, new)
        _move_key(self.declared, old, new)
        if old in self.geometries:
            self._rename_geometry(old, new)

    def _rename_geometry(self, old: str, new: str) -> None:
        geometry = self.geometries[old]
        parent = self._holder_of(geometry)
        del self.geometries[old]
        renamed: GeometryItem | GeometryGroup | GeometryGroupCutted
        if isinstance(parent, GeometryGroupCutted):
            # Part of a cut group, which holds this object and cannot take
            # another: the symbol is renamed, the geometry keeps its name.
            renamed = geometry
            self.diagnostics.info(
                "ERG_RENAME_KEEPS_NAME",
                f"'{old}' is now '{new}', but keeps its name '{old}' in the model: it "
                f"is part of the cut group '{parent.name}'",
            )
        elif isinstance(geometry, GeometryItem):
            renamed = GeometryItem(
                self._core_name(new), geometry.primitive, geometry.thermal_mesh, geometry.transform
            )
        elif isinstance(geometry, GeometryGroup):
            children = list(geometry.children)
            for child in children:
                geometry.remove_child(child)
            renamed = GeometryGroup(self._core_name(new), children, geometry.transform)
        else:
            # A cut group keeps its core name: its targets cannot be handed to a
            # new one here.  The symbol is still renamed.
            renamed = geometry
        if isinstance(parent, GeometryGroup) and renamed is not geometry:
            parent.remove_child(geometry)
            parent.add(renamed)
        self._retired.append(geometry)
        self.geometries[new] = renamed
        self._order[self._order.index(old)] = new
        for names in (self.consumed, self._released):
            if old in names:
                names.discard(old)
                names.add(new)
        _move_key(self._faces, old, new)
        _move_key(self.senses, old, new)
        _move_key(self.box_axes, old, new)
        _move_key(self.prism_corners, old, new)
        _move_key(self._boxes, old, new)
        _move_key(self._prisms, old, new)
        _move_key(self._skipped, old, new)
        if old in self._half_spaces:
            self._half_spaces.discard(old)
            self._half_spaces.add(new)

    # -- values and materials ----------------------------------------------

    def _evaluate(self, expr: ast.Expr, line: int, *, quiet: bool = False) -> Value | None:
        if not quiet:
            self._report_unassigned_reads(expr, line)
        unset = sorted(
            name
            for name in _plain_names(expr)
            if self.declared.get(name) in _VALUE_KINDS
            and name not in self.variables
            and name not in self.multi_dim
        )
        if unset:
            # A scalar declared and never given a value has none: ESATAN
            # refuses the statement that reads it.
            self.diagnostics.error(
                "ERG_UNASSIGNED_VALUE",
                f"{', '.join(unset)} declared but never given a value; the source format "
                "refuses what reads it, and here it was read without it",
                line=line,
            )
            return None
        try:
            return evaluate(self._with_bulk_fields(expr), self.variables)
        except EvaluationError as exc:
            if not quiet:
                self.diagnostics.warning("ERG_UNRESOLVED_VALUE", str(exc), line=line)
            return None

    def _with_bulk_fields(self, expr: ast.Expr) -> ast.Expr:
        """*expr* with every read of a bulk's field (``AL.COND``) replaced by its value.

        The evaluator resolves plain names only; a field of a bulk is the one
        dotted read a model needs while it is being read, typically to build a
        sandwich's properties from those of its layers.
        """
        if isinstance(expr, ast.Ref):
            return self._bulk_field_number(expr) or self._value_part(expr) or expr
        result: ast.Expr = expr
        if isinstance(expr, ast.BinOp):
            left, right = self._with_bulk_fields(expr.left), self._with_bulk_fields(expr.right)
            if left is not expr.left or right is not expr.right:
                result = dataclasses.replace(expr, left=left, right=right)
        elif isinstance(expr, ast.UnaryOp):
            operand = self._with_bulk_fields(expr.operand)
            if operand is not expr.operand:
                result = dataclasses.replace(expr, operand=operand)
        elif isinstance(expr, ast.Vector | ast.Array):
            items = tuple(self._with_bulk_fields(item) for item in expr.items)
            result = dataclasses.replace(expr, items=items)
        elif isinstance(expr, ast.Call):
            result = dataclasses.replace(
                expr,
                args={key: self._with_bulk_fields(arg) for key, arg in expr.args.items()},
                positional=tuple(self._with_bulk_fields(arg) for arg in expr.positional),
            )
        elif isinstance(expr, ast.Index):
            result = self._matrix_element(expr)
        return result

    def _matrix_element(self, index: ast.Index) -> ast.Expr:
        """``m[i, j]`` of a multi-dimensional array as the value it holds.

        The evaluator indexes one-dimensional arrays itself; an element of a
        matrix is looked up here, row by row as the array holds it.
        """
        indices = tuple(self._with_bulk_fields(item) for item in index.indices)
        shape = self.multi_dim.get(index.name)
        if not shape or index.name not in self.arrays:
            if indices == index.indices:
                return index
            return dataclasses.replace(index, indices=indices)
        if len(indices) != len(shape):
            msg = (
                f"{index.name} is read with {len(indices)} subscripts and declared "
                f"with {len(shape)}"
            )
            raise EvaluationError(msg)
        subscripts = [as_int(evaluate(item, self.variables)) for item in indices]
        position = _flat_position(subscripts, shape)
        if position is None:
            msg = (
                f"index [{', '.join(map(str, subscripts))}] is outside "
                f"{_extent_text(index.name, shape)}"
            )
            raise EvaluationError(msg)
        return _literal(self.arrays[index.name][position - 1], index)

    def _bulk_field_number(self, ref: ast.Ref) -> ast.Num | None:
        """``AL.COND`` as a number, when AL is a bulk whose field is set."""
        if len(ref.path) != 2 or ref.path[0] not in self.bulk_values:
            return None
        place = _BULK_FIELDS.get(ref.path[1].lower())
        if place is None:
            return None
        value = self.bulk_values[ref.path[0]][place]
        if value == UNSET_VALUE:
            return None
        return ast.Num(value, line=ref.line, end_line=ref.end_line, source=ref.source)

    def _value_part(self, ref: ast.Ref) -> ast.Num | None:
        """``p.X`` as a number, when p is a POINT or a COORDINATE holding a value."""
        parts = _VALUE_PARTS.get(self.declared.get(ref.path[0], ""), {})
        value = self.variables.get(ref.path[0])
        if len(ref.path) != 2 or ref.path[1].lower() not in parts or not isinstance(value, tuple):
            return None
        place = parts[ref.path[1].lower()]
        part = value[place] if place < len(value) else None
        if isinstance(part, bool) or not isinstance(part, int | float):
            return None
        return ast.Num(part, line=ref.line, end_line=ref.end_line, source=ref.source)

    def _report_unassigned_reads(self, expr: ast.Expr, line: int) -> None:
        """Name array elements read before anything assigned them.

        The value still comes back as the zero the declaration left there, so
        the model loads; but a corner silently at the origin is a mistake that
        shows up much later as degenerate geometry, if at all.
        """
        for index in _iter_indices(expr):
            pending = self.unassigned.get(index.name)
            shape = self.multi_dim.get(index.name) or (len(self.arrays.get(index.name, ())),)
            if pending is None or len(index.indices) != len(shape):
                continue
            positions = [self._evaluate(item, line, quiet=True) for item in index.indices]
            try:
                subscripts = [as_int(position) for position in positions if position is not None]
            except EvaluationError:
                continue
            which = _flat_position(subscripts, shape) if len(subscripts) == len(shape) else None
            if which is not None and which in pending:
                zero = self.arrays[index.name][which - 1]
                self.diagnostics.warning(
                    "ERG_ARRAY_UNASSIGNED",
                    f"'{index.name}[{', '.join(map(str, subscripts))}]' is read but never "
                    f"assigned; it holds {zero}, which is what the source format would also use",
                    line=line,
                )

    def _declare_array(self, statement: ast.Declaration, kind: str) -> None:
        """Reserve ``TYPE name[n];`` so its elements can be written and read.

        An array is also usable whole -- a mesh-position list and a material
        property table are both passed by name -- so the value under
        :attr:`variables` stays whatever the declaration or the elements say,
        and only :attr:`arrays` knows it can be indexed.

        Without an initialiser every element starts at the type's zero, which
        is what the language does; reading one that nothing assigned is
        reported by :meth:`_report_unassigned_reads` rather than refused, since
        a corner silently at the origin is a modelling mistake worth naming.
        """
        name = statement.name
        initial = None if statement.init is None else self._evaluate(statement.init, statement.line)

        # A matrix keeps its initialiser whole, as a property table is passed
        # by name, and holds its elements row by row: the source format fills
        # `m[2, 2] = {1, 2, 3, 4}` as m[1, 1] = 1, m[1, 2] = 2, m[2, 1] = 3.
        extents = []
        for dim in statement.dims:
            extent = self._evaluate(dim, statement.line)
            try:
                extents.append(as_int(extent) if extent is not None else 0)
            except EvaluationError as exc:
                self.diagnostics.warning("ERG_UNRESOLVED_VALUE", str(exc), line=statement.line)
                extents.append(0)
        if len(extents) != 1:
            self.multi_dim[name] = tuple(extents) if min(extents) > 0 else ()
            if initial is not None:
                self.variables[name] = initial
            if not self.multi_dim[name]:
                return
        elif extents[0] <= 0:
            return
        count = math.prod(extents)

        if isinstance(initial, tuple) and len(initial) == count:
            self.arrays[name] = list(initial)
            self.unassigned[name] = set()
        else:
            zero: Value = (0.0, 0.0, 0.0) if kind in ("POINT", "COORDINATE") else 0.0
            self.arrays[name] = [zero] * count
            self.unassigned[name] = set(range(1, count + 1))
            if initial is not None:
                # Kept whole rather than spread over elements, since how it maps
                # onto them is exactly what the length disagreement leaves open.
                self.variables[name] = initial
                return
        self.variables[name] = tuple(self.arrays[name])

    def _assign_element(self, statement: ast.Assignment, name: str) -> None:
        """Write one element of a declared array."""
        target = statement.target
        line = statement.line
        elements = self.arrays[name]
        shape = self.multi_dim.get(name) or (len(elements),)

        if len(target.indices) != len(shape):
            self.diagnostics.unsupported(
                "ERG_ARRAY_DIMENSIONS",
                f"'{name}' is written with {len(target.indices)} subscripts and declared with "
                f"{len(shape)}, so the assignment was skipped",
                line=line,
            )
            return

        evaluated = [self._evaluate(item, line) for item in target.indices]
        positions = [position for position in evaluated if position is not None]
        value = self._evaluate(statement.value, line)
        if value is None or len(positions) != len(evaluated):
            return
        try:
            subscripts = [as_int(position) for position in positions]
        except EvaluationError as exc:
            self.diagnostics.warning("ERG_UNRESOLVED_VALUE", str(exc), line=line)
            return

        index = _flat_position(subscripts, shape)
        if index is None:
            self.diagnostics.error(
                "ERG_ARRAY_INDEX_RANGE",
                f"'{name}[{', '.join(map(str, subscripts))}]' is outside the declared "
                f"{_extent_text(name, shape)}; the assignment was skipped",
                line=line,
            )
            return

        elements[index - 1] = value
        self.unassigned[name].discard(index)
        self.variables[name] = tuple(elements)

    def _store_value(self, name: str, expr: ast.Expr, line: int) -> None:
        value = self._evaluate(expr, line)
        if value is None:
            return
        mismatch = _type_mismatch(self.declared.get(name, ""), value)
        if mismatch:
            # The language is strongly typed: `REAL r = 7 / 2;` is refused, and
            # the variable stays without a value.
            self.diagnostics.error(
                "ERG_VALUE_TYPE",
                f"'{name}' is not given {value!r}: {mismatch}; the assignment was skipped",
                line=line,
            )
            return
        changed = self.variables.get(name, value) != value
        if (
            changed
            and name in self._language.shell_inputs
            and self.declared.get(name) in _FOLLOWED_KINDS
        ):
            # The source format keeps the *reference* of a REAL or a POINT: a
            # surface given `semi_ang = S` follows S wherever it goes.  A shell
            # given the name as a shape parameter or a thickness follows here
            # too (_follow); one that read it inside an expression, in another
            # attribute, or as a box or prism does not, and that is reported
            # with the value that was used instead.  An INTEGER (a node number,
            # a loop counter) is not followed by the source format either.
            self.diagnostics.warning(
                "ERG_REBOUND_VARIABLE",
                f"'{name}' is redefined as {value}; geometry already built from it keeps the "
                f"earlier {self.variables[name]}, where the source model would follow the "
                "redefinition",
                line=line,
            )
        self.variables[name] = value
        if changed and name in self._language.bindings:
            self._follow(name, line)

    def _store_bulk(self, name: str, expr: ast.Expr, line: int) -> None:
        if isinstance(expr, ast.Ref) and len(expr.path) == 1 and expr.name in self.bulk_values:
            # `X = AL;` copies another bulk's values; X is its own bulk from
            # here on, so a later `X.COND = ...` does not change AL.
            self._set_bulk(name, list(self.bulk_values[expr.name]))
            source, copy = self.bulks.get(expr.name), self.bulks.get(name)
            for attribute in ("specific_heat_table", "conductivity_table"):
                if source is not None and copy is not None and hasattr(source, attribute):
                    setattr(copy, attribute, getattr(source, attribute))
            return
        tabled = self._tabled_fields(expr)
        if tabled and isinstance(expr, ast.Vector):
            # A field given by a table holds the table's first value as its
            # number, which is what readers of the number see; the build reads
            # the table.
            expr = dataclasses.replace(
                expr,
                items=tuple(
                    ast.Num(
                        self._language.tables[tabled[place]][1][0],
                        line=item.line,
                        source=item.source,
                    )
                    if place in tabled
                    else item
                    for place, item in enumerate(expr.items)
                ),
            )
        value = self._evaluate(expr, line)
        if value is None:
            return
        try:
            values = _numbers(value)
            bulk_from_triple(name, values)  # validates the triple
            self._set_bulk(name, values)
        except (EvaluationError, TypeError, ValueError) as exc:
            self.diagnostics.warning("ERG_BAD_BULK", f"bulk '{name}': {exc}", line=line)
            return
        self._take_tables(name, tabled, line)

    def _tabled_fields(self, expr: ast.Expr) -> dict[int, str]:
        """The fields of a bulk triple given by a table read here: place -> table name."""
        if not isinstance(expr, ast.Vector) or len(expr.items) != 3:
            return {}
        return {
            place: item.name
            for place, item in enumerate(expr.items)
            if place in (1, 2)
            and isinstance(item, ast.Ref)
            and len(item.path) == 1
            and item.name in self._language.tables
        }

    def _take_tables(self, name: str, tabled: dict[int, str], line: int) -> None:
        """Make bulk *name* take its tabled fields, and the model hold the tables."""
        material = self.bulks.get(name)
        holder = getattr(self.model, "temperature_tables", None)
        for place, table in tabled.items():
            attribute = "specific_heat_table" if place == 1 else "conductivity_table"
            if material is None or holder is None or not hasattr(material, attribute):
                self.diagnostics.unsupported(
                    "ERG_PROPERTY_TABLE",
                    f"bulk '{name}' takes its {attribute.removesuffix('_table').replace('_', ' ')} "
                    f"from table '{table}', which this model cannot hold; it keeps the table's "
                    "first value",
                    line=line,
                )
                continue
            setattr(material, attribute, table)
            holder[table] = self._language.tables[table]

    def _property_table(self, name: str, call: ast.Call, line: int) -> None:
        """``DEFINE_PROPERTY(data, dependence = "TEMPERATURE")``: a table a bulk can take.

        The data are (temperature, value) pairs, row by row, the temperatures
        in the model's unit (degrees Celsius), held here in kelvin.  A table
        read so is held for the bulks that take it (a use this reader cannot
        apply is reported where it is); any other definition stays a record.
        """
        args = self._arguments(call)
        data = args.raw("data")
        flat = _numbers(data) if isinstance(data, tuple) else []
        temperatures, values = tuple(flat[0::2]), tuple(flat[1::2])
        if (
            args.text("dependence", "TEMPERATURE").upper() != "TEMPERATURE"
            or len(flat) < 4
            or len(flat) % 2
            or any(later <= earlier for earlier, later in itertools.pairwise(temperatures))
        ):
            self.deferred.add_call(
                name, call.name, self._record_arguments(call), source=call.source, line=line
            )
            return
        self._language.tables[name] = (tuple(t + _CELSIUS_TO_KELVIN for t in temperatures), values)

    def _set_bulk(self, name: str, values: Sequence[float]) -> None:
        """Record a bulk's triple and update its material, in place when it exists.

        Shells hold the material object itself, so an update made after they
        were built reaches them too: material values are resolved when the
        model is calculated, not when the shell is defined.
        """
        self.bulk_values[name] = list(values)
        if is_uninitialised_bulk(values) or UNSET_VALUE in values:
            # Not usable until every field is set (`BULK X; X.DENSITY = ...`).
            self.bulks.setdefault(name, None)
            return
        density, specific_heat, conductivity = values
        existing = self.bulks.get(name)
        if existing is None:
            self.bulks[name] = bulk_from_triple(name, values)
            return
        existing.density = density
        existing.specific_heat = specific_heat
        existing.conductivity = conductivity

    def _bulk_field(self, name: str, field: str, expr: ast.Expr, line: int) -> None:
        """``X.COND = <expr>;``: one field of a bulk."""
        place = _BULK_FIELDS.get(field.lower())
        if place is None:
            self.diagnostics.warning(
                "ERG_BAD_BULK",
                f"bulk '{name}' has no field '{field}'; the assignment was skipped",
                line=line,
            )
            return
        value = self._evaluate(expr, line)
        if value is None:
            return
        if isinstance(value, tuple):
            # An orthotropic conductivity: the first component is kept, as for
            # DEFINE_BULK.
            numbers = _numbers(value)
            if not numbers:
                return
            value = numbers[0]
        try:
            number = float(value)
        except (TypeError, ValueError):
            self.diagnostics.warning(
                "ERG_BAD_BULK", f"bulk '{name}': {field} = {value!r} is not a number", line=line
            )
            return
        values = list(self.bulk_values.get(name, [UNSET_VALUE] * 3))
        values[place] = number
        self._set_bulk(name, values)
        # A number given to a field the bulk took from a table replaces the table.
        material = self.bulks.get(name)
        attribute = {1: "specific_heat_table", 2: "conductivity_table"}.get(place)
        if material is not None and attribute is not None and hasattr(material, attribute):
            setattr(material, attribute, "")

    def _store_optical(self, name: str, expr: ast.Expr, environment: str | None, line: int) -> None:
        value = self._evaluate(expr, line)
        if not isinstance(value, tuple):
            return
        row: dict[str, float] = dict(zip(OPTICAL_ROW, _numbers(value), strict=False))
        if len(value) != len(OPTICAL_ROW):
            self.diagnostics.warning(
                "ERG_BAD_OPTICAL",
                f"optical '{name}' has {len(value)} values, expected {len(OPTICAL_ROW)}",
                line=line,
            )
            return
        if self._is_used_environment(environment):
            # A row of another environment is not used, so its values are not
            # worth a warning.
            self._check_optical_consistency(name, row, line)
        self._set_optical_row(name, environment, [row[key] for key in OPTICAL_PROPERTIES])

    def _is_used_environment(self, environment: str | None) -> bool:
        """Whether rows of *environment* can be used: the default or the selected one."""
        key = _environment_key(environment) or _DEFAULT_ENVIRONMENT
        return key in (_DEFAULT_ENVIRONMENT, self.prop_env)

    def _set_optical_row(self, name: str, environment: str | None, values: list[float]) -> None:
        """Keep one row of an optical, and give the material the row that applies.

        The selected environment's row is used when the optical has one, and
        the default row otherwise, whatever order the file gives them in.  A
        material is created once and updated in place from then on, so a shell
        defined before a later assignment follows it, as in the source model.
        """
        key = _environment_key(environment) or _DEFAULT_ENVIRONMENT
        self._optical_rows.setdefault(name, {})[key] = values
        if not self._is_used_environment(environment):
            self._unused_rows.append(f"{name}[{environment}]")
            return
        rows = self._optical_rows[name]
        chosen = rows.get(self.prop_env) if self.prop_env else None
        applied = chosen if chosen is not None else rows.get(_DEFAULT_ENVIRONMENT)
        if applied is None:
            return
        material = self.opticals.get(name)
        if material is None:
            self.opticals[name] = OpticalMaterial(name, applied)
        else:
            material.th_optical_properties = applied

    def _check_optical_consistency(self, name: str, row: Mapping[str, float], line: int) -> None:
        """Warn when a file's diffuse reflectivities contradict the other values.

        Diffuse reflectivity is derivable (``1 - emissivity - transmissivity -
        specular reflectivity``) and is therefore not stored; a row where the
        stated value disagrees is internally inconsistent and the source is
        worth telling about.
        """
        for band, emiss, transm, refl, spec in (
            ("IR", "ir_emiss", "ir_transm", "ir_refl", "ir_spec_refl"),
            ("solar", "solar_absorb", "solar_transm", "solar_refl", "solar_spec_refl"),
        ):
            expected = 1.0 - row[emiss] - row[transm] - row[spec]
            if abs(expected - row[refl]) > 1e-6:
                self.diagnostics.warning(
                    "ERG_OPTICAL_INCONSISTENT",
                    f"optical '{name}': {band} diffuse reflectivity {row[refl]} does not match "
                    f"1 - {row[emiss]} - {row[transm]} - {row[spec]} = {expected:.6g}; "
                    f"{expected:.6g} is used",
                    line=line,
                )

    def _define_optical(self, call: ast.Call) -> None:
        name = self._symbol_argument(call, "optical")
        if name is None:
            return
        args = self._arguments(call)
        self._report_unread(call, args, OPTICAL_ROW)
        row: dict[str, float] = {key: args.real(key, 0.0) for key in OPTICAL_ROW}
        environment = args.text("prop_env", "") or None
        self._set_optical_row(name, environment, [row[key] for key in OPTICAL_PROPERTIES])

    def _define_bulk(self, call: ast.Call) -> None:
        name = self._symbol_argument(call, "bulk")
        if name is None:
            return
        args = self._arguments(call)
        kind = args.text("type", "Isotropic")
        if kind.lower() != "isotropic":
            self.diagnostics.warning(
                "ERG_ORTHOTROPIC_BULK",
                f"bulk '{name}' is {kind}; only a single conductivity is kept",
                line=call.line,
            )
        # An orthotropic bulk carries three conductivities; the first is kept
        # and the diagnostic above says so.
        conductivity = args.raw("cond")
        components = _numbers(conductivity) if isinstance(conductivity, tuple) else []
        try:
            values = [
                args.real("density", 0.0),
                args.real("sp_heat", 0.0),
                components[0] if components else args.real("cond", 0.0),
            ]
            bulk_from_triple(name, values)  # validates the triple
            self._set_bulk(name, values)
        except (EvaluationError, TypeError, ValueError) as exc:
            self.diagnostics.warning("ERG_BAD_BULK", f"bulk '{name}': {exc}", line=call.line)

    def _symbol_argument(self, call: ast.Call, name: str) -> str | None:
        """The bare symbol an argument names, e.g. ``optical = Low_e``."""
        expr = call.args.get(name)
        if isinstance(expr, ast.Ref):
            return expr.name
        self.diagnostics.warning(
            "ERG_MISSING_SYMBOL",
            f"{call.name} needs a '{name}' symbol",
            line=call.line,
        )
        return None

    def _report_unread(self, call: ast.Call, args: Arguments, keys: Iterable[str]) -> None:
        """Name the number arguments given as a name with no value -- a property table.

        They are left out of *args*, so they read as their default, 0; a value
        that depends on time or temperature is not read here.
        """
        unread = [
            key
            for key in keys
            if key in call.args
            and key not in args
            # A declared scalar with no value is reported where it is read.
            and not any(self.declared.get(n) in _VALUE_KINDS for n in _plain_names(call.args[key]))
        ]
        if unread:
            self.diagnostics.unsupported(
                "ERG_PROPERTY_VALUE",
                f"{call.name}: {', '.join(unread)} given by a name with no number (a property "
                "table is not read); read as 0",
                line=call.line,
            )

    def _arguments(self, call: ast.Call) -> Arguments:
        """Evaluate a call's named arguments into typed values.

        A bare name that does not resolve is left out rather than reported: it
        is how the language refers to materials, colours and geometries, which
        are looked up in their own tables instead.
        """
        values: dict[str, Value] = {}
        for name, expr in call.args.items():
            value = self._evaluate(expr, call.line, quiet=isinstance(expr, ast.Ref))
            if value is not None:
                values[name] = value
        return Arguments(call.name, values)

    # -- primitives --------------------------------------------------------

    def _build_item(self, name: str, call: ast.Call, line: int) -> None:
        args = self._arguments(call)
        notes: list[Note] = []
        try:
            primitive = PRIMITIVES[call.name.upper()](args, notes)
        except EvaluationError as exc:
            self.diagnostics.error(
                "ERG_BAD_PRIMITIVE",
                f"could not build '{name}' from {call.name}: {exc}",
                line=line,
            )
            return
        for code, message in notes:
            self.diagnostics.warning(code, f"'{name}': {message}", line=line)

        item = GeometryItem(self._core_name(name), primitive, ThermalMesh())
        _colour_unset_sides(item.thermal_mesh, args)
        self._apply_attributes(name, item, call, args, _BOTH_SIDES, line)
        self.senses[name] = args.integer("sense", 1)
        self._register(name, item)
        followed = self._followed_arguments(call)
        if followed:
            read = {
                n for expr in (*call.args.values(), *call.positional) for n in _plain_names(expr)
            }
            inputs = {n: self.variables[n] for n in read if n in self.variables}
            binding = _Binding(item, call, followed, inputs)
            for variable in set(followed.values()):
                self._language.bindings.setdefault(variable, []).append(binding)

    # -- references that follow their variables ----------------------------

    def _followed_arguments(self, call: ast.Call) -> dict[str, str]:
        """The arguments of a shell given a REAL or a POINT by name, and those names.

        The source format binds such an argument to the variable rather than to
        its value, so a later assignment changes the shell -- measured for a
        thickness and a corner.  A node number (an INTEGER) and a placement
        (a transformation, applied where it is written) do not follow, and an
        expression is evaluated where it is written.  Of the shell's own
        attributes only the thickness is followed here.
        """
        return {
            key: expr.name
            for key, expr in call.args.items()
            if isinstance(expr, ast.Ref)
            and len(expr.path) == 1
            and self.declared.get(expr.name) in _FOLLOWED_KINDS
            and (key.lower() in _FOLLOWED_THICKNESS or not _SHELL_ATTRIBUTE.fullmatch(key.lower()))
        }

    def _follow(self, variable: str, line: int) -> None:
        """Rebuild the shells given *variable* by name, now that it has a new value."""
        followers: list[str] = []
        for binding in self._language.bindings.get(variable, []):
            keys = {key for key, name in binding.keys.items() if name == variable}
            if keys - binding.overridden and self._rebuild(binding, line):
                followers.append(binding.item.name)
        if followers:
            shown = ", ".join(sorted(set(followers))[:5]) + (" ..." if len(followers) > 5 else "")
            self.diagnostics.info(
                "ERG_FOLLOWED_VARIABLE",
                f"'{variable}' is given a new value, and the shells given it by name follow: "
                f"{shown}",
                line=line,
            )

    def _rebuild(self, binding: _Binding, line: int) -> bool:
        """Build *binding*'s shape and thickness again from its variables' values now.

        Every argument keeps the value it had when the shell was built, except
        those that name a followed variable, which take the variable's value
        now.  Returns False, reported, when the new values make no shape.
        """
        live = {key for key in binding.keys if key not in binding.overridden}
        current = {binding.keys[key]: self.variables[binding.keys[key]] for key in live}
        saved_variables, saved_diagnostics = self.variables, self.diagnostics
        # Evaluated quietly: anything to say about these arguments was said
        # when the shell was built.
        self.diagnostics = DiagnosticCollector()
        try:
            self.variables = {**saved_variables, **binding.inputs}
            built = self._arguments(binding.call)
            self.variables = {**self.variables, **current}
            following = self._arguments(binding.call)
        finally:
            self.variables, self.diagnostics = saved_variables, saved_diagnostics
        values: dict[str, Value] = {}
        for key in built.names() | following.names():
            value = (following if key in live else built).raw(key)
            if value is not None:
                values[key] = value
        args = Arguments(binding.call.name, values)
        try:
            primitive = PRIMITIVES[binding.call.name.upper()](args, [])
        except EvaluationError as exc:
            self.diagnostics.error(
                "ERG_BAD_PRIMITIVE",
                f"'{binding.item.name}' cannot follow the new value ({exc}); it keeps its shape",
                line=line,
            )
            return False
        binding.item.primitive = primitive
        if live & _FOLLOWED_THICKNESS:
            self._apply_thickness(binding.item.thermal_mesh, args, _BOTH_SIDES, line)
        return True

    def _build_box(self, name: str, call: ast.Call, line: int) -> None:
        """Build a box as its six faces, keeping the solid reading in reserve.

        Which reading is right depends on where the box is *used*, and the cut
        statement comes later in the file, so both are prepared here: the group
        is registered now and swapped for the solid if the name turns up after a
        ``-``.
        """
        args = self._arguments(call)
        try:
            axes = BOXES[call.name.upper()](args)
            faces = box_faces(axes)
        except EvaluationError as exc:
            self.diagnostics.error(
                "ERG_BAD_PRIMITIVE",
                f"could not build '{name}' from {call.name}: {exc}",
                line=line,
            )
            return
        self.box_axes[name] = axes
        meshed = self._register_faces(name, faces, call, args, line)
        self._boxes[name] = (line, meshed, self.diagnostics.current_source)
        self.senses[name] = args.integer("sense", 1)

    def _build_prism(self, name: str, call: ast.Call, line: int) -> None:
        """Build a triangular prism as its three side walls, solid in reserve.

        Like a box, which reading is right depends on where the prism is *used*
        and the cut statement comes later in the file, so both are prepared
        here: the group of walls is registered now and swapped for the closed
        solid if the name turns up after a ``-``.  The triangular ends are
        genuinely absent from the walls rather than merely undecomposed -- they
        exist only in the solid.
        """
        args = self._arguments(call)
        try:
            corners = PRISMS[call.name.upper()](args)
            faces = prism_faces(corners)
        except EvaluationError as exc:
            self.diagnostics.error(
                "ERG_BAD_PRIMITIVE",
                f"could not build '{name}' from {call.name}: {exc}",
                line=line,
            )
            return
        self.prism_corners[name] = corners
        meshed = self._register_faces(name, faces, call, args, line)
        self._prisms[name] = (line, len(faces), meshed, self.diagnostics.current_source)
        self.senses[name] = args.integer("sense", 1)

    def _half_space(self, name: str, call: ast.Call, line: int) -> None:
        """``SHELL_HALF_SPACE``: the plane z = height of its own frame, only ever a cutter.

        It is held as a flat square in that plane facing +Z, so it moves with
        ROTATE / TRANSLATE and cuts as a flat shell does: ``sense = 1`` takes
        away what lies on its +Z side, ``sense = -1`` the other side.  It has
        no surface of its own and never joins the model as geometry.
        """
        args = self._arguments(call)
        try:
            height = args.real("height", 0.0)
            self.senses[name] = args.integer("sense", 1)
        except EvaluationError as exc:
            self.diagnostics.error(
                "ERG_BAD_PRIMITIVE", f"could not build '{name}' from {call.name}: {exc}", line=line
            )
            return
        corners = (np.array([0.0, 0.0, height]), np.array([1.0, 0.0, height]))
        plane = pcc.gmm.Rectangle(*corners, np.array([0.0, 1.0, height]))
        self._register(name, GeometryItem(self._core_name(name), plane, ThermalMesh()))
        self._half_spaces.add(name)

    def _register_faces(
        self,
        name: str,
        faces: Sequence[SolidFace],
        call: ast.Call,
        args: Arguments,
        line: int,
    ) -> bool:
        """Build one item per face and register them as a group under *name*.

        Returns whether any face ended up with more than one cell, which is what
        makes the face ordering observable in the node numbers.
        """
        items: list[GeometryItem] = []
        offsets = dict.fromkeys(_BOTH_SIDES, 0)
        for face in faces:
            item = GeometryItem(
                self._core_name(f"{name}_{face.suffix}"), face.primitive, ThermalMesh()
            )
            _colour_unset_sides(item.thermal_mesh, args)
            self._apply_attributes(
                item.name, item, call, args, _BOTH_SIDES, line, directions=face.directions
            )
            # The faces of one solid share a node sequence in ESATAN; each face
            # here starts after the previous one's rows (its direction-2 cells
            # times its direction-2 step), in the order box_faces / prism_faces
            # give them, which is ESATAN's.
            mesh = item.thermal_mesh
            for side in _BOTH_SIDES:
                start = getattr(mesh, f"node{side}_start")
                if start >= 0:
                    setattr(mesh, f"node{side}_start", start + offsets[side])
                    offsets[side] += (len(mesh.dir2_mesh) - 1) * _row_step(mesh, side)
            items.append(item)
        self._register(name, GeometryGroup(self._core_name(name), list(items)))
        self._faces[name] = items
        return any(item.thermal_mesh.num_face_pairs > 1 for item in items)

    def _core_name(self, name: str) -> str:
        """The name the model gives the object of symbol *name*.

        Symbols are case-sensitive in the format and names in the model are
        not, so a symbol that differs from an earlier one only in case would
        collide with it.  It gets a suffixed name instead; the symbol itself is
        unchanged, and the same symbol always gets the same name.
        """
        known = self._core_names.get(name)
        if known is not None:
            return known
        core = name
        count = 0
        while core.lower() in self._taken_names:
            count += 1
            core = f"{name}__case{count}"
        self._taken_names.add(core.lower())
        self._core_names[name] = core
        if core != name:
            self.diagnostics.info(
                "ERG_NAME_CASE",
                f"'{name}' differs from another name only in case; it is '{core}' in the model",
            )
        return core

    def _register(
        self, name: str, geometry: GeometryItem | GeometryGroup | GeometryGroupCutted
    ) -> None:
        if name not in self.geometries:
            self._order.append(name)
        else:
            self._rebind_member(name, self.geometries[name], geometry)
        self.geometries[name] = geometry
        # A new value is not the half space, the cutter or the node the name was before.
        self._half_spaces.discard(name)
        self._plane_cutters.discard(name)
        self._language.node_aliases.pop(name, None)

    def _rebind_member(
        self,
        name: str,
        old: GeometryItem | GeometryGroup | GeometryGroupCutted,
        new: GeometryItem | GeometryGroup | GeometryGroupCutted,
    ) -> None:
        """A name assigned again after it joined a group: the group follows the name.

        Combinations hold their members by name, so ``G = P1 + P2;``
        followed later by ``P1 = SHELL_...(...)`` makes G hold the new P1,
        placed by G's own transformations.  The old object is swapped for the
        new one in the group that holds it -- unless the new object contains
        the old one (``C = C + D``), which is a new group, not a redefinition.
        """
        if old is new or any(node is old for node in _subtree(new)):
            return
        known = self._holder_of(old)
        if isinstance(known, GeometryGroupCutted):
            # A cut group's targets and cutters are fixed when it is built.
            self.diagnostics.unsupported(
                "ERG_MEMBER_REDEFINED",
                f"'{name}' is assigned again after it joined the cut group "
                f"'{known.name}', which keeps the earlier definition",
            )
        elif known is not None:
            known.remove_child(old)
            known.add(new)
            self._rebound.append(old)
            self.diagnostics.info(
                "ERG_MEMBER_REDEFINED",
                f"'{name}' is assigned again after it joined '{known.name}'; "
                f"'{known.name}' now holds the new definition, as in the source model",
            )

    # -- attributes --------------------------------------------------------

    def _apply_attributes(
        self,
        name: str,
        item: GeometryItem,
        call: ast.Call,
        args: Arguments,
        sides: Sequence[int],
        line: int,
        *,
        directions: tuple[int, int] = (1, 2),
    ) -> None:
        """Apply every shell attribute present in *call* to *item*'s thermal mesh.

        ``directions`` says which of the source primitive's parametric
        directions this object's two are; it differs from the identity only for
        the faces of a decomposed box, which each span two of the box's three.
        """
        mesh = item.thermal_mesh
        self._apply_mesh(name, mesh, args, line, directions)
        self._apply_activity(mesh, args, sides, line)
        self._apply_materials(mesh, call, args, sides, line)
        self._apply_thickness(mesh, args, sides, line)
        self._apply_nodes(name, mesh, args, sides, line, directions)
        self._report_dropped(name, args, sides, line)
        self._defer_attributes(name, call, args, sides, line)
        self._through_thickness(item, args, line)

    def _through_thickness(self, item: GeometryItem, args: Arguments, line: int) -> None:
        """Keep *item*'s through-thickness setting for the conduction build.

        A shell that names none keeps the one it had, ``"BULK"`` at first.
        Conductance and emittance are taken at their values here.  A kind the
        reader does not know leaves the setting as it was (reported).
        """
        holder: dict[str, ThroughThicknessSetting] | None = getattr(
            self.model, "through_thickness", None
        )
        if holder is None:
            return
        before = holder.get(item.name, ThroughThicknessSetting(item.name))
        try:
            kind = args.text("through_cond", before.kind).upper()
            conductance = args.real("conductance", before.conductance)
            emittance = args.real("emittance", before.emittance)
        except EvaluationError as exc:
            self.diagnostics.error(
                "ERG_THROUGH_THICKNESS",
                f"'{item.name}': its through-thickness setting is not read: {exc}",
                line=line,
            )
            return
        if kind not in _THROUGH_KINDS:
            holder.setdefault(item.name, before)
            return
        holder[item.name] = ThroughThicknessSetting(
            item.name, cast("ThroughThicknessKind", kind), conductance, emittance
        )

    def _defer_attributes(
        self, name: str, call: ast.Call, args: Arguments, sides: Sequence[int], line: int
    ) -> None:
        """Keep the side labels and through-thickness settings of *name* as records."""
        for side in sides:
            labels: dict[str, Value] = {}
            for prefix in ("label", "model", "criticality"):
                value = args.raw(f"{prefix}{side}")
                if value is not None:
                    labels[prefix] = value
            if labels:
                self.deferred.side_labels.append(
                    SideLabel(
                        name=name,
                        function=call.name,
                        arguments=labels,
                        source=call.source,
                        line=line,
                        side=side,
                    )
                )
        through: dict[str, Value] = {}
        for key in ("through_cond", "conductance", "emittance"):
            value = args.raw(key)
            if value is not None:
                through[key] = value
        # A kind the conduction build applies is no record (see _through_thickness).
        known = str(through.get("through_cond", "BULK")).upper() in _THROUGH_KINDS
        if through and not known:
            self.deferred.through_thickness.append(
                ThroughThickness(
                    name=name, function=call.name, arguments=through, source=call.source, line=line
                )
            )

    def _apply_mesh(
        self,
        name: str,
        mesh: pcc.gmm.ThermalMesh,
        args: Arguments,
        line: int,
        directions: tuple[int, int],
    ) -> None:
        """Set the cut vectors from ESATAN's face counts, ratios or positions.

        ESATAN's parametric direction 1 is pycanha's, for every primitive the
        reader supports: both run around the circumference of a surface of
        revolution and along the first edge of a planar one.
        """
        for setter, signed in zip(("dir1_mesh", "dir2_mesh"), directions, strict=True):
            source = abs(signed)
            if not any(
                f"{key}{source}" in args for key in ("nodes", "ratio", "meshtype", "meshpositions")
            ):
                continue
            try:
                cuts = esatan_mesh_to_cuts(
                    nodes=args.integer(f"nodes{source}", 1),
                    ratio=args.real(f"ratio{source}", 1.0),
                    mesh_type=args.text(f"meshtype{source}", "regular"),
                    positions=args.reals(f"meshpositions{source}"),
                )
            except EvaluationError as exc:
                self.diagnostics.warning(
                    "ERG_BAD_MESH", f"'{name}' direction {source}: {exc}", line=line
                )
                continue
            if signed < 0:
                # A box face that runs this direction backwards: the cuts stay
                # where the box puts them, measured from the face's own start.
                cuts = tuple(1.0 - cut for cut in reversed(cuts))
            setattr(mesh, setter, list(cuts))

    def _apply_activity(
        self, mesh: pcc.gmm.ThermalMesh, args: Arguments, sides: Sequence[int], line: int
    ) -> None:
        for side in sides:
            if f"side{side}" not in args:
                continue
            raw = args.text(f"side{side}", "Active").strip().lower()
            raw = ACTIVITY_ALIASES.get(raw, raw)
            if raw not in ACTIVITY:
                self.diagnostics.warning(
                    "ERG_UNKNOWN_ACTIVITY", f"unknown surface activity '{raw}'", line=line
                )
                continue
            for attribute, active in zip(_ACTIVITY_ATTRIBUTES, ACTIVITY[raw], strict=True):
                setattr(mesh, attribute, with_side(getattr(mesh, attribute), side, active=active))

    def _apply_materials(
        self,
        mesh: pcc.gmm.ThermalMesh,
        call: ast.Call,
        args: Arguments,
        sides: Sequence[int],
        line: int,
    ) -> None:
        for side in sides:
            optical = self._lookup_optical(call, f"opt{side}", line)
            if optical is not None:
                setattr(mesh, f"side{side}_optical", optical)
            colour = self._lookup_colour(args, f"colour{side}", line)
            if colour is not None:
                setattr(mesh, f"side{side}_color", colour)

        composition = args.text("composition", "SINGLE").upper()
        if composition == "DUAL":
            for side in sides:
                bulk = self._lookup_bulk(call, args, f"bulk{side}", line)
                if bulk is not None:
                    setattr(mesh, f"side{side}_material", bulk)
            return
        bulk = self._lookup_bulk(call, args, "bulk", line)
        if bulk is not None:
            for side in sides:
                setattr(mesh, f"side{side}_material", bulk)

    def _lookup_optical(self, call: ast.Call, key: str, line: int) -> OpticalMaterial | None:
        expr = call.args.get(key)
        if not isinstance(expr, ast.Ref):
            return None
        optical = self.opticals.get(expr.name)
        if optical is None:
            self.diagnostics.warning(
                "ERG_UNKNOWN_OPTICAL", f"no optical named '{expr.name}'", line=line
            )
        return optical

    def _lookup_bulk(
        self, call: ast.Call, args: Arguments, key: str, line: int
    ) -> pcc.gmm.BulkMaterial | None:
        expr = call.args.get(key)
        if isinstance(expr, ast.Ref):
            bulk = self.bulks.get(expr.name)
            if bulk is None and expr.name not in self.bulks:
                self.diagnostics.warning(
                    "ERG_UNKNOWN_BULK", f"no bulk named '{expr.name}'", line=line
                )
            return bulk
        raw = args.raw(key)
        if not isinstance(raw, tuple):
            return None
        try:
            values = _numbers(raw)
        except (TypeError, ValueError):
            return None
        if is_uninitialised_bulk(values):
            return None
        try:
            return bulk_from_triple(f"{call.name}_{key}", values)
        except EvaluationError as exc:
            self.diagnostics.warning("ERG_BAD_BULK", str(exc), line=line)
            return None

    def _lookup_colour(self, args: Arguments, key: str, line: int) -> Color | None:
        """Resolve a palette name to the colour it stands for.

        Through the format's own palette rather than the core's: the names are
        an ESATAN concept, and resolving them here is what lets the writer find
        its way back to a name exactly.
        """
        if key not in args:
            return None
        name = args.text(key, DEFAULT_COLOUR)
        colour = colour_of(name)
        if colour is None:
            self.diagnostics.warning(
                "ERG_UNKNOWN_COLOUR",
                f"colour '{name}' is not in the palette; using {DEFAULT_COLOUR}",
                line=line,
            )
            return colour_of(DEFAULT_COLOUR)
        return colour

    def _apply_thickness(
        self, mesh: pcc.gmm.ThermalMesh, args: Arguments, sides: Sequence[int], line: int
    ) -> None:
        _ = line
        composition = args.text("composition", "SINGLE").upper()
        if composition == "DUAL":
            for side in sides:
                if f"thick{side}" in args:
                    setattr(mesh, f"side{side}_thick", args.real(f"thick{side}", 0.0))
            return
        if "thick" not in args:
            return
        first, second = split_thickness(args.real("thick", 0.0))
        if 1 in sides:
            mesh.side1_thick = first
        if 2 in sides:
            mesh.side2_thick = second

    def _apply_nodes(
        self,
        name: str,
        mesh: pcc.gmm.ThermalMesh,
        args: Arguments,
        sides: Sequence[int],
        line: int,
        directions: tuple[int, int] = (1, 2),
    ) -> None:
        """Map ``nbase`` / ``ndelta`` onto the per-side start and steps.

        A missing or zero ``nbase`` asks ESATAN to number the surface itself;
        it is numbered once the whole file is read (:meth:`_number_automatically`).
        """
        for side in sides:
            base_key = f"nbase{side}" if f"nbase{side}" in args else "nbase"
            if base_key not in args:
                continue
            base = args.integer(base_key, 0)
            if base == 0:
                setattr(mesh, f"node{side}_start", -1)
                continue
            setattr(mesh, f"node{side}_start", base)
            step, row_step = self._node_steps(name, mesh, args, side, line, directions)
            setattr(mesh, f"node{side}_step", step)
            if row_step is not None:
                setattr(mesh, f"node{side}_dir2_step", row_step)

    def _node_steps(
        self,
        name: str,
        mesh: pcc.gmm.ThermalMesh,
        args: Arguments,
        side: int,
        line: int,
        directions: tuple[int, int],
    ) -> tuple[int, int | None]:
        """The node-number steps along a surface's two directions on *side*.

        ``ndelta<side>_<d>`` steps direction *d* of the primitive (a box has
        three; each face takes those of the two it spans, whichever way it
        runs).  Without one, direction 1 takes ``ndelta<side>`` (or 1) and
        direction 2 continues after the nodes of direction 1 -- the second value
        is then None.  A direction-2 step of its own needs a mesh with
        per-direction steps; on one without, it is reported and the numbers
        continue after direction 1.
        """
        single_key = f"ndelta{side}" if f"ndelta{side}" in args else "ndelta"
        single = args.integer(single_key, 1)
        first, second = (f"ndelta{side}_{abs(direction)}" for direction in directions)
        step = args.integer(first, single) if first in args else single
        if second not in args:
            return step, None
        row_step = args.integer(second, 0)
        if row_step == step * (len(mesh.dir1_mesh) - 1):
            return step, None
        if hasattr(mesh, f"node{side}_dir2_step"):
            return step, row_step
        self.diagnostics.warning(
            "ERG_PER_DIRECTION_NDELTA",
            f"'{name}' surface {side} steps its node numbers by {row_step} along direction 2, "
            "which this mesh cannot hold; they continue after direction 1 instead",
            line=line,
        )
        return step, None

    def _report_dropped(self, name: str, args: Arguments, sides: Sequence[int], line: int) -> None:
        """Emit one diagnostic per attribute that has nowhere to go."""
        if args.text("analysis_type", "Lumped Parameter").lower().startswith("finite"):
            self.diagnostics.error(
                "ERG_FINITE_ELEMENT",
                f"'{name}' is a finite-element primitive; it is imported as lumped parameter, "
                "which changes its meaning",
                line=line,
            )
        kind = args.raw("through_cond")
        if kind is not None and str(kind).upper() not in _THROUGH_KINDS:
            self.diagnostics.warning(
                "ERG_THROUGH_THICKNESS",
                f"'{name}': through_cond = {kind!r} is not a kind this reader applies; the "
                "shell keeps its earlier through-thickness setting",
                line=line,
            )
        for prefix, code, what in (
            ("label", "ERG_DROPPED_LABEL", "node label"),
            ("criticality", "ERG_DROPPED_CRITICALITY", "radiative criticality"),
            ("model", "ERG_DROPPED_SUBMODEL", "sub-model name"),
            ("insulation", "ERG_DROPPED_INSULATION", "insulation layer"),
        ):
            for side in sides:
                if f"{prefix}{side}" in args:
                    self.diagnostics.warning(
                        code,
                        f"'{name}' surface {side}: {what} "
                        f"({args.raw(f'{prefix}{side}')!r}) is dropped",
                        line=line,
                    )

    # -- composition -------------------------------------------------------

    def _assign_composition(self, name: str, expr: ast.BinOp, line: int) -> None:
        """Build one ``a + b - c`` expression: everything added, less everything cut.

        The two operators may be mixed, and a mixed expression cuts the *whole*
        combination rather than only its first operand -- ESATAN's own
        documentation reaches that form by adding to an existing cut, writing
        ``c = a - b; c = c + d;`` back out as ``c = a + d - b``.  So the
        operands are split by their operator and not by their position.
        """
        terms, operators = _flatten(expr)
        # The leading term has no operator of its own; it is always combined.
        signs = ["+", *operators]
        if any(_names(term, name) for term in terms):
            self._extend_sum(name, signs, terms, line)
            return
        self._release_members(name, line)
        # A term that cannot be resolved -- most often a primitive this reader
        # skipped -- must not take its siblings down with it: the surviving
        # operands are still combined, and only the missing one is reported.
        triples = [
            (sign, term, self._geometry_operand(term, name, line))
            for sign, term in zip(signs, terms, strict=True)
        ]
        kept = []
        for sign, term, child in triples:
            if sign == "+" and isinstance(term, ast.Ref) and term.name in self._half_spaces:
                self.diagnostics.error(
                    "ERG_HALF_SPACE_OPERAND",
                    f"'{term.name}' is a half space, which can only cut; it was left out of "
                    f"the sum '{name}'",
                    line=line,
                )
            elif child is not None:
                kept.append((sign, term, child))
            elif isinstance(term, ast.Ref) and self._node_name(term.name) is not None:
                # Where the node stands among the sum's shapes: its place in
                # the model's order, which automatic numbering follows.
                node_name = self._node_name(term.name) or term.name
                self._node_owners[node_name] = (name, sum(1 for s, _, _ in kept if s == "+"))
        if not kept:
            if any((self._node_owners.get(_name_of(term)) or ("",))[0] == name for term in terms):
                # Nodes without geometry only: the sum still exists, to hold them.
                self._combine(name, [], line)
            return
        for _, term, _child in kept:
            if isinstance(term, ast.Ref):
                self.consumed.add(term.name)
        targets = [child for sign, _, child in kept if sign == "+"]
        cutters = [(term, child) for sign, term, child in kept if sign == "-"]
        if not cutters:
            self._combine(name, targets, line)
            return
        if not targets:
            # Every added operand went missing, so there is nothing left for the
            # cutters to act on and a cut group would be registered with no
            # target at all.  The reason each one went is already reported.
            self.diagnostics.error(
                "ERG_NO_CUT_TARGET",
                f"'{name}' has no geometry left to cut; the statement was skipped",
                line=line,
            )
            return
        self._cut(name, targets, cutters, line)

    def _release_members(self, name: str, line: int) -> None:
        """Give back what the sum *name* holds, before *name* is given another value.

        A name holds its last definition: ``G = P1 + P2; G = P2 + P3`` leaves
        G holding P2 and P3, and P1 in no group -- outside the model until a
        later sum takes it, and free for one to take.
        """
        old = self.geometries.get(name)
        if isinstance(old, GeometryGroupCutted):
            members: list[object] = [*old.targets, *old.cutters]
        elif isinstance(old, GeometryGroup):
            children = list(old.children)
            for child in children:
                old.remove_child(child)
            members = list(children)
        else:
            return
        released = [
            known
            for known, geometry in self.geometries.items()
            if known in self.consumed and any(geometry is member for member in members)
        ]
        for known in released:
            self.consumed.discard(known)
            self._released.add(known)
        if released:
            self.diagnostics.info(
                "ERG_GROUP_REDEFINED",
                f"'{name}' is given a new value; what it held ({', '.join(released)}) is in no "
                "group unless a later sum takes it",
                line=line,
            )

    def _extend_sum(
        self, name: str, signs: Sequence[str], terms: Sequence[ast.Expr], line: int
    ) -> None:
        """``G = G + X``: the sum G holds, with X added, read as one sum.

        A sum that names its own target is that target's sum written out with
        the new operands: ``c = a - b; c = c + d;`` is ``c = a + d - b``, so the
        cut reaches d too.  An operand G already holds stays one member -- a loop
        that adds a re-assigned shell to its group adds it once -- and one added
        to a group moved by ROTATE / TRANSLATE is moved with it.  A target that
        holds no sum is refused.
        """
        current = self.geometries.get(name)
        selves = [sign for sign, term in zip(signs, terms, strict=True) if _names(term, name)]
        if not isinstance(current, GeometryGroup | GeometryGroupCutted) or selves != ["+"]:
            self.diagnostics.error(
                "ERG_SELF_SUM",
                f"'{name}' is added to its own value, which is not a sum it can be added to "
                "(a combination or a cut, named once, with '+'); the statement was skipped",
                line=line,
            )
            return
        kept_senses: list[Any] = []
        if isinstance(current, GeometryGroupCutted):
            targets: list[GeometryItem | GeometryGroup | GeometryGroupCutted] = [*current.targets]
            kept: list[GeometryItem] = [*current.cutters]
            kept_senses = list(getattr(current, "cut_senses", []))
        else:
            targets, kept = list(current.children), []
        added, cutters = self._new_operands(name, signs, terms, [*targets, *kept], line)
        if not added and not cutters:
            return
        if isinstance(current, GeometryGroup) and not cutters:
            for child in added:
                current.add(child)
            return
        if isinstance(current, GeometryGroup):
            for child in targets:
                current.remove_child(child)
        self._cut(name, [*targets, *added], cutters, line, kept=kept, kept_senses=kept_senses)
        # What is added joins the sum where it stands: moved with it, as ESATAN
        # moves an operand added to a group that was rotated before.
        self.geometries[name].transform = current.transform

    def _new_operands(
        self,
        name: str,
        signs: Sequence[str],
        terms: Sequence[ast.Expr],
        held: Sequence[object],
        line: int,
    ) -> tuple[
        list[GeometryItem | GeometryGroup | GeometryGroupCutted],
        list[tuple[ast.Expr, GeometryItem | GeometryGroup | GeometryGroupCutted]],
    ]:
        """The operands a sum adds to *name*'s, other than *name* and what it *held*."""
        added: list[GeometryItem | GeometryGroup | GeometryGroupCutted] = []
        cutters: list[tuple[ast.Expr, GeometryItem | GeometryGroup | GeometryGroupCutted]] = []
        for sign, term in zip(signs, terms, strict=True):
            known = self.geometries.get(term.name) if isinstance(term, ast.Ref) else None
            if _names(term, name) or (
                known is not None and any(known is member for member in held)
            ):
                continue
            child = self._geometry_operand(term, name, line)
            if child is None:
                continue
            if isinstance(term, ast.Ref):
                self.consumed.add(term.name)
            if sign == "+":
                added.append(child)
            else:
                cutters.append((term, child))
        return added, cutters

    def _geometry_operand(
        self, expr: ast.Expr, owner: str, line: int
    ) -> GeometryItem | GeometryGroup | GeometryGroupCutted | None:
        """Resolve one operand of a composition, without taking ownership of it."""
        if not isinstance(expr, ast.Ref):
            self.diagnostics.error(
                "ERG_BAD_OPERAND",
                f"'{owner}' combines something that is not a geometry name",
                line=line,
            )
            return None
        if self._node_name(expr.name) is not None:
            # A node without geometry has no shape for the group: the sum is
            # remembered as its owner (in _assign_composition), which decides
            # whether the model reaches it.
            return None
        geometry = self.geometries.get(expr.name)
        if geometry is None:
            # A name this reader skipped on purpose has already been reported,
            # with the reason.  Raising a second error here would double-count
            # one reduction and hide the genuinely unknown names among them.
            if expr.name in self._skipped:
                self.diagnostics.info(
                    "ERG_SKIPPED_OPERAND",
                    f"'{owner}' combines '{expr.name}', a {self._skipped[expr.name]} that was "
                    "skipped; the remaining operands are combined without it",
                    line=line,
                )
            elif self.declared.get(expr.name) in _GEOMETRY_KINDS:
                # Declared and never given a shape: an empty geometry, which a
                # model uses as a placeholder.
                self.diagnostics.info(
                    "ERG_EMPTY_GEOMETRY",
                    f"'{owner}' combines '{expr.name}', which is declared but never defined; "
                    "it counts as empty",
                    line=line,
                )
            else:
                self.diagnostics.error(
                    "ERG_UNKNOWN_GEOMETRY",
                    f"'{owner}' refers to '{expr.name}', which was never built",
                    line=line,
                )
            return None
        if self._is_removed(geometry):
            # Its only face pair was removed: nothing of it takes part.
            return None
        if expr.name in self.consumed:
            # A shell may take part in the hierarchy only once; reusing one
            # would put the same object under two parents.
            self.diagnostics.error(
                "ERG_REUSED_GEOMETRY",
                f"'{expr.name}' is already part of the hierarchy and cannot also be used "
                f"in '{owner}'",
                line=line,
            )
            return None
        return geometry

    def _combine(
        self,
        name: str,
        children: Sequence[GeometryItem | GeometryGroup | GeometryGroupCutted],
        line: int,
    ) -> None:
        _ = line
        self._register(name, GeometryGroup(self._core_name(name), list(children)))

    def _cut(
        self,
        name: str,
        targets: Sequence[GeometryItem | GeometryGroup | GeometryGroupCutted],
        candidates: Sequence[tuple[ast.Expr, GeometryItem | GeometryGroup | GeometryGroupCutted]],
        line: int,
        *,
        kept: Sequence[GeometryItem] = (),
        kept_senses: Sequence[Any] = (),
    ) -> None:
        """Build a cut group, rejecting the cutter modes that are not representable.

        Every added operand is a target: the cut takes the combination, and a
        cut group holds the several targets that expresses directly, so the
        expression survives a round trip through the writer unchanged.
        *kept* are cutters already read, from the cut this one extends, and
        *kept_senses* their senses where the core holds them.
        """
        cutters: list[GeometryItem] = list(kept)
        # The sense of each cutter, for a core whose cut groups hold one; the
        # cutters of the cut this one extends keep theirs.
        senses: list[Any] = list(kept_senses) or [_KEEP_OUTSIDE] * len(kept)
        for term, candidate in candidates:
            cutter_name = term.name if isinstance(term, ast.Ref) else "<expression>"
            planes = self._enclosing_planes(cutter_name)
            if not isinstance(candidate, GeometryItem) and planes is None:
                self.diagnostics.unsupported(
                    "ERG_CUTTER_POINTS",
                    f"'{cutter_name}' keeps what it encloses, but its points are not a "
                    "right-handed set (a box's edges also at right angles), which ESATAN "
                    f"rearranges and this reader does not; the cut of '{name}' by it was skipped",
                    line=line,
                )
                continue
            if not isinstance(candidate, GeometryItem) and planes:
                # A box or a prism keeping what it encloses: everything outside
                # it is what lies outside one of its faces, so it cuts as the
                # half spaces beyond its faces.  It is a tool from here on.
                self._solid_form(cutter_name, line)
                cutters.extend(
                    self._half_space_item(cutter_name, point, outward, candidate.transform)
                    for point, outward in planes
                )
                senses.extend([_KEEP_OUTSIDE] * len(planes))
                self._plane_cutters.add(cutter_name)
                continue
            # A box arrives here as its six faces and a prism as its three walls;
            # a group cannot cut, so it is re-read as the closed solid the same
            # statement describes.
            cutter = (
                candidate
                if isinstance(candidate, GeometryItem)
                else self._solid_form(cutter_name, line)
            )
            if cutter is None:
                self.diagnostics.error(
                    "ERG_CUTTER_NOT_PRIMITIVE",
                    f"'{cutter_name}' is not a single primitive and cannot cut '{name}'",
                    line=line,
                )
                continue
            if isinstance(cutter.primitive, _FLAT_PRIMITIVES):
                cutters.append(self._plane_cutter(cutter_name, cutter))
                senses.append(_KEEP_OUTSIDE)
                self._plane_cutters.add(cutter_name)
                continue
            if (
                self.senses.get(cutter_name, 1) != -1
                and _KEEP_INSIDE is not None
                and pcc.gmm.is_closed_solid(cutter.primitive)
            ):
                # A core whose cut groups hold a sense per cutter keeps what
                # any closed cutter encloses, a curved one included.
                cutters.append(cutter)
                senses.append(_KEEP_INSIDE)
                continue
            if self.senses.get(cutter_name, 1) != -1:
                # sense = +1 keeps what the cutter encloses -- an intersection,
                # which the scene tree has no operation for, and which only a
                # box or a prism can be written as with half spaces.  It is also
                # the ESATAN default, so an omitted `sense` lands here.
                self.diagnostics.error(
                    "ERG_CUTTER_SENSE",
                    f"'{cutter_name}' cuts with sense = 1 (keep what is enclosed), which is "
                    f"not representable for this cutter; the cut of '{name}' by it was "
                    "skipped",
                    line=line,
                )
                self.deferred.keep_inside_cuts.append(
                    KeepInsideCut(
                        name=name,
                        function="cut",
                        arguments={"sense": self.senses.get(cutter_name, 1)},
                        source=term.source,
                        line=line,
                        cutter=cutter_name,
                    )
                )
                continue
            if not pcc.gmm.is_closed_solid(cutter.primitive):
                self.diagnostics.error(
                    "ERG_CUTTER_NOT_SOLID",
                    f"'{cutter_name}' does not bound a solid and cannot be used as a cutter",
                    line=line,
                )
                continue
            cutters.append(cutter)
            senses.append(_KEEP_OUTSIDE)
        if not cutters:
            self._combine(name, targets, line)
            return
        if _KEEP_INSIDE is not None and _KEEP_INSIDE in senses:
            group = GeometryGroupCutted(
                self._core_name(name), list(targets), cutters, cut_senses=senses
            )
        else:
            group = GeometryGroupCutted(self._core_name(name), list(targets), cutters)
        self._register(name, group)

    def _plane_cutter(self, name: str, flat: GeometryItem) -> GeometryItem:
        """A flat shell used as a cutter: the half-space on one of its sides.

        A flat cutter cuts as the infinite plane it lies in, whatever its own
        extent: ``sense = 1`` (the default) takes away everything on its
        surface 1 side, ``sense = -1`` everything on its surface 2 side.  That
        half-space is a closed solid -- a box far larger than any model, with
        one face in the plane -- placed by the flat shell's own transformation,
        so a ROTATE / TRANSLATE of the shell moves the plane with it.  Each use
        gets its own box, since a cutter belongs to one cut.
        """
        primitive = flat.primitive
        middle = np.array([0.5, 0.5])
        point = np.asarray(primitive.to_cartesian(middle), dtype=np.float64)
        normal = np.asarray(primitive.normal_at_uv(middle), dtype=np.float64)
        removed = normal if self.senses.get(name, 1) != -1 else -normal
        return self._half_space_item(flat.name, point, removed, flat.transform)

    def _half_space_item(
        self,
        base: str,
        point: npt.NDArray[np.float64],
        removed: npt.NDArray[np.float64],
        transform: pcc.gmm.CoordinateTransformation,
    ) -> GeometryItem:
        """The half space beyond the plane through *point*, on the side *removed* points to.

        A closed solid -- a box far larger than any model, with one face in the
        plane -- given in the cutter's own frame and placed by its *transform*.
        """
        placement = _transformation(
            point + removed * (0.5 * _HALF_SPACE_SIZE), _frame_with_z(removed)
        )
        return GeometryItem(
            self._fresh_name(f"{base}_half_space"),
            pcc.gmm.Cube(np.zeros(3), np.full(3, _HALF_SPACE_SIZE)),
            ThermalMesh(),
            placement.compose(transform),
        )

    def _enclosing_planes(
        self, name: str
    ) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] | None:
        """The faces of the box or prism *name* keeping its inside, as (point, outward normal).

        Empty for anything else -- a cutter with ``sense = -1``, or one whose
        inside is not bounded by planes -- and None for a box or prism whose
        points are not a right-handed set (a box's edges also orthogonal):
        ESATAN rearranges such points before use, which is not reproduced.
        """
        if self.senses.get(name, 1) == -1:
            return []
        axes = self.box_axes.get(name)
        if axes is not None:
            units = [edge / float(np.linalg.norm(edge)) for edge in axes.edges]
            skew = max(abs(float(np.dot(units[i], units[j]))) for i, j in ((0, 1), (0, 2), (1, 2)))
            if skew > _RIGHT_ANGLE_TOL or float(np.dot(np.cross(units[0], units[1]), units[2])) < 0:
                return None
            planes: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = []
            for edge, outward in zip(axes.edges, units, strict=True):
                planes += [(axes.origin, -outward), (axes.origin + edge, outward)]
            return planes
        corners = self.prism_corners.get(name)
        if corners is None:
            return []
        first, second, third, top = corners
        up = np.cross(second - first, third - first)
        up /= float(np.linalg.norm(up))
        height = float(np.dot(top - first, up))
        if height <= 0.0:
            return None
        walls = [
            (start, np.cross(end - start, up) / float(np.linalg.norm(end - start)))
            for start, end in ((first, second), (second, third), (third, first))
        ]
        return [(first, -up), (first + height * up, up), *walls]

    def _fresh_name(self, base: str) -> str:
        """A name nothing in the model has, for an object the file does not name."""
        name = base
        count = 1
        while name.lower() in self._taken_names:
            count += 1
            name = f"{base}_{count}"
        self._taken_names.add(name.lower())
        return name

    def _solid_form(self, name: str, line: int) -> GeometryItem | None:
        """Re-read a decomposed shape as a closed solid, since a group cannot cut.

        A cutting tool needs no mesh, optical properties or node numbers, so the
        flat faces built for the geometry reading are dropped and the registered
        object is replaced -- the shape was only ever going to be one of the two.
        Boxes and prisms are the two that have a solid reading; anything else
        has none, and ``None`` is what tells the caller to report that.
        """
        return self._box_solid_form(name, line) or self._prism_solid_form(name, line)

    def _box_solid_form(self, name: str, line: int) -> GeometryItem | None:
        """The closed-solid reading of a box, if *name* is one."""
        axes = self.box_axes.get(name)
        if axes is None:
            return None
        notes: list[Note] = []
        try:
            solid = box_solid(axes, notes)
        except EvaluationError as exc:
            self.diagnostics.error("ERG_BAD_PRIMITIVE", f"'{name}': {exc}", line=line)
            return None
        for code, message in notes:
            self.diagnostics.warning(code, f"'{name}': {message}", line=line)
        # The solid sits where the box's own points put it, and then wherever
        # ROTATE / TRANSLATE moved the box (its group of faces) since.
        placement = _transformation(solid.centre, solid.rotation)
        moved = self.geometries.get(name)
        item = GeometryItem(
            self._core_name(name),
            solid.primitive,
            ThermalMesh(),
            placement if moved is None else placement.compose(moved.transform),
        )
        self.geometries[name] = item
        self._boxes.pop(name, None)
        self.diagnostics.info(
            "ERG_BOX_CUTTER",
            f"'{name}' is a box used as a cutting tool, so it is read as a single closed "
            "solid rather than as its six faces",
            line=line,
        )
        return item

    def _prism_solid_form(self, name: str, line: int) -> GeometryItem | None:
        """The closed-solid reading of a triangular prism, if *name* is one.

        The prism's two triangular ends exist only in this reading, where they
        close the volume being subtracted and are never meshed or radiated.
        """
        corners = self.prism_corners.get(name)
        if corners is None:
            return None
        try:
            solid = prism_solid(corners)
        except EvaluationError as exc:
            self.diagnostics.error("ERG_BAD_PRIMITIVE", f"'{name}': {exc}", line=line)
            return None
        # Moved wherever ROTATE / TRANSLATE moved the prism (its group of walls).
        moved = self.geometries.get(name)
        item = GeometryItem(self._core_name(name), solid, ThermalMesh())
        if moved is not None:
            item.transform = moved.transform
        self.geometries[name] = item
        self._prisms.pop(name, None)
        self.diagnostics.info(
            "ERG_PRISM_CUTTER",
            f"'{name}' is a triangular prism used as a cutting tool, so it is read as a "
            "single closed solid -- with the two triangular ends its shell form has not",
            line=line,
        )
        return item

    def _single_combination(self, name: str, call: ast.Call, line: int) -> None:
        expr = call.args.get("geometry")
        child = self._geometry_operand(expr, name, line) if expr is not None else None
        if child is None or not isinstance(expr, ast.Ref):
            return
        self.consumed.add(expr.name)
        # A one-element combination exists precisely so it stays distinguishable
        # from an alias, so it is kept as a group rather than collapsed.
        self._register(name, GeometryGroup(self._core_name(name), [child]))

    def _assemble(self, name: str, call: ast.Call, line: int) -> None:
        """Bind two components with a relative placement.

        A static assembly -- no automatic orientation and no spin -- is exactly a
        group with the moving component transformed, and is imported without
        loss.  Anything kinematic is imported in its initial pose with the
        motion dropped.
        """
        args = self._arguments(call)
        self._report_unread(call, args, ("xt", "yt", "zt", "xr", "yr", "zr"))
        orientation = args.text("orientation", "NO_ORIENTATION").upper()
        rotation_rate = args.real("rotation_rate", 0.0)
        if orientation != "NO_ORIENTATION" or rotation_rate != 0.0:
            self.diagnostics.unsupported(
                "ERG_KINEMATIC_ASSEMBLY",
                f"'{name}' is a kinematic assembly (orientation {orientation!r}, rate "
                f"{rotation_rate}); it is imported in its initial pose and the motion is dropped",
                line=line,
            )
        reference = call.args.get("ref_comp")
        moving = call.args.get("moving_comp")
        if reference is None or moving is None:
            self.diagnostics.error(
                "ERG_BAD_ASSEMBLY", f"'{name}' needs ref_comp and moving_comp", line=line
            )
            return
        first = self._geometry_operand(reference, name, line)
        second = self._geometry_operand(moving, name, line)
        if first is None or second is None:
            return
        for expr in (reference, moving):
            if isinstance(expr, ast.Ref):
                self.consumed.add(expr.name)
        placement = _transformation(
            [args.real("xt", 0.0), args.real("yt", 0.0), args.real("zt", 0.0)],
            _rotation_matrix(args.angle("xr", 0.0), args.angle("yr", 0.0), args.angle("zr", 0.0)),
        )
        second.transform = second.transform.compose(placement)
        self._register(name, GeometryGroup(self._core_name(name), [first, second]))

    # -- transformations ---------------------------------------------------

    def _apply_transform(
        self, function: str, call: ast.Call, line: int, name: str | None = None
    ) -> None:
        """ROTATE / TRANSLATE an object in place; *name* is the symbol assigned, if any."""
        target = call.args.get("object_name")
        if isinstance(target, ast.Ref) and target.name in self._skipped:
            # The object was refused where it was defined, and said so there.
            self.diagnostics.info(
                "ERG_SKIPPED_OPERAND",
                f"{function} of '{target.name}', a {self._skipped[target.name]} that was "
                "skipped, is not applied",
                line=line,
            )
            return
        if not isinstance(target, ast.Ref) or target.name not in self.geometries:
            self.diagnostics.error(
                "ERG_TRANSFORM_TARGET",
                f"{function} names an object that does not exist",
                line=line,
            )
            return
        if name is not None and name != target.name:
            # `A = TRANSLATE(object_name = B)` makes A a moved copy and leaves B
            # where it is; a copy of a geometry is not built here.
            self.diagnostics.unsupported(
                "ERG_TRANSFORM_COPY",
                f"'{name}' would be a moved copy of '{target.name}', which is not built; "
                f"'{target.name}' stays where it is",
                line=line,
            )
            return
        if "configuration" in call.args:
            # A transformation that belongs to one configuration leaves the
            # nominal placement alone, and configurations are not read.
            self.diagnostics.unsupported(
                "ERG_CONFIGURED_TRANSFORM",
                f"{function} of '{target.name}' belongs to a configuration and was not applied",
                line=line,
            )
            return
        if target.name in self._plane_cutters:
            # Its cut was made of half spaces placed where the cutter stood
            # then, and those do not follow it.
            self.diagnostics.unsupported(
                "ERG_CUTTER_MOVED",
                f"{function} of '{target.name}' was not applied: it already cut as a plane, "
                "and the cut keeps the placement it had then",
                line=line,
            )
            return
        args = self._arguments(call)
        keys = (
            ("x_ang", "y_ang", "z_ang") if function == "ROTATE" else ("x_dist", "y_dist", "z_dist")
        )
        self._report_unread(call, args, keys)
        if function == "ROTATE":
            change = _transformation(
                np.zeros(3),
                _rotation_matrix(
                    args.angle("x_ang", 0.0),
                    args.angle("y_ang", 0.0),
                    args.angle("z_ang", 0.0),
                ),
            )
        else:
            change = CoordinateTransformation.from_translation(
                np.array(
                    [
                        args.real("x_dist", 0.0),
                        args.real("y_dist", 0.0),
                        args.real("z_dist", 0.0),
                    ]
                )
            )
        geometry = self.geometries[target.name]
        clear = bool(args.raw("clear"))
        # `clear` discards the whole accumulated placement -- the translation as
        # well as the rotation -- rather than only the part this call sets.
        geometry.transform = change if clear else geometry.transform.compose(change)

    # -- attribute overrides -----------------------------------------------

    def _dotted_override(self, statement: ast.Assignment) -> None:
        """``X.NBASE1 = 1000;`` -- one attribute of one object."""
        target = statement.target
        attribute = target.attribute
        if attribute is None:
            return
        geometry = self.geometries.get(target.name)
        if geometry is None:
            if self.declared.get(target.name) == "BULK" or target.name in self.bulk_values:
                self._bulk_field(target.name, attribute, statement.value, statement.line)
            elif not self._edit_value(target.name, attribute, statement):
                self.diagnostics.unsupported(
                    "ERG_ATTRIBUTE_TARGET",
                    f"'{'.'.join(target.path)}' was not applied: '{target.name}' has no "
                    "attribute of that name read here",
                    line=statement.line,
                )
            return
        if not _SHELL_ATTRIBUTE.fullmatch(attribute):
            # A shape parameter (XMAX, POINT2, RADIUS ...) edited after the
            # shell was built: the shape is not rebuilt.
            self.diagnostics.unsupported(
                "ERG_SHAPE_EDIT",
                f"'{'.'.join(target.path)}' was not applied: a shape edited after it was built "
                "keeps its first shape",
                line=statement.line,
            )
            return
        call = ast.Call(
            "attribute assignment",
            {attribute: statement.value},
            line=statement.line,
            end_line=statement.end_line,
            source=statement.source,
        )
        self._override_objects([geometry], call, _BOTH_SIDES, statement.line)
        # Set on the shell itself, the attribute no longer follows a variable.
        for bindings in self._language.bindings.values():
            for binding in bindings:
                if binding.item is geometry:
                    binding.overridden.add(attribute)

    def _edit_value(self, name: str, attribute: str, statement: ast.Assignment) -> bool:
        """``p.X = 1.0;`` on a POINT or COORDINATE, ``o.IR_EMISS = 0.8;`` on an OPTICAL.

        Edits that part of the value, and returns False for an attribute this
        does not know.  A shell given the optical earlier follows the edit, as
        it follows a whole new row; a shell built from the point keeps it as it
        was, where the source format would follow it, and that is reported.
        """
        parts = _VALUE_PARTS.get(self.declared.get(name, ""), {})
        rows = self._optical_rows.get(name, {})
        old = self.variables.get(name)
        point = old if attribute in parts and isinstance(old, tuple) else None
        if point is None and not (attribute in OPTICAL_PROPERTIES and _DEFAULT_ENVIRONMENT in rows):
            return False
        value = self._evaluate(statement.value, statement.line)
        if value is None:
            return True
        try:
            number = as_float(value)
        except EvaluationError as exc:
            self.diagnostics.error(
                "ERG_BAD_VALUE",
                f"'{name}.{attribute}' was not given {value!r}: {exc}",
                line=statement.line,
            )
            return True
        if point is not None:
            values: list[Value] = list(point)
            values[parts[attribute]] = number
            if name in self._language.shell_inputs and tuple(values) != point:
                self.diagnostics.warning(
                    "ERG_REBOUND_VARIABLE",
                    f"'{name}.{attribute}' is set to {number}; geometry already built from "
                    f"'{name}' keeps its earlier value, where the source model would follow it",
                    line=statement.line,
                )
            self.variables[name] = tuple(values)
            if tuple(values) != point and name in self._language.bindings:
                self._follow(name, statement.line)
        else:
            row = list(rows[_DEFAULT_ENVIRONMENT])
            row[OPTICAL_PROPERTIES.index(attribute)] = number
            self._set_optical_row(name, None, row)
        return True

    def _override(self, call: ast.Call) -> None:
        """``DEFINE_GEOMETRY_ATTRIBUTES`` / ``SET_ATTRIBUTE_RECURSIVE``."""
        expr = call.args.get("geometry")
        if not isinstance(expr, ast.Ref) or expr.name not in self.geometries:
            self.diagnostics.warning(
                "ERG_OVERRIDE_TARGET",
                f"{call.name} names an object that does not exist",
                line=call.line,
            )
            return
        # Both forms reach the whole subtree: an attribute definition applied to
        # a group, a cut or an assembly affects everything inside it, which is
        # what the recursive form does explicitly.
        sides = self._selected_sides(call)
        if call.name.upper() == "DEFINE_GEOMETRY_ATTRIBUTES":
            selection = [key for key in ("faces", "solid_surfaces", "volumes") if key in call.args]
            if selection == ["faces"] and self._face_optical(expr.name, call):
                return
            if selection:
                # Per-face and per-solid selections have no counterpart on a
                # mesh, which holds one value per side; applying them to the
                # whole surface would change faces the statement does not name.
                self.diagnostics.unsupported(
                    "ERG_ATTRIBUTE_SELECTION",
                    f"{call.name} with {selection[0]} was not applied: only shell_surfaces "
                    "selections are supported",
                    line=call.line,
                )
                self.deferred.face_attributes.append(
                    FaceAttributes(
                        name=expr.name,
                        function=call.name,
                        arguments=self._record_arguments(call),
                        source=call.source,
                        line=call.line,
                        selection=selection[0],
                    )
                )
                return
            call = _per_side(call, sides)
        self._override_objects([self.geometries[expr.name]], call, sides, call.line)

    def _face_optical(self, name: str, call: ast.Call) -> bool:
        """``faces = {k, ...}, optical = O`` on one shell: those face sides take O.

        Face k is the face pair ceil(k / 2), direction 1 fastest, on side 1 for
        an odd k and side 2 for an even one, and only that side's node takes the
        optical material.  Returns False, applying nothing, for anything else (a
        group, another attribute, a core whose meshes hold no per-face optical),
        which is then refused as before.
        """
        item = self.geometries.get(name)
        if set(call.args) != {"geometry", "faces", "optical"} or not isinstance(item, GeometryItem):
            return False
        mesh = item.thermal_mesh
        set_face_optical = getattr(mesh, "set_face_optical", None)
        if set_face_optical is None:
            return False
        faces = self._evaluate(call.args["faces"], call.line)
        optical = self._lookup_optical(call, "optical", call.line)
        numbers = _numbers(faces) if isinstance(faces, tuple) else _numbers((faces,))
        count = mesh.num_face_pairs
        if optical is None or not numbers:
            return False
        if any(not float(k).is_integer() or not 1 <= k <= 2 * count for k in numbers):
            self.diagnostics.error(
                "ERG_FACE_SELECTION",
                f"{call.name} of '{name}' names a face outside 1..{2 * count}; it was not applied",
                line=call.line,
            )
            return True
        for k in (int(k) for k in numbers):
            set_face_optical((k + 1) // 2 - 1, 1 if k % 2 else 2, optical)
        return True

    def _selected_sides(self, call: ast.Call) -> Sequence[int]:
        raw = call.args.get("shell_surfaces")
        if not isinstance(raw, ast.Array):
            return _BOTH_SIDES
        chosen = [
            int(item.value)
            for item in raw.items
            if isinstance(item, ast.Num) and int(item.value) in _BOTH_SIDES
        ]
        return tuple(chosen) or _BOTH_SIDES

    def _override_objects(
        self,
        targets: Iterable[GeometryItem | GeometryGroup | GeometryGroupCutted],
        call: ast.Call,
        sides: Sequence[int],
        line: int,
    ) -> None:
        args = self._arguments(call)
        for target in targets:
            for item in _items_of(target):
                self._apply_attributes(item.name, item, call, args, sides, line)


def _per_side(call: ast.Call, sides: Sequence[int]) -> ast.Call:
    """DEFINE_GEOMETRY_ATTRIBUTES with its side-less attributes spelled per side.

    The statement writes ``optical = X`` for the surfaces it selects where a
    primitive writes ``opt1`` / ``opt2``, and ``mesh_type1`` /
    ``mesh_positions1`` where a primitive writes ``meshtype1`` /
    ``meshpositions1``; respelling it once here lets the one attribute path
    serve both.
    """
    args = {
        key.replace("mesh_type", "meshtype").replace("mesh_positions", "meshpositions"): expr
        for key, expr in call.args.items()
    }
    for key, prefix in _SIDELESS_ATTRIBUTES.items():
        expr = args.pop(key, None)
        if expr is None:
            continue
        for side in sides:
            args.setdefault(f"{prefix}{side}", expr)
    return dataclasses.replace(call, args=args)


def _colour_unset_sides(mesh: pcc.gmm.ThermalMesh, args: Arguments) -> None:
    """Give the format's default colour to each side a definition does not colour.

    A new mesh has a colour of its own on each side, and on side 2 it is not
    the one the format gives an uncoloured surface.  Display only.
    """
    default = colour_of(DEFAULT_COLOUR)
    for side in _BOTH_SIDES:
        if f"colour{side}" not in args:
            setattr(mesh, f"side{side}_color", default)


def _name_of(expr: ast.Expr | None) -> str:
    """The name an argument gives: a symbol as written, or the text of a string."""
    if isinstance(expr, ast.Ref):
        return ".".join(expr.path)
    if isinstance(expr, ast.Str):
        return expr.value
    return ""


def _names(expr: ast.Expr, name: str) -> bool:
    """Whether *expr* is the plain symbol *name*."""
    return isinstance(expr, ast.Ref) and expr.path == (name,)


def _move_key[V](table: dict[str, V], old: str, new: str) -> None:
    """Re-key *table*'s entry for *old* under *new*, if it has one."""
    if old in table:
        table[new] = table.pop(old)


def _items_of(
    geometry: GeometryItem | GeometryGroup | GeometryGroupCutted,
) -> Iterable[GeometryItem]:
    """Every leaf primitive in a subtree.

    An override applied to a group or a cut reaches everything inside it, so the
    three override forms differ only in which objects they start from.
    """
    if isinstance(geometry, GeometryItem):
        yield geometry
        return
    children: list[object] = list(geometry.children)
    if isinstance(geometry, GeometryGroupCutted):
        children = [*geometry.targets, *geometry.cutters]
    for child in children:
        if isinstance(child, GeometryItem | GeometryGroup | GeometryGroupCutted):
            yield from _items_of(child)


def _surfaces(geometry: object) -> Iterable[GeometryItem]:
    """Every surface under *geometry*, in the model's order, depth first.

    The order is the operands of each combination as written; a cut contributes
    its targets, never its cutters, which have no surfaces of their own.
    """
    if isinstance(geometry, GeometryItem):
        yield geometry
        return
    children: list[object] = []
    if isinstance(geometry, GeometryGroupCutted):
        children = list(geometry.targets)
    elif isinstance(geometry, GeometryGroup):
        children = list(geometry.children)
    for child in children:
        yield from _surfaces(child)


def _unnumbered_sides(mesh: pcc.gmm.ThermalMesh) -> list[int]:
    """The active sides of a mesh that no node number was given to."""
    return [
        side
        for side in _BOTH_SIDES
        if getattr(mesh, f"node{side}_start") < 0 and mesh.is_side_active(side)
    ]


def _stated_numbers(mesh: pcc.gmm.ThermalMesh) -> Iterable[int]:
    """The node numbers a mesh's numbered sides give its faces."""
    cells = [(i, j) for j in range(len(mesh.dir2_mesh) - 1) for i in range(len(mesh.dir1_mesh) - 1)]
    for side in _BOTH_SIDES:
        if getattr(mesh, f"node{side}_start") >= 0:
            yield from (int(mesh.node_of(i, j, side)) for i, j in cells)


def _subtree(geometry: object) -> Iterable[object]:
    """*geometry* and every group, cut and item under it."""
    pending = [geometry]
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, GeometryGroupCutted):
            pending.extend([*node.targets, *node.cutters])
        elif isinstance(node, GeometryGroup):
            pending.extend(node.children)


def _numbers(value: object) -> list[float]:
    """Read a vector literal as plain floats, rejecting anything else."""
    if not isinstance(value, tuple):
        return []
    return [float(item) for item in value if isinstance(item, int | float)]


def _names_read(*exprs: ast.Expr) -> set[str]:
    """The plain names *exprs* read, except inside ``EVAL``, which freezes them."""
    names: set[str] = set()
    pending: list[ast.Expr] = list(exprs)
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Ref):
            names.add(current.name)
        elif isinstance(current, ast.Index):
            pending.extend((current.target, *current.indices))
        elif isinstance(current, ast.Vector | ast.Array):
            pending.extend(current.items)
        elif isinstance(current, ast.BinOp):
            pending.extend((current.left, current.right))
        elif isinstance(current, ast.UnaryOp):
            pending.append(current.operand)
        elif isinstance(current, ast.Call) and current.name.upper() != "EVAL":
            pending.extend((*current.args.values(), *current.positional))
    return names


def _plain_names(expr: ast.Expr) -> Iterable[str]:
    """Every plain symbol *expr* reads (an attribute path is not a plain read)."""
    pending: list[ast.Expr] = [expr]
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Ref):
            if len(current.path) == 1:
                yield current.name
        elif isinstance(current, ast.Index):
            pending.extend((current.target, *current.indices))
        elif isinstance(current, ast.Vector | ast.Array):
            pending.extend(current.items)
        elif isinstance(current, ast.BinOp):
            pending.extend((current.left, current.right))
        elif isinstance(current, ast.UnaryOp):
            pending.append(current.operand)
        elif isinstance(current, ast.Call):
            pending.extend((*current.args.values(), *current.positional))


def _type_mismatch(kind: str, value: Value) -> str:
    """Why *value* cannot be held by a scalar of *kind*; empty when it can."""
    if isinstance(value, bool):
        return ""
    if kind == "REAL" and isinstance(value, int):
        return "a REAL cannot hold an INTEGER (no mixed arithmetic)"
    if kind == "INTEGER" and isinstance(value, float) and not value.is_integer():
        return "an INTEGER cannot hold a REAL"
    return ""


def _flat_position(subscripts: Sequence[int], shape: Sequence[int]) -> int | None:
    """The 1-based place of an element held row by row, or None when it is outside."""
    if len(subscripts) != len(shape) or any(
        not 1 <= sub <= extent for sub, extent in zip(subscripts, shape, strict=True)
    ):
        return None
    position = 0
    for sub, extent in zip(subscripts, shape, strict=True):
        position = position * extent + (sub - 1)
    return position + 1


def _extent_text(name: str, shape: Sequence[int]) -> str:
    """``m[1..2, 1..3]``: the declared extents, for a message."""
    return f"{name}[{', '.join(f'1..{extent}' for extent in shape)}]"


def _literal(value: Value, where: ast.Index) -> ast.Expr:
    """A value held by an array as the literal that stands for it in an expression."""

    def number(item: int | float) -> ast.Num:
        return ast.Num(item, line=where.line, end_line=where.end_line, source=where.source)

    if isinstance(value, int | float) and not isinstance(value, bool):
        return number(value)
    if isinstance(value, tuple) and all(
        isinstance(item, int | float) and not isinstance(item, bool) for item in value
    ):
        items = tuple(number(item) for item in value if isinstance(item, int | float))
        return ast.Vector(items, line=where.line, end_line=where.end_line, source=where.source)
    msg = f"{where.name} holds {value!r}, which cannot be read as an element"
    raise EvaluationError(msg)


def _row_step(mesh: pcc.gmm.ThermalMesh, side: int) -> int:
    """The node-number step from one row of *mesh* to the next (along direction 2)."""
    node_step = getattr(mesh, "node_step", None)
    if node_step is not None:
        return int(node_step(2, side))
    return int(getattr(mesh, f"node{side}_step")) * (len(mesh.dir1_mesh) - 1)


def _iter_indices(expr: ast.Expr) -> Iterable[ast.Index]:
    """Every array read inside *expr*, however deeply nested."""
    pending: list[ast.Expr] = [expr]
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Index):
            yield current
            pending.extend(current.indices)
        elif isinstance(current, ast.Vector | ast.Array):
            pending.extend(current.items)
        elif isinstance(current, ast.BinOp):
            pending.extend((current.left, current.right))
        elif isinstance(current, ast.UnaryOp):
            pending.append(current.operand)
        elif isinstance(current, ast.Call):
            pending.extend(current.args.values())
            pending.extend(current.positional)


def _describe_statement(statement: ast.Statement) -> str:
    """Name a statement the way a reader of the source file would recognise it."""
    if isinstance(statement, ast.CallStmt):
        return statement.name.upper()
    if isinstance(statement, ast.Declaration):
        return f"{statement.kind.upper()} declaration"
    return type(statement).__name__


def _flatten(expr: ast.Expr) -> tuple[list[ast.Expr], list[str]]:
    """Unpick a left-associated ``+``/``-`` chain into its operands and operators."""
    terms: list[ast.Expr] = []
    operators: list[str] = []
    node = expr
    while isinstance(node, ast.BinOp) and node.op in "+-":
        terms.append(node.right)
        operators.append(node.op)
        node = node.left
    terms.append(node)
    terms.reverse()
    operators.reverse()
    return terms, operators


def read_erg_into(
    model: pcc.gmm.GeometryModel,
    path: str | Path,
    *,
    strict: bool = False,
    on_diagnostic: Callable[[Diagnostic], None] | None = None,
    prop_env: str | None = None,
    relocate_includes: bool = False,
    number_automatically: bool = True,
    parse_workers: int | None = None,
) -> DiagnosticCollector:
    """Read ESATAN geometry from *path* into an existing model.

    *prop_env* selects the property environment (``"EOL"``, say) whose optical
    rows are used; an optical without a row for it, and every optical when it
    is None, uses its default row.

    A side given no node number is numbered as ESATAN numbers it, unless
    *number_automatically* is False, which leaves it unnumbered.

    An included file that cannot be found raises.  With *relocate_includes*,
    include paths written for another folder are moved to this one: see
    :mod:`pycanha.io.esatan.includes`.

    Returns the diagnostics produced, which is how a caller finds out what the
    source expressed that the model does not.  ``parse_workers`` above 1 parses
    a large file on that many processes (the same result).
    """
    collector = DiagnosticCollector(
        source=str(path),
        strict=strict,
        operation="Read ESATAN geometry",
        on_diagnostic=on_diagnostic,
    )

    def relocated(old: str, new: Path) -> None:
        collector.info(
            "ERG_INCLUDE_RELOCATED",
            f"includes under '{old}' are read from '{new}'",
        )

    resolver = IncludeResolver(
        path, relocate=relocate_includes, suffixes=_INCLUDE_SUFFIXES, on_relocated=relocated
    )
    parsed = parse_file(path, collector=collector, resolver=resolver, workers=parse_workers)
    if parsed.name and parsed.name != model.name:
        collector.info(
            "ERG_MODEL_NAME",
            f"the file declares model '{parsed.name}'; it was read into '{model.name}'",
        )
    builder = _Builder(model, collector, prop_env=prop_env)
    builder.run(parsed, number_automatically=number_automatically)
    collector._deferred = builder.deferred
    collector.report()
    return collector
