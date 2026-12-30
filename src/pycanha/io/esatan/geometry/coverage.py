"""What the reader does with every ESATAN geometry construct.

This is the inventory behind the coverage table in the documentation, which is
regenerated from here on every docs build rather than kept as a checked-in file
that could quietly fall behind the code.

Only two things here are written by hand: the list of constructs, and a note
explaining each one.  **The disposition is derived** from the reader's own
mapping tables in :mod:`.mappings`, so a primitive that gains an implementation
changes its row by being implemented, not by anyone remembering to say so.
:mod:`tests.io.esatan.test_erg_coverage_table` fails if the two ever disagree.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pycanha_core as pcc

from .mappings import BOXES, PRIMITIVES, PRISMS, UNSUPPORTED_CONSTRUCTS, UNSUPPORTED_PRIMITIVES

#: Whether the core's cut groups hold a sense per cutter (keep inside or outside).
_CUTS_HOLD_A_SENSE = hasattr(pcc.gmm, "CutSense")

#: Whether the core's bulk materials can name a table over the temperature.
_BULKS_TAKE_TABLES = hasattr(pcc.gmm.BulkMaterial, "conductivity_table")

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

__all__ = ["COLUMNS", "STATUSES", "Row", "rows", "to_csv"]

COLUMNS = ("construct", "kind", "fixture", "pycanha_status", "note")

#: What the reader does with a construct.
#:
#: ``supported``   -- represented without loss
#: ``lossy``       -- represented, but something about it is dropped
#: ``dropped``     -- skipped with a diagnostic; the model loads without it
#: ``unsupported`` -- no representation at all
#: ``n/a``         -- not a geometry construct, or has no effect
STATUSES = ("supported", "lossy", "dropped", "unsupported", "n/a")


@dataclass(frozen=True)
class Row:
    """One construct's disposition."""

    construct: str
    kind: str
    fixture: str
    pycanha_status: str
    note: str

    def as_dict(self) -> dict[str, str]:
        return {column: getattr(self, column) for column in COLUMNS}


@dataclass(frozen=True)
class _Entry:
    """Everything about a construct the reader's tables cannot tell us."""

    kind: str
    note: str = ""
    status: str = ""
    """Set only where the mapping tables do not decide it -- statements, attributes."""


_PIPES = "pipes generate fluid nodes and convective links, which are not modelled"
_BOX_NOTE = "six rectangles as geometry, one closed solid as a cutter"

#: Every ESATAN geometry construct, in the order the table presents them.
_INVENTORY: Mapping[str, _Entry] = {
    # -- primitives given in the shell's own coordinate system
    "SHELL_SCS_DISC": _Entry("primitive"),
    "SHELL_SCS_CYLINDER": _Entry("primitive"),
    "SHELL_SCS_CONE": _Entry("primitive", "given as semi_ang + hmin/hmax, not two radii"),
    "SHELL_SCS_SPHERE": _Entry("primitive", "latitudes become axial truncations r*sin(lat)"),
    "SHELL_SCS_RECTANGLE": _Entry("primitive"),
    "SHELL_SCS_PARABOLOID": _Entry("primitive", "a lower truncation (hmin) is dropped"),
    "SHELL_SCS_BOX": _Entry("primitive", _BOX_NOTE),
    "SHELL_SCS_TRIANGLE": _Entry("primitive", "not yet mapped", status="unsupported"),
    "SHELL_SCS_TRIANGULAR_PRISM": _Entry(
        "primitive", "three side walls; the triangular ends do not exist"
    ),
    "SHELL_SCS_TRAPEZOID": _Entry(
        "primitive", "a bilinear quadrilateral; direction 1 is the gamma_min edge"
    ),
    "SHELL_SCS_TORUS": _Entry("primitive"),
    "SHELL_SCS_PIPE": _Entry("component", _PIPES),
    "SHELL_SCS_PIPE_BEND": _Entry("component", _PIPES),
    # -- the same shapes given by points
    "SHELL_TRIANGLE": _Entry("primitive"),
    "SHELL_RECTANGLE": _Entry("primitive", "the three corners are named 1, 2 and 4"),
    "SHELL_QUADRILATERAL": _Entry("primitive", "an off-plane point4 is projected"),
    "SHELL_DISC": _Entry("primitive", "centre, axis, rim, sector, inner rim"),
    "SHELL_CYLINDER": _Entry("primitive", "origin, axis and height, radius, sector"),
    "SHELL_CONE": _Entry("primitive", "apex first; point5 makes it a frustum"),
    "SHELL_SPHERE": _Entry("primitive", "point5/6 truncate by axial height"),
    "SHELL_PARABOLOID": _Entry("primitive", "a lower truncation (point5) is dropped"),
    "SHELL_BOX": _Entry("primitive", _BOX_NOTE),
    "SHELL_TRIANGULAR_PRISM": _Entry(
        "primitive",
        "three side walls; the triangular ends do not exist. point4 gives the "
        "height along the base normal, so the prism is a right one",
    ),
    "SHELL_TORUS": _Entry("primitive"),
    "SHELL_HALF_SPACE": _Entry(
        "primitive",
        "the plane z = height, cutting with either sense; it only cuts, so it is never "
        "part of the model",
        status="supported",
    ),
    "SHELL_PIPE": _Entry("component", _PIPES),
    "SHELL_PIPE_BEND": _Entry("component", _PIPES),
    "SOLID_CYLINDER_PARAMS": _Entry("helper", "a parameter helper rather than a primitive"),
    "SOLID_CONE_PARAMS": _Entry("helper", "a parameter helper rather than a primitive"),
    "SOLID_* (solid primitives)": _Entry(
        "structure",
        "a solid other than the lumped forms below is meshed in volume, which is not "
        "represented: refused by name, and a sum or a transformation that names it goes on "
        "without it",
        status="unsupported",
    ),
    "SOLID_RECTANGLE_POINTS / SOLID_CYLINDER_POINTS, lumped": _Entry(
        "structure",
        "volume nodes and one surface shell per boundary cell face; a box's conductors are "
        "built, a cylinder's all but those around its axis (reported); a cylinder given "
        "point4 is a sector, whose flat faces are not joined (reported); regular meshes "
        "of ratio 1 only",
        status="supported",
    ),
    "NON_GEOMETRIC_THERMAL_NODE": _Entry(
        "node",
        "kept beside the shapes and added by the conduction build; numbered automatically "
        "where it stands when it has no node_number",
        status="supported",
    ),
    "NON_GEOMETRIC_FLUID_NODE": _Entry("node", "a fluid node; no thermo-hydraulic model here"),
    # -- composition and placement
    "combine (+)": _Entry(
        "structure",
        "a name holds its last sum; a sum that names its own target adds to it",
        status="supported",
    ),
    "cut (-), sense = -1": _Entry("structure", status="supported"),
    "cut (-), sense = +1": _Entry(
        "structure",
        "keeps what any closed cutter encloses on a core whose cuts hold a sense; without "
        "one, a curved cutter's is refused, a box or a prism keeps it (next row), and a flat "
        "shell cuts with either sense",
        status="supported" if _CUTS_HOLD_A_SENSE else "unsupported",
    ),
    "cut (-), sense = +1, box or prism": _Entry(
        "structure",
        "keeps what the box or prism encloses, cut as the half spaces beyond its faces",
        status="supported",
    ),
    "cut with a planar cutter": _Entry(
        "structure",
        "a flat shell or a SHELL_HALF_SPACE cuts away one side of its plane, either sense",
        status="supported",
    ),
    "cut with a box": _Entry(
        "structure", "re-read as a closed solid when it appears after a -", status="supported"
    ),
    "combine and cut in one expression": _Entry(
        "structure", "the cut takes the whole combination", status="supported"
    ),
    "SINGLE_COMBINATION": _Entry("structure", status="supported"),
    "ROTATE": _Entry(
        "transform",
        "X then Y then Z about fixed axes; composes with the existing placement",
        status="supported",
    ),
    "ROTATE(clear = TRUE)": _Entry(
        "transform",
        "discards the whole accumulated placement, translation included",
        status="supported",
    ),
    "TRANSLATE": _Entry("transform", status="supported"),
    "copy by TRANSLATE / ROTATE": _Entry(
        "transform",
        "Y = TRANSLATE(object_name = X, ...) makes Y a moved copy and leaves X; the parts "
        "of a copied group are named after the copy",
        status="supported",
    ),
    "ROTATE / TRANSLATE in a configuration": _Entry(
        "transform", "not applied to the nominal placement; reported", status="unsupported"
    ),
    "GEOMETRY vector": _Entry(
        "structure",
        "each element is a geometry named c[k], as the source model labels it; a matrix of "
        "geometries is refused",
        status="supported",
    ),
    "ASSEMBLE, static": _Entry("structure", "orientation NO_ORIENTATION", status="supported"),
    "ASSEMBLE, kinematic": _Entry(
        "structure",
        "components imported where they are defined; the motion and initial_angle are dropped",
        status="lossy",
    ),
    # -- meshing and node numbering
    'meshType "regular" + nodes/ratio': _Entry("mesh", status="supported"),
    'meshType "positions" + meshPositions': _Entry("mesh", status="supported"),
    "nbase / ndelta": _Entry("nodes", status="supported"),
    "nbase absent or zero": _Entry(
        "nodes",
        "numbered as ESATAN does once the file is read: model order, one run per surface",
        status="supported",
    ),
    "ndeltaY_X (per direction)": _Entry(
        "nodes",
        "a step per direction, a box's faces taking those of the directions they span; a "
        "direction-2 step other than the consecutive one needs a mesh with per-direction steps, "
        "and without one it is reported and the numbers continue after direction 1",
        status="lossy",
    ),
    "face order within a surface": _Entry(
        "nodes", "direction 1 varies fastest, as STEP-TAS does", status="supported"
    ),
    # -- per-side attributes
    "side1 / side2 Active|Inactive": _Entry("attribute", status="supported"),
    "side1 / side2 Radiative|Conductive": _Entry(
        "attribute", "a mesh carries one activity per calculation", status="supported"
    ),
    "opt1 / opt2": _Entry("attribute", status="supported"),
    "colour1 / colour2": _Entry(
        "attribute", "resolved through the format's 32-colour palette", status="supported"
    ),
    'composition "SINGLE" + thick': _Entry(
        "attribute",
        "half the thickness to each conductively active surface; a shell with "
        "neither side conducting has no use for one and keeps none",
        status="supported",
    ),
    'composition "DUAL" + thickY': _Entry("attribute", status="supported"),
    "bulk / bulkY": _Entry("attribute", status="supported"),
    "label1 / label2": _Entry("attribute", status="dropped"),
    "criticality1 / criticality2": _Entry("attribute", status="dropped"),
    "model1 / model2 (sub-model)": _Entry(
        "attribute",
        "the most valuable loss for correlating results; two sub-models on one node "
        "number are an error",
        status="dropped",
    ),
    "analysis_type Finite Element": _Entry(
        "attribute", "imported as lumped parameter, a semantic change", status="dropped"
    ),
    "through_cond / conductance / emittance": _Entry(
        "attribute",
        "BULK, NONE and EFFECTIVE applied by the conduction build per face pair, the values "
        "taken where given; another kind is recorded",
        status="supported",
    ),
    "insulation1 / insulation2": _Entry("attribute", status="dropped"),
    "sense on a non-cutter": _Entry("attribute", "has no effect except on cutting", status="n/a"),
    # -- materials
    "BULK + triple": _Entry(
        "material", "[density, specific heat, conductivity]", status="supported"
    ),
    "DEFINE_BULK": _Entry("material", status="supported"),
    "orthotropic bulk": _Entry(
        "material", "cond1 is kept as the single conductivity", status="lossy"
    ),
    "OPTICAL + 8-value row": _Entry(
        "material", "the two diffuse reflectivities are derived", status="supported"
    ),
    "DEFINE_OPTICAL": _Entry("material", status="supported"),
    "[BOL] / [EOL] rows": _Entry(
        "material",
        "selected with prop_env; an optical without the selected row uses its default",
        status="supported",
    ),
    # -- statements
    "POINT declaration": _Entry("statement", status="supported"),
    "REAL / INTEGER / CONST": _Entry("statement", status="supported"),
    "array declaration": _Entry(
        "statement",
        "vectors and matrices; a matrix's initialiser fills it row by row (the last subscript "
        "fastest), and the array stays usable whole",
        status="supported",
    ),
    "array element assignment": _Entry(
        "statement",
        "elements are substituted where they are used, so the array itself is not kept and a "
        "model written back has literal values in place of it",
        status="lossy",
    ),
    "array element read": _Entry(
        "statement",
        "indices count from one and may be computed; an element nothing assigned reads as zero "
        "and is reported",
        status="lossy",
    ),
    "expressions and functions": _Entry(
        "statement", "evaluated eagerly; trigonometry in degrees", status="supported"
    ),
    "dynamic re-binding": _Entry(
        "statement",
        "a shell given a REAL or POINT by name as a shape parameter or a thickness follows its "
        "later values; read in an expression, in another attribute or by a box or prism, the "
        "value is frozen where it is read and a later change is reported",
        status="lossy",
    ),
    "INCLUDE": _Entry(
        "statement",
        "spliced, keeping per-file line numbers; inside a construct, read with its branch",
        status="supported",
    ),
    "IF / SWITCH": _Entry(
        "statement",
        "run as the source format runs them; a malformed one is refused",
        status="supported",
    ),
    "FOR / WHILE / REPEAT": _Entry(
        "statement", "run until the test ends them, up to an iteration limit", status="supported"
    ),
    "DELETE": _Entry(
        "statement", "the name is free again; a geometry leaves the model", status="supported"
    ),
    "DELETE_GEOMETRY / DELETE_SHELL": _Entry(
        "statement", "also takes a part out of a cut group", status="supported"
    ),
    "DELETE of one element or environment": _Entry(
        "statement", "parsed and reported; the whole array or optical stays", status="unsupported"
    ),
    "attribute of an array element": _Entry(
        "statement", "parsed and reported; the element is left as it was", status="unsupported"
    ),
    "user-defined procedure": _Entry(
        "statement", "parsed and reported; it is not run, nor are calls to it", status="unsupported"
    ),
    "DEFINE (substitution)": _Entry("statement", status="unsupported"),
    "DEFINE_GEOMETRY_ATTRIBUTES": _Entry(
        "statement",
        "shell_surfaces selections; a faces selection giving only an optical is applied to "
        "those face sides, and one giving node numbers to one cell while a start and a step "
        "per direction still number the surface; other faces, solid_surfaces and volumes "
        "selections are skipped",
        status="lossy",
    ),
    "SET_ATTRIBUTE_RECURSIVE": _Entry("statement", status="supported"),
    "dotted attribute assignment": _Entry(
        "statement",
        "a shell's surface attributes; a bulk's, a point's, a coordinate's or an optical's fields",
        status="supported",
    ),
    "shape parameter edited after definition": _Entry(
        "statement",
        "XMAX, POINT2 ...: the shell keeps its first shape; reported",
        status="unsupported",
    ),
    "REMOVE_FACE / RESTORE_FACES": _Entry(
        "statement", "the faces stay, so the surface keeps area", status="unsupported"
    ),
    "PROPERTY / DEFINE_PROPERTY": _Entry(
        "statement",
        "a table over the temperature (in degC, or in K with temperature_units) that a bulk "
        "takes as its conductivity or specific heat is applied as the material's table, linear "
        "inside and held at its ends outside; a step-wise one gives its value at 0 degC "
        "(ERG_PROPERTY_FROZEN); any other use stays a record, reported as not applied",
        status="supported" if _BULKS_TAKE_TABLES else "unsupported",
    ),
    "GROUP": _Entry("statement", "kept as a record of the read, not applied", status="unsupported"),
    "DEFINE_CONDUCTIVE_INTERFACE": _Entry(
        "conductor",
        "FUSED between two shells: joined by the conduction build; another connection type is "
        "kept as a record of the read",
        status="supported",
    ),
    "DEFINE_CONTACT_ZONE": _Entry(
        "conductor",
        "kept as a record of the read; no conductors are generated",
        status="unsupported",
    ),
    "CONDUCTIVE_CONDUCTOR": _Entry(
        "conductor", "kept as a record of the read, not applied", status="unsupported"
    ),
    "TOTAL_AREA_HEAT_LOAD / TEMPERATURE / ...": _Entry(
        "boundary condition", "kept as a record of the read, not applied", status="unsupported"
    ),
    "DEFINE_CAPACITANCE_OVERRIDE": _Entry(
        "capacitance override",
        "kept as a record of the read, for the analysis cases that select it; not applied",
        status="unsupported",
    ),
    "CAVITY": _Entry("statement", status="unsupported"),
}


def _status_of(construct: str, entry: _Entry) -> tuple[str, str]:
    """The reader's disposition for *construct*, read off its own tables."""
    if construct in BOXES or construct in PRISMS:
        # Faithful either way, but the single-primitive identity is gone.
        return "lossy", entry.note or "decomposed into flat faces"
    if construct in PRIMITIVES:
        return entry.status or "supported", entry.note
    if construct in UNSUPPORTED_PRIMITIVES:
        return "unsupported", entry.note or UNSUPPORTED_PRIMITIVES[construct]
    if construct in UNSUPPORTED_CONSTRUCTS:
        return "unsupported", entry.note or UNSUPPORTED_CONSTRUCTS[construct]
    return entry.status or "unknown", entry.note


#: How to spot a construct that is not simply a procedure call by name.
#:
#: Each pattern matches the construct itself, never an identifier some model
#: happens to use for it: a name is a fixture's business, and a table that knows
#: one has to be edited every time a fixture is.
_PATTERNS: Mapping[str, str] = {
    "combine (+)": r"=\s*\w+(\s|\n)*\+",
    "cut (-), sense = -1": r"sense\s*=\s*-\s*1",
    # A cut whose cutter asks to keep what it encloses.  `sense = 1` also
    # appears on primitives that never cut anything, where it means nothing, so
    # the match is the subtraction and the sense together -- across the lines
    # between them, since the two are written on separate statements.
    "cut (-), sense = +1": (
        r"(?s)\b(\w+)\s*=\s*[\w.]+\s*\(\s*(?:[^()]*?,)?\s*sense\s*=\s*1\b.*?-\s*\1\b"
    ),
    # A half-space, or a flat shell found as the operand of a subtraction.
    "cut with a planar cutter": (
        r"(?s)SHELL_HALF_SPACE\s*\(|\b(\w+)\s*=\s*SHELL_(?:SCS_)?(?:RECTANGLE|TRIANGLE"
        r"|QUADRILATERAL|DISC)\s*\(.*?-\s*\1\b"
    ),
    # A transformation whose result is not the object it moves.
    "copy by TRANSLATE / ROTATE": (
        r"\b(\w+)\s*=\s*(?:TRANSLATE|ROTATE)\s*\(\s*object_name\s*=\s*(?!\1\b)\w+"
    ),
    "DELETE_GEOMETRY / DELETE_SHELL": r"\bDELETE_(?:GEOMETRY|SHELL)\s*\(",
    "PROPERTY / DEFINE_PROPERTY": r"\bDEFINE_PROPERTY\s*\(",
    # Both operators in one assignment, which says the cut applies to the
    # combination.  Matched from the `=` to the statement's semicolon so that a
    # `+` and a `-` in two neighbouring statements cannot pass for one.
    "combine and cut in one expression": r"=[^;=]*\+[^;=]*-[^;=]*;",
    # The same shape either way, and only the subtraction says which reading is
    # meant, so the box has to be found as the operand of one.
    "cut with a box": r"(?s)\b(\w+)\s*=\s*SHELL_(?:SCS_)?BOX\s*\(.*?-\s*\1\b",
    "ROTATE(clear = TRUE)": r"clear\s*=\s*TRUE",
    "SOLID_* (solid primitives)": r"\bSOLID_(?!CYLINDER_PARAMS\b|CONE_PARAMS\b)\w+\s*\(",
    "SOLID_RECTANGLE_POINTS / SOLID_CYLINDER_POINTS, lumped": (
        r"\bSOLID_(?:RECTANGLE|CYLINDER)_POINTS\s*\("
    ),
    "moved copy (A = TRANSLATE / ROTATE of B)": (
        r"(?m)^\s*(\w+)\s*=\s*(?:TRANSLATE|ROTATE)\s*\(\s*object_name\s*=\s*(?!\1\b)\w"
    ),
    "ROTATE / TRANSLATE in a configuration": r"(?:TRANSLATE|ROTATE)\s*\([^;]*configuration\s*=",
    "GEOMETRY vector": r"^\s*(?:GEOMETRY|SHELL)\s+\w+\s*\[",
    "ASSEMBLE, static": r'orientation\s*=\s*"NO_ORIENTATION"',
    "ASSEMBLE, kinematic": r'orientation\s*=\s*"ROTATE"',
    'meshType "regular" + nodes/ratio': r'meshType\d\s*=\s*"regular"',
    'meshType "positions" + meshPositions': r'meshType\d\s*=\s*"positions"',
    "nbase / ndelta": r"nbase\d\s*=",
    # A call that names no nbase at all, which is what leaves the numbering to
    # be assigned: matched from the constructor to the first closing bracket,
    # with the attribute absent all the way.
    "nbase absent or zero": r"(?s)=\s*SHELL_\w+\s*\((?:(?!nbase)[^)])*\)",
    "ndeltaY_X (per direction)": r"ndelta\d_\d\s*=",
    "face order within a surface": r"nodes1\s*=\s*[2-9]",
    "side1 / side2 Active|Inactive": r'side\d\s*=\s*"(Active|Inactive)"',
    "side1 / side2 Radiative|Conductive": r'side\d\s*=\s*"(Radiative|Conductive)"',
    "analysis_type Finite Element": r'analysis_type\s*=\s*"Finite Element"',
    "insulation1 / insulation2": r"insulation\d\s*=",
    # A variable given a value in its declaration and then given another one
    # later.  The back-reference is the whole of it: the same name, bound twice,
    # is what makes the second binding dynamic.
    "dynamic re-binding": r"(?sm)^(?:CONST\s+)?(?:REAL|INTEGER)\s+(\w+)\s*=.*?^\1\s*=",
    "opt1 / opt2": r"opt\d\s*=",
    "colour1 / colour2": r"colour\d\s*=",
    'composition "SINGLE" + thick': r"^\s*thick\s*=",
    'composition "DUAL" + thickY': r'composition\s*=\s*"DUAL"',
    "bulk / bulkY": r"bulk\d?\s*=",
    "label1 / label2": r"label\d\s*=",
    "criticality1 / criticality2": r"criticality\d\s*=",
    "model1 / model2 (sub-model)": r"model\d\s*=",
    "through_cond / conductance / emittance": r"(through_cond|conductance|emittance)\s*=",
    "BULK + triple": r"^\s*\w+\s*=\s*\[[\d.]+,\s*[\d.]+,\s*[\d.]+\];",
    "orthotropic bulk": r'type\s*=\s*"Orthotropic"',
    "OPTICAL + 8-value row": r"=\s*\[([\d.]+,\s*){7}[\d.]+\]",
    "[BOL] / [EOL] rows": r"\[(BOL|EOL)\]",
    # Anchored on the `;` so the array form below is not counted as this one.
    "POINT declaration": r"^POINT\s+\w+\s*;",
    "REAL / INTEGER / CONST": r"^(CONST\s+)?(REAL|INTEGER)\s+\w+",
    "array declaration": r"^(CONST\s+)?\w+\s+\w+\s*\[[^]]+\]\s*[;=]",
    # Anchored on a numeric subscript, which is what a model writes; a bare
    # name in the brackets is the property-environment selector, not an index.
    "array element assignment": r"^\w+\s*\[\s*\d+\s*\]\s*=",
    "array element read": r"=\s*\w+\s*\[[^]]+\]\s*[,;)]",
    "expressions and functions": r"=\s*(TAN|SQRT|SIN|COS)\s*\(",
    "dotted attribute assignment": r"^\w+\.\w+\s*=",
    "shape parameter edited after definition": (
        r"(?im)^\w+\.(?:point\d|[xyz]m(?:in|ax)|radius\w*|[hr]m(?:in|ax)|semi_ang|height)\s*="
    ),
    "REMOVE_FACE / RESTORE_FACES": r"REMOVE_FACE\s*\(",
    "IF / SWITCH": r"^\s*(IF|SWITCH)\s*\(",
    "FOR / WHILE / REPEAT": r"^\s*(FOR\s*\(|WHILE\s*\(|REPEAT\b)",
    "DELETE": r"^\s*DELETE\s+\w",
    "DELETE of one element or environment": r"^\s*DELETE\s+[^;]*\[",
    "attribute of an array element": r"^\s*\w+\s*\[[^]]*\]\s*\.\s*\w+\s*=",
    "user-defined procedure": r"\bBEGIN_PROCEDURE\b",
    "TOTAL_AREA_HEAT_LOAD / TEMPERATURE / ...": (
        r"\b(TOTAL_AREA_HEAT_LOAD|TOTAL_VOLUME_HEAT_LOAD|HEAT_LOAD_PER_\w+|TEMPERATURE"
        r"|INITIAL_TEMPERATURE)\s*\("
    ),
}


def _coverage(fixtures: Path) -> dict[str, str]:
    """Which model under *fixtures* exercises each construct.

    Every ``.erg`` there is read, in a fixed order so the answer does not depend
    on the filesystem.  Nothing here names a model: one that gains a construct
    gains the row by being read, and one that is added, renamed or folded into
    another needs no edit here at all.
    """
    found: dict[str, str] = {}
    for path in sorted(fixtures.rglob("*.erg")):
        text = path.read_text(encoding="utf-8")
        for construct in _INVENTORY:
            if construct in found:
                continue
            pattern = _PATTERNS.get(construct, rf"\b{re.escape(construct)}\s*\(")
            if re.search(pattern, text, re.MULTILINE):
                # The column names the model, not where it is filed.
                found[construct] = path.name
    return found


def rows(fixtures: Path | None = None) -> list[Row]:
    """The inventory, with each construct's disposition taken from the reader.

    Pass *fixtures* -- a directory holding ``.erg`` models -- to fill the
    ``fixture`` column by reading whatever is in it; without it that column is
    empty, and nothing else changes.
    """
    covered = _coverage(fixtures) if fixtures is not None else {}
    out = []
    for construct, entry in _INVENTORY.items():
        status, note = _status_of(construct, entry)
        out.append(
            Row(
                construct=construct,
                kind=entry.kind,
                fixture=covered.get(construct, ""),
                pycanha_status=status,
                note=note,
            )
        )
    return out


def to_csv(table: Iterable[Row], columns: Sequence[str] = COLUMNS) -> str:
    """Render the inventory as CSV, which is what the documentation renders."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in table:
        full = row.as_dict()
        writer.writerow({column: full[column] for column in columns})
    return buffer.getvalue()
