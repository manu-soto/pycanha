"""What the ``.d`` reader does with every construct of an ESATAN analysis file.

This is the inventory behind the analysis-file coverage table in the
documentation, which is regenerated from here on every docs build.

The statuses are written by hand, so they are checked rather than trusted:
:mod:`tests.io.esatan.test_deck_coverage_table` reads a small deck for every
row and fails when the reader and the row disagree -- a construct called
supported that draws a warning, one called dropped that is skipped without the
diagnostic the row names, one called unsupported that does not stop the read.
A change in the reader therefore changes its row, or the suite goes red.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

__all__ = ["COLUMNS", "OTHER_CODES", "STATUSES", "Row", "codes", "rows", "to_csv"]

COLUMNS = ("construct", "block", "pycanha_status", "code", "note")

#: What the reader does with a construct.
#:
#: ``supported``   -- read with the meaning it has in ESATAN-TMS
#: ``lossy``       -- read, but part of it is dropped, and a diagnostic says so
#: ``dropped``     -- skipped with a diagnostic; the model loads without it
#: ``unsupported`` -- refused: the read stops with an error
#: ``ignored``     -- skipped, or read with another meaning, without a diagnostic
STATUSES = ("supported", "lossy", "dropped", "unsupported", "ignored")


@dataclass(frozen=True)
class Row:
    """One construct's disposition, and the diagnostic code that reports it."""

    construct: str
    block: str
    pycanha_status: str
    code: str = ""
    note: str = ""

    def as_dict(self) -> dict[str, str]:
        return {column: getattr(self, column) for column in COLUMNS}


_ROWS: tuple[Row, ...] = (
    # -- model header and file structure
    Row("$MODEL name", "header", "supported", note="names the thermal model"),
    Row(
        "$MODEL ..., TEMP = unit",
        "header",
        "supported",
        note="the unit of the literal temperatures of $NODES; an expression is not converted",
    ),
    Row(
        "$MODEL ..., ACDFILE",
        "header",
        "supported",
        "DECK_ACD_READ",
        "static radiative conductors (parallel to the deck's) and fluxes (replacing the deck's)",
    ),
    Row(
        "analysis case definition file with time-dependent data, deferred arrays, submodels",
        "header",
        "dropped",
        "DECK_ACD_NOT_READ",
        "or another layout: nothing of the file is used",
    ),
    Row(
        "ACDFILE without the file",
        "header",
        "lossy",
        "DECK_ACD_MISSING",
        "a warning; ESATAN-TMS reads it as a file without data",
    ),
    Row(
        "submodels, $MODEL ... $ENDMODEL inside a model",
        "header",
        "supported",
        "DECK_SUBMODELS_JOINED",
        "joined into one model: a submodel's names become PATH__NAME, its node numbers are kept "
        "or moved up (submodel_numbers; reader.submodel_nodes)",
    ),
    Row(
        "submodel after the blocks of the model that holds it",
        "header",
        "unsupported",
        note="ESATAN-TMS refuses it too",
    ),
    Row(
        "$MODEL ..., TEMP = unit of a submodel",
        "header",
        "supported",
        note="the submodel's literal temperatures of $NODES, in its own unit",
    ),
    Row("$REPEAT of a submodel of the file", "header", "supported", note="a copy of that submodel"),
    Row(
        "$ELEMENT / $EXTERNAL / $VIRTUAL, or $REPEAT in the main model",
        "header",
        "unsupported",
        note="a model copied from outside the file",
    ),
    Row(
        "name of another model without its concatenation",
        "any",
        "dropped",
        "DECK_SUBMODEL_NAME",
        "ESATAN-TMS refuses it: a submodel sees only its own names and its submodels'",
    ),
    Row(
        "$CONTROL constants of a submodel",
        "$CONSTANTS",
        "dropped",
        "DECK_SUBMODEL_CONTROL",
        "the main model's hold for the whole model",
    ),
    Row(
        "$EXECUTION or $OUTPUTS of a submodel",
        "operations",
        "supported",
        "DECK_SUBMODEL_BLOCK_IGNORED",
        "ignored, as ESATAN-TMS ignores them",
    ),
    Row("$INCLUDE", "any", "supported", note="commented-out includes are not opened"),
    Row("title block", "header", "supported", note="the lines after $MODEL, on reader.title"),
    Row(
        "$ENDMODEL naming another model",
        "header",
        "dropped",
        "DECK_ENDMODEL_NAME",
        "a warning, as in ESATAN-TMS",
    ),
    Row(
        "line longer than 255 characters",
        "any",
        "lossy",
        "DECK_LONG_LINE",
        "read whole; ESATAN-TMS reads 255 characters",
    ),
    Row(
        "character string continued with //",
        "data blocks",
        "lossy",
        "DECK_STRING_CONTINUATION",
        "read as written, not joined",
    ),
    Row(
        "C = value or * continuation in column 1 of a data block",
        "data blocks",
        "supported",
        note="data, as in ESATAN-TMS, not a Fortran comment line",
    ),
    Row(
        "Fortran comment line (C or ! in column 1) in a data block",
        "data blocks",
        "dropped",
        "DECK_COLUMN1_COMMENT",
        "only # starts a comment there in ESATAN-TMS; the line is skipped",
    ),
    Row(
        "one-line FUNCTION in a data block",
        "data blocks",
        "dropped",
        "DECK_FUNCTION_NOT_READ",
        "an expression that calls it gets no formula",
    ),
    Row(
        "unknown $keyword",
        "any",
        "dropped",
        "DECK_UNKNOWN_KEYWORD",
        "its text is skipped, not read into another block",
    ),
    Row(
        "$FLUID, $USER_... keywords",
        "any",
        "dropped",
        "DECK_FOREIGN_KEYWORD",
        "keywords of fluid-property and global files",
    ),
    Row(
        "$PARAMETERS",
        "any",
        "dropped",
        "DECK_OBSOLETE_BLOCK",
        "an obsolete block, skipped with a warning as ESATAN-TMS does",
    ),
    Row(
        "$CONDUCTORS or $ALIAS before $NODES",
        "any",
        "lossy",
        "DECK_BLOCK_ORDER",
        "ESATAN-TMS refuses the order; both blocks are read",
    ),
    Row(
        "repeated operations block",
        "operations",
        "supported",
        "DECK_OPERATIONS_JOINED",
        "joined in order (an info record)",
    ),
    # -- $LOCALS and $CONSTANTS
    Row(
        "$LOCALS",
        "$LOCALS",
        "supported",
        note="computed in order with Fortran's typing; a reference is replaced by the value",
    ),
    Row(
        "local constant that cannot be computed",
        "$LOCALS",
        "dropped",
        "DECK_LOCAL_NOT_READ",
        "e.g. one that reads a local defined after it; its references are left as names. "
        "So is text that is no definition",
    ),
    Row(
        "$REAL / $INTEGER / $CHARACTER constants",
        "$CONSTANTS",
        "supported",
        note="stored as parameters; an expression is folded to its value",
    ),
    Row(
        "$CONTROL constants",
        "$CONSTANTS",
        "dropped",
        "DECK_CONTROL_NOT_APPLIED",
        "those without a counterpart in pycanha (ARITH, DTMIN, HEADER...): stored, a warning",
    ),
    Row(
        "solver control constants: RELXCA, NLOOP, TIMEO, TIMEND, DTIMEI, OUTINT",
        "$CONSTANTS",
        "supported",
        "DECK_SOLVER_SETTINGS",
        "on reader.solver_settings for the caller to apply (an info record)",
    ),
    Row(
        "METHOD of a transient (in $CONTROL, or set to a number in $EXECUTION)",
        "$CONSTANTS, $EXECUTION",
        "supported",
        "DECK_FORMULA_ITERATIONS",
        "solver_settings.formula_iterations: 0 with METHOD = 2, otherwise 2, the default "
        "METHOD's refresh of the temperature-dependent data in ESATAN-TMS's iteration; "
        "ESATANReader(tm, solver='esatan') puts the Crank-Nicolson on that iteration with it "
        "(an info record)",
    ),
    Row(
        "repeated $CONSTANTS or $ARRAYS block",
        "$CONSTANTS, $ARRAYS",
        "supported",
        note="every block is read, in order, from its own start",
    ),
    Row(
        "repeated $LOCALS, $NODES, $ALIAS, $CONDUCTORS or $EVENTS block",
        "any",
        "dropped",
        "DECK_REPEATED_BLOCK",
        "ESATAN-TMS refuses it; the last one is read, the others dropped",
    ),
    Row(
        "node defined twice",
        "$NODES",
        "lossy",
        "DECK_REPEATED_NODE",
        "ESATAN-TMS refuses it; the first definition is kept",
    ),
    Row(
        "node without a temperature",
        "$NODES",
        "lossy",
        "DECK_NODE_WITHOUT_TEMPERATURE",
        "ESATAN-TMS refuses it; the node is kept, at 0 K",
    ),
    Row(
        "conductor to a node that is not defined",
        "$CONDUCTORS",
        "lossy",
        "DECK_CONDUCTOR_UNKNOWN_NODE",
        "ESATAN-TMS refuses it; the conductor is dropped",
    ),
    Row(
        "constant defined twice",
        "$CONSTANTS",
        "lossy",
        "DECK_REPEATED_CONSTANT",
        "the first value is kept (not checked against ESATAN-TMS)",
    ),
    Row(
        "$ALIAS",
        "$ALIAS",
        "supported",
        note="names for node numbers in conductor pairs and entity references, T:name",
    ),
    # -- data-block arithmetic
    Row(
        "arithmetic of literals, 1 / 2 * 10.0",
        "data blocks",
        "supported",
        note="real arithmetic, as ESATAN-TMS's preprocessor folds it (5.0)",
    ),
    Row(
        "integer division of literals beside a name, K + 1 / 2",
        "data blocks",
        "supported",
        "DECK_LITERAL_INTEGER_DIVISION",
        "read as compiled Fortran (K + 0) in every block; not settled by an ESATAN-TMS run "
        "(an info record)",
    ),
    Row(
        "INTEGER constant in an expression, NI / 2 * 1.0",
        "$CONSTANTS, $NODES, $CONDUCTORS",
        "supported",
        "DECK_INTEGER_FOLDED",
        "Fortran's integer division (2.0); folded into the expression at reading (an info record)",
    ),
    Row(
        "TABS or STEFAN in an expression",
        "$CONSTANTS, $NODES, $CONDUCTORS",
        "supported",
        note="ESATAN-TMS's defaults unless $CONTROL sets them",
    ),
    # -- $NODES
    Row("D and B nodes", "$NODES", "supported", note="entities by name or by position"),
    Row("node label", "$NODES", "supported", note="on reader.node_labels"),
    Row(
        "node temperature T",
        "$NODES",
        "supported",
        note="stored in kelvin: the written value plus TABS (273.15 by default)",
    ),
    Row(
        "temperature expression of a D node",
        "$NODES",
        "supported",
        note="an initial value, computed once, as ESATAN-TMS does; a B node's is a formula",
    ),
    Row(
        "TABS assigned in an operations block",
        "operations",
        "supported",
        note="the scale of the deck's temperatures; set twice, or not to a number, the file is "
        "refused until temperature_units says which",
    ),
    Row(
        "unit designator on a literal, 72.5[K]",
        "data blocks",
        "supported",
        note="converted to degrees Celsius, a sign before it included (-40.0[F] is -40 C)",
    ),
    Row(
        "unit designator in a model whose $CONTROL resets TABS",
        "data blocks",
        "lossy",
        "DECK_DESIGNATOR_WITH_TABS",
        "converted to degrees Celsius all the same, as ESATAN-TMS does (300.0[K] is 26.85 K "
        "with TABS = 0)",
    ),
    Row(
        "TABS reset after a unit designator",
        "$CONSTANTS",
        "lossy",
        "DECK_TABS_AFTER_DESIGNATOR",
        "ESATAN-TMS refuses the file; the designated values are read in degrees Celsius",
    ),
    Row(
        "QAI / QEI / QSI",
        "$NODES",
        "dropped",
        "DECK_INCIDENT_FLUX",
        "incident fluxes: not used by the heat balance (a warning)",
    ),
    Row("unknown node entity", "$NODES", "dropped", "DECK_UNKNOWN_ENTITY"),
    Row(
        "inactive X nodes",
        "$NODES",
        "supported",
        "DECK_INACTIVE_NODE",
        "kept aside with their conductors, outside the network, as out of ESATAN's solution",
    ),
    Row(
        "fluid nodes F, J, K, R, H",
        "$NODES",
        "dropped",
        "DECK_FLUID_NODE",
        "with the conductors that reach them",
    ),
    Row(
        "supernode (= SUB:n + ...)",
        "$NODES",
        "supported",
        note="its constituents leave the model; their conductors are the supernode's",
    ),
    Row(
        "supernode of a submodel the file does not define",
        "$NODES",
        "dropped",
        "DECK_SUBMODEL_REFERENCE",
    ),
    Row("FOR ... DO loop", "$NODES, $CONDUCTORS", "dropped", "DECK_NODE_NOT_READ"),
    Row(
        "undefined value U",
        "$NODES",
        "dropped",
        "DECK_UNDEFINED_VALUE",
        "the entity keeps its default (a warning; an info record for A, ALP, EPS, FX, FY, FZ)",
    ),
    Row(
        "expression of constants and node entities",
        "$NODES, $CONDUCTORS",
        "supported",
        note="a formula of the core; A, ALP, EPS, FX, FY, FZ enter by value",
    ),
    Row(
        "INTRP1, NODFN1, CNDFN1, INTRP2 of order 1",
        "$NODES, $CONDUCTORS",
        "supported",
        "",
        "calls of linear tables of the model, the end value outside the data; INTRP2 on a "
        "full grid as a sum of products of tables of one variable",
    ),
    Row(
        "NODFNC and CNDFNC of type 1, CNDFNC of type 3 and CNDFN3",
        "$NODES, $CONDUCTORS",
        "supported",
        "",
        "the interpolation at the node's temperature or the conductor's mean one, or the mean "
        "of the table between the conductor's two temperatures (other types: dropped)",
    ),
    Row(
        "a REAL or INTEGER value passed to an interpolation function (20.0, not 20.0D0)",
        "$NODES, $CONDUCTORS",
        "dropped",
        "DECK_UNSUPPORTED_ARGUMENT",
        "ESATAN-TMS reads it as a double precision number; no formula is attached "
        "(argument_mismatch='convert' converts it, with a warning)",
    ),
    Row(
        "Fortran's functions of real numbers (SQRT, EXP, LOG, SIN, MAX, MIN, ABS, MOD...), TIMEM",
        "$NODES, $CONDUCTORS",
        "supported",
        "",
        "in the formula of the core, TIMEM as the model's time; in $CONSTANTS and in the "
        "temperature of a D node a function is computed when the file is read",
    ),
    Row(
        "interpolation of another order, INT, NINT and SIGN of a real, TIMEN, TIMEO, DTIMEU",
        "$NODES, $CONDUCTORS",
        "dropped",
        "DECK_FORMULA_NOT_BUILT",
        "no formula is attached; the entity keeps its other value",
    ),
    # -- $CONDUCTORS
    Row("GL, GR", "$CONDUCTORS", "supported"),
    Row(
        "STEFAN other than pycanha's constant, the default included",
        "$CONSTANTS",
        "supported",
        "DECK_STEFAN",
        "the network's Stefan-Boltzmann constant (an info record; a warning when an operations "
        "block assigns another, which is not applied)",
    ),
    Row(
        "parallel conductors",
        "$CONDUCTORS",
        "supported",
        "DECK_PARALLEL_CONDUCTORS",
        "added into one coupling (an info record)",
    ),
    Row(
        "GF (one-way fluidic)",
        "$CONDUCTORS",
        "supported",
        "",
        "a one-way coupling from the first node to the second",
    ),
    Row(
        "GV (view factor), VFAC called",
        "$CONDUCTORS",
        "supported",
        "DECK_GV_VFAC",
        "radiative conductors with the reflections, from the nodes' A and EPS, as VFAC does",
    ),
    Row(
        "GV to a node that is not active, or between nodes without area",
        "$CONDUCTORS",
        "dropped",
        "DECK_GV_CONDUCTOR",
    ),
    Row(
        "GV (view factor), no VFAC call",
        "$CONDUCTORS",
        "supported",
        "DECK_GV_NO_VFAC",
        "carries no heat, as in ESATAN-TMS (an info record)",
    ),
    Row(
        "M, GP (fluid loop)",
        "$CONDUCTORS",
        "dropped",
        "DECK_FLUID_CONDUCTOR",
        "fluid networks are not supported",
    ),
    Row("unrecognised conductor definition", "$CONDUCTORS", "dropped", "DECK_CONDUCTOR_NOT_READ"),
    Row(
        "conductor to a submodel node, GL(SUB:n, m)",
        "$CONDUCTORS",
        "supported",
        note="also GR, GF; a partial concatenation names the one submodel that fits",
    ),
    Row(
        "conductor to a submodel the file does not define",
        "$CONDUCTORS",
        "dropped",
        "DECK_CONDUCTOR_NOT_READ",
    ),
    Row(
        "GV between submodels",
        "$CONDUCTORS",
        "dropped",
        "DECK_SUBMODEL_GV",
        "ESATAN-TMS refuses it too",
    ),
    Row(
        "conductor between two constituents of one supernode",
        "$CONDUCTORS",
        "supported",
        "DECK_SUPERNODE_INTERNAL",
        "dropped, as ESATAN-TMS drops it",
    ),
    Row(
        "constituent of a supernode named above the model that defines the supernode",
        "$CONDUCTORS",
        "dropped",
        "DECK_SUPERNODE_CONSTITUENT",
        "ESATAN-TMS refuses it too",
    ),
    # -- $ARRAYS
    Row(
        "two-dimensional real array",
        "$ARRAYS",
        "supported",
        note="also registered as a lookup table",
    ),
    Row(
        "one-dimensional array",
        "$ARRAYS",
        "supported",
        note="as any array of any rank: a numpy array on reader.arrays",
    ),
    Row("character array", "$ARRAYS", "supported", note="also INTEGER arrays"),
    Row(
        "/SIZE = n/",
        "$ARRAYS",
        "supported",
        note="the array holds the most of its dimensions, SIZE and values",
    ),
    Row(
        "more values than the dimensions, KV(2) = 1.0, 2.0, 3.0",
        "$ARRAYS",
        "supported",
        note="all kept, as ESATAN-TMS reserves room for them",
    ),
    Row(
        "array definition that cannot be read",
        "$ARRAYS",
        "dropped",
        "DECK_ARRAY_NOT_READ",
        "a value that is not a number, an INTEGER array given a real",
    ),
    Row(
        "unit designators on an array, (2, n)[K, .]",
        "$ARRAYS",
        "supported",
        note="the x or y values converted to degrees Celsius; in kelvin in the lookup table",
    ),
    Row(
        "$TABLE of one or two variables",
        "$ARRAYS",
        "supported",
        note="on reader.tables as points; only interpolation routines use it",
    ),
    Row(
        "$TABLE of three variables, or with a row that does not match its list",
        "$ARRAYS",
        "dropped",
        "DECK_ARRAY_NOT_READ",
    ),
    Row(
        "/DEFERRED/ array",
        "$ARRAYS",
        "dropped",
        "DECK_ARRAY_DEFERRED",
        "its values are in the analysis case definition file",
    ),
    Row(
        "array element in an expression, KVEC(2)",
        "$CONSTANTS, $NODES, $CONDUCTORS",
        "supported",
        note=(
            "by value, the array as written; an INTEGER array's element divides as an "
            "integer (IARR(3) / 2 * 1.0 is 2.0)"
        ),
    ),
    Row(
        "array element out of bounds or undefined",
        "$NODES, $CONDUCTORS",
        "dropped",
        "DECK_ARRAY_ELEMENT",
        "left as written, so the expression gets no formula",
    ),
    # -- operations blocks
    Row("$EVENTS", "$EVENTS", "dropped", "DECK_BLOCK_NOT_APPLIED", "stored as text"),
    Row(
        "$INITIAL",
        "$INITIAL",
        "dropped",
        "DECK_OPERATIONS_NOT_APPLIED",
        "translated to a Python sketch, not applied; apply_initial=True applies it",
    ),
    Row(
        "straight-line $INITIAL, apply_initial=True",
        "$INITIAL",
        "supported",
        "DECK_INITIAL_APPLIED",
        "as ESATAN-TMS: a data-block expression wins over it, GL(1, 2) is the first conductor",
    ),
    Row(
        "$INITIAL with control flow or calls, apply_initial=True",
        "$INITIAL",
        "dropped",
        "DECK_INITIAL_NOT_APPLIED",
        "nothing of the block is applied",
    ),
    Row(
        "$EXECUTION, $VARIABLES1, $VARIABLES2, $SUBROUTINES",
        "operations",
        "dropped",
        "DECK_OPERATIONS_NOT_APPLIED",
        "translated to a Python sketch, not applied",
    ),
    Row("$OUTPUTS", "$OUTPUTS", "dropped", "DECK_BLOCK_NOT_APPLIED", "stored as text"),
)


#: The other codes the reader reports, which have no construct of their own
#: in the table: what each says.
OTHER_CODES: dict[str, str] = {
    "DECK_ACD_REPLACES": "a flux formula of $NODES replaced by the analysis case definition file",
    "DECK_ACD_UNKNOWN_NODE": "a conductor or flux of that file to a node the deck lacks",
    "DECK_ALIAS_NOT_READ": "an $ALIAS definition that is not 'name = D|F n'",
    "DECK_CONDUCTOR_TYPE_FILTER": "a conductor kind the caller left out with conductor_type",
    "DECK_CONSTANT_NAME_IN_USE": "a constant whose name differs only in case from another's, or "
    "is the model's own time",
    "DECK_CONSTANT_NOT_COMPUTED": "a constant whose expression has no value once $INITIAL has "
    "changed what it reads",
    "DECK_CONSTANT_NOT_READ": "a constant whose expression cannot be computed, or text of "
    "$CONSTANTS that is no definition",
    "DECK_CONSTANT_TRUNCATED": "a constant without a type that ESATAN-TMS makes INTEGER, whose "
    "value is not whole",
    "DECK_COUPLINGS_REJECTED": "couplings the model refuses (a node coupled to itself, a "
    "negative or non-finite value)",
    "DECK_DESIGNATOR_NOT_READ": "a unit designator that cannot be converted",
    "DECK_EMPTY_VALUE": "an empty position in a node definition",
    "DECK_EXECUTION_OPTION": "options on the $EXECUTION line",
    "DECK_FORMULAS_NOT_APPLIED": "the formulas could not be evaluated after the read",
    "DECK_INACTIVE_CONDUCTOR": "a conductor kept aside with its inactive node",
    "DECK_INACTIVE_FORMULA": "an expression of an inactive node's entity, not evaluated",
    "DECK_INITIAL_OVERWRITTEN": "a $INITIAL assignment that the entity's expression overrides",
    "DECK_ARGUMENT_CONVERTED": "a value of another type passed to an interpolation function, "
    "converted to double precision (argument_mismatch='convert')",
    "DECK_INTERPOLATION_ORDER": "an interpolation order out of range, taken as the nearest valid "
    "one",
    "DECK_LOCAL_TYPE_MISMATCH": "a local constant given a value of another type",
    "DECK_LOOKUP_TABLE": "an array that could not be registered as a lookup table",
    "DECK_MODEL_OPTION": "a $MODEL option the reader does not apply",
    "DECK_RESERVED_NAME": "a constant, a local one or an array called as a function of Fortran 77",
    "DECK_SUBMODEL_NODES_PLACED": "the nodes of the submodels placed in pycanha-core submodels",
    "DECK_SUBMODEL_NODE": "a reference to a node that the model it names does not have",
    "DECK_SUBMODEL_UNKNOWN": "a concatenated name that names no submodel, or more than one",
    "DECK_SUPERNODE_NOT_READ": "a supernode of fluid nodes, or a constituent of two supernodes",
    "DECK_POSITIONAL_AFTER_NAMED": "a value by position after an entity given by name",
    "DECK_TABS": "a TABS other than 273.15",
    "DECK_TABS_NOT_APPLIED": "a TABS of the deck that is not the scale temperature_units gives",
    "DECK_TEMP_OPTION_EXPRESSION": "TEMP = unit beside a temperature given by an expression",
    "DECK_TEMP_UNIT": "TEMP = names no temperature unit",
}


def codes() -> set[str]:
    """Every code the table and :data:`OTHER_CODES` describe."""
    return {row.code for row in _ROWS if row.code} | set(OTHER_CODES)


def rows() -> list[Row]:
    """Every construct, in the order the table presents them."""
    return list(_ROWS)


def to_csv(table: Iterable[Row], columns: Sequence[str] = COLUMNS) -> str:
    """Render the inventory as CSV, which is what the documentation renders."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in table:
        full = row.as_dict()
        writer.writerow({column: full[column] for column in columns})
    return buffer.getvalue()
