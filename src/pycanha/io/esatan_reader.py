"""ESATAN readers: ``.tmd`` (HDF5 results) and ``.d`` (analysis source)."""

# pyright: reportMissingTypeStubs=false

from __future__ import annotations

import contextlib
import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import h5py
import numpy as np
import pycanha_core as pcc

from pycanha import log
from pycanha.io.esatan import arrays as deck_arrays
from pycanha.io.esatan import control, fortran, functions, initial, interpolation, submodels
from pycanha.io.esatan.acd import AcdData, AcdError, acd_path, read_acd
from pycanha.io.esatan.attributes import ESATAN_NODE_ATTRS, FORMULA_ENTITY_ATTRS
from pycanha.io.esatan.codegen import emit_script
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan.expressions import SafeEvalError, safe_arithmetic
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.preprocessor import (
    STRING_RE,
    esatan_float,
    expand_includes,
    map_outside_strings,
    sanitise_d_notation,
    strip_data_comments,
)
from pycanha.io.esatan.statement_translator import code_lines, count_statements, translate_block
from pycanha.io.esatan.units import UNITS, convert_designators, has_designators, to_celsius
from pycanha.tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    from pycanha.io.diagnostics import Diagnostic
    from pycanha.io.esatan.submodels import Flattened
    from pycanha.thermalmodel import ThermalModel

_ANALYSIS_GROUP: Final[str] = "AnalysisSet1"
_DATA_GROUP: Final[str] = "DataGroup1"
_NODE_ATTRIBUTE_INDICES: Final[dict[str, int]] = {
    "T": 0,
    "C": 1,
    "qa": 2,
    "qe": 3,
    "qi": 4,
    "qr": 5,
    "qs": 6,
    "a": 7,
    "aph": 8,
    "eps": 9,
    "fx": 13,
    "fy": 14,
    "fz": 15,
}
# Node attribute of each column name of thermalNodesRealAttributes.
_TMD_COLUMN_ATTRIBUTES: Final[dict[str, str]] = {
    "Temperature": "T",
    "Capacitance": "C",
    "Total_Albedo_Heat_Source": "qa",
    "Total_Earth_Heat_Source": "qe",
    "Total_Internal_Heat_Source": "qi",
    "Total_Rest_Heat_Source": "qr",
    "Total_Solar_Heat_Source": "qs",
    "Area": "a",
    "Solar_Absorptivity": "aph",
    "Infra-Red_Emissivity": "eps",
    "X_Coordinate": "fx",
    "Y_Coordinate": "fy",
    "Z_Coordinate": "fz",
}


def _tmd_node_columns(analysis_group: Any) -> dict[str, int]:
    """Node attribute -> column of ``thermalNodesRealData``.

    DMPTMD can dump a subset of the node entities (``'NODES(T, QI)'``); the
    columns present are named in ``thermalNodesRealAttributes``. A file
    without that dataset is read with the layout of a full dump.
    """
    if "thermalNodesRealAttributes" not in analysis_group:
        return dict(_NODE_ATTRIBUTE_INDICES)
    names = np.asarray(analysis_group["thermalNodesRealAttributes"]).astype("U")
    return {
        _TMD_COLUMN_ATTRIBUTES[name.strip()]: column
        for column, name in enumerate(names)
        if name.strip() in _TMD_COLUMN_ATTRIBUTES
    }


def _tmd_submodels(analysis_group: Any) -> tuple[list[str], np.ndarray]:
    """The submodels of a file's nodes: their names, and the one of each node by its place there.

    The main model is the first, ``"root"``. A submodel has the name the reader of ``.d`` files
    gives it: the names down to it in lower case, joined by ``__``. Numbers that are all
    different name the nodes on their own, and every node is then of the main model.
    """
    table = np.asarray(analysis_group["thermalNodes"])
    names = ["root"]
    if np.unique(table[:, 0]).size == len(table) or "models" not in analysis_group:
        return names, np.zeros(len(table), dtype=np.int64)
    for model in np.asarray(analysis_group["models"])[1:]:
        above = int(model["parentId"]) - 1
        name = bytes(model["modelName"]).decode().strip().lower()
        name = f"{names[above]}__{name}" if above > 0 else name
        if name == names[0]:
            msg = "a submodel of the file has the name of the model itself, ROOT"
            raise ValueError(msg)
        names.append(name)
    return names, table[:, 1].astype(np.int64) - 1


_BLOCK_KEYWORDS: Final[tuple[str, ...]] = (
    "$LOCALS",
    "$NODES",
    "$ALIAS",
    "$CONDUCTORS",
    "$CONSTANTS",
    "$ARRAYS",
    "$EVENTS",
    "$SUBROUTINES",
    "$INITIAL",
    "$EXECUTION",
    "$VARIABLES1",
    "$VARIABLES2",
    "$OUTPUTS",
)

_DATA_BLOCKS: Final[frozenset[str]] = frozenset(
    {"$LOCALS", "$NODES", "$ALIAS", "$CONDUCTORS", "$CONSTANTS", "$ARRAYS"}
)
# Blocks a model may hold several of: $CONSTANTS and $ARRAYS (ESATAN User
# Manual, data format rules), each read from its own start, and the
# operations blocks, joined in order.
_REPEATABLE_BLOCKS: Final[frozenset[str]] = frozenset(
    {
        "$CONSTANTS",
        "$ARRAYS",
        "$SUBROUTINES",
        "$INITIAL",
        "$EXECUTION",
        "$VARIABLES1",
        "$VARIABLES2",
        "$OUTPUTS",
    }
)
# Keywords that open a section inside a block rather than a block.
_SECTION_KEYWORDS: Final[frozenset[str]] = frozenset(
    {"$REAL", "$INTEGER", "$CHARACTER", "$TABLE", "$CONTROL", "$TIMESTEP", "$OUTPUT"}
)
# An alias definition: ``name = D|F n``.
_ALIAS_DEF_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*([DF])\s*(\d+)\s*$")
# A conductor's node pair, in a definition or a reference.
_CONDUCTOR_PAIR_RE = re.compile(
    r"\b(GL|GR|GF|GV|GP|M)(\s*\(\s*)([A-Za-z0-9_]+)(\s*,\s*)([A-Za-z0-9_]+)(\s*[,)])"
)
# A node entity referenced through an alias: ``T:probe``.
_ALIAS_ENTITY_RE = re.compile(r"\b([A-Z]{1,3})\s*:\s*([A-Za-z][A-Za-z0-9_]*)\b")
# The node entities an alias may stand in for.
_ALIAS_ENTITIES: Final[frozenset[str]] = frozenset({*ESATAN_NODE_ATTRS, "QAI", "QEI", "QSI"})
# An obsolete block ESATAN-TMS still accepts with a warning.
_OBSOLETE_BLOCKS: Final[frozenset[str]] = frozenset({"$PARAMETERS"})
# Keywords of the other inputs of ESATAN-TMS: global and fluid-property files.
_FOREIGN_KEYWORDS: Final[frozenset[str]] = frozenset(
    {"$USER_LIBRARY", "$USER_NODE_ENTITIES", "$USER_ELEMENTS", "$FLUID", "$END_FLUID"}
)
# A line whose first non-blank character is '$' holds a keyword.
_ANY_KEYWORD_RE = re.compile(r"^[ \t]*(\$[A-Za-z][A-Za-z0-9_]*)", re.MULTILINE)
# Options on the $EXECUTION line (``$EXECUTION, DYSTOR = 5000``).
_LINE_OPTIONS_RE = re.compile(r"\A[ \t]*,([^\n]*)")
_OPERATIONS_BLOCKS: Final[tuple[str, ...]] = (
    "$EVENTS",
    "$SUBROUTINES",
    "$INITIAL",
    "$EXECUTION",
    "$VARIABLES1",
    "$VARIABLES2",
    "$OUTPUTS",
)

_MODEL_RE = re.compile(r"\$MODEL\s+([A-Za-z_][A-Za-z0-9_]*)([^\n]*)")
_ENDMODEL_RE = re.compile(r"\$ENDMODEL\b[^\n]*")
# The name an $ENDMODEL line gives (in text with its comments removed).
_ENDMODEL_NAME_RE = re.compile(r"\$ENDMODEL[ \t]+([A-Za-z_][A-Za-z0-9_]*)")
# The width of an input line ESATAN-TMS reads.
_LINE_WIDTH: Final[int] = 255
# A one-line function definition of a data block: [type*]FUNCTION*name(args) = ...;
_FUNCTION_DEF_RE = re.compile(
    r"(?:\b[A-Z][A-Z ]*(?:\*\s*\d+\s*)?\*\s*)?\bFUNCTION\s*\*\s*[A-Za-z]\w*[^=;]*=[^;]*;",
    re.IGNORECASE,
)
# A character string continued on the next line with '//'.
_STRING_CONTINUATION_RE = re.compile(r"//[ \t]*$|^[ \t]*//", re.MULTILINE)
# Keywords that make a model a copy of another one (a template, a preprocessed
# model file, an earlier submodel or a virtual model) instead of defining it.
_IMPLICIT_MODEL_RE = re.compile(
    r"^\s*\$(ELEMENT|EXTERNAL|REPEAT|VIRTUAL)\b", re.MULTILINE | re.IGNORECASE
)
_TYPE_HEADER_RE = re.compile(
    r"^\s*\$(REAL|INTEGER|CHARACTER|TABLE|CONTROL)\b", re.MULTILINE | re.IGNORECASE
)
# A value that replaces a reference without parentheses: an unsigned number,
# a name or a character string.
_PLAIN_VALUE_RE = re.compile(
    r"(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*|'(?:[^']|'')*'"
)
# A $CONSTANTS or $LOCALS definition, with its optional own type
# (``CHARACTER*NAME = 'x';``); a ';' inside a character string is kept.
_CONSTANT_DEF_RE = re.compile(
    r"(?:\b(REAL|INTEGER|CHARACTER)\s*\*\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"
    r"((?:'(?:[^']|'')*'|[^;'])+?)\s*;",
    re.DOTALL | re.IGNORECASE,
)
# A doubled quote inside the label is one quote: 'O''NEIL'.
_NODE_HEAD_RE = re.compile(r"\b([DBX])\s*(\d+)\s*(?:=\s*'((?:[^']|'')*)'\s*)?", re.IGNORECASE)
# The order of the node entities given by position (ESATAN User Manual, $NODES).
_POSITIONAL_NODE_ATTRS: Final[tuple[str, ...]] = (
    "T",
    "C",
    "QA",
    "QE",
    "QI",
    "QS",
    "QR",
    "A",
    "ALP",
    "EPS",
    "QAI",
    "QEI",
    "QSI",
    "FX",
    "FY",
    "FZ",
)
_GL_RE = re.compile(r"\bGL\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(.+)", re.DOTALL)
_GR_RE = re.compile(r"\bGR\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(.+)", re.DOTALL)
# The tokens that decide the Fortran type of a value as written: a number (its
# exponent letter, if any), a name (and whether a call follows it).
_KIND_TOKEN_RE = re.compile(
    r"(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?P<exponent>[EeDd][-+]?\d+)?)"
    r"|(?P<name>[A-Za-z_]\w*)(?P<call>\s*\()?"
)
# A numeric literal as written, not part of a name or of a longer number, nor
# followed by a D exponent or a unit designator.
_REAL_LITERAL_RE = re.compile(r"(?<![\w.])(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?(?![\w.]|\s*\[)")
# A name in an expression (an exponent letter follows a digit, so is no name).
_NAME_TOKEN_RE = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
# A node number as a definition's head (D12, B3, X4, and the fluid ones).
_NODE_HEAD_NAME_RE = re.compile(r"[DBXFJKRH]\d+", re.IGNORECASE)
# The words of a definition that are no name of a formula.
_DEFINITION_WORDS: Final[frozenset[str]] = frozenset(
    {*ESATAN_NODE_ATTRS, "QAI", "QEI", "QSI", "GL", "GR", "GF", "GV", "GP", "M"}
)
# A conductor definition with its value, at the start of the text or after ';'.
_CONDUCTOR_VALUE_RE = re.compile(
    r"(?P<head>(?:^|;)\s*(?:GL|GR|GF)\s*\([^)]*\)\s*=)(?P<value>[^;]*)"
)
# A node definition after its number, its strings kept whole.
_NODE_BODY_RE = re.compile(
    r"(?P<head>(?:^|;)\s*[DBX]\s*\d+)(?P<value>(?:'(?:[^']|'')*'|\"[^\"]*\"|[^;'\"])*)",
    re.IGNORECASE,
)
# A conductor definition as written: kind, node pair, expression.
_WRITTEN_CONDUCTOR_RE = re.compile(
    r"\s*(GL|GR|GF)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(.+)", re.DOTALL
)
# A one-way conductor: from the first node (upstream) to the second.
_GF_RE = re.compile(r"\bGF\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(.+)", re.DOTALL)
# A signed numeric literal, a D exponent allowed.
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"
_NUMBER_RE = re.compile(_NUMBER)
# Numbers multiplied and divided, ``9.5E-06 * 900.0 * 2700.0``, and its tokens.
_PRODUCT_RE = re.compile(_NUMBER + r"(?:\s*[*/]\s*" + _NUMBER + r")+")
_PRODUCT_TOKEN_RE = re.compile(_NUMBER + r"|[*/]")
# A conductor given by a number, the common case.
_LITERAL_CONDUCTOR_RE = re.compile(
    r"(GL|GR)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(" + _NUMBER + r")"
)
# A conductor given by a number or by numbers multiplied and divided (what a
# product of constants becomes once their values are in).
_NUMERIC_CONDUCTOR_RE = re.compile(
    r"(GL|GR)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(" + _NUMBER + r"(?:\s*[*/]\s*" + _NUMBER + r")*)"
)
_OTHER_COND_RE = re.compile(r"\b(GL|GR|GF|GV|GP|M)\s*\([^)]*\)\s*=", re.IGNORECASE)
# A statement that is only a call of VFAC.
_VFAC_ALONE_RE = re.compile(
    r"^(?![Cc*!](?:\s|$))[ \t]*CALL[ \t]+VFAC[ \t]*(?:\([ \t]*\))?[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)
_GV_RE = re.compile(r"\bGV\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(.+)", re.DOTALL | re.IGNORECASE)
# A geometric node entity in an expression (``A12``, ``EPS3``): the formula
# engine has no entity for it, but in a deck its value is fixed data.
_NODE_ATTR_REF_RE = re.compile(r"\b(ALP|EPS|FX|FY|FZ|A)(\d+)\b", re.IGNORECASE)
# A conductor in an expression: GL(1, 2), or GL(1, 2, 3) for the third of the pair.
_CONDUCTOR_REF_RE = re.compile(
    r"\b(GL|GR|GF|GV)\s*\(\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)", re.IGNORECASE
)
# Any entity of a node in an expression (``T12``, ``QI3``), for inactive nodes.
_INACTIVE_ENTITY_REF_RE = re.compile(
    r"\b(ALP|EPS|FX|FY|FZ|QA|QE|QI|QS|QR|A|C|T)(\d+)\b", re.IGNORECASE
)
# A fluid node (ESATAN-TMS fluid loops): F, J, K, R or H and its number.
_FLUID_NODE_HEAD_RE = re.compile(r"([FJKRH])\s*(\d+)\b", re.IGNORECASE)
# Incident fluxes: node entities that do not enter the heat balance.
_INCIDENT_FLUXES: Final[frozenset[str]] = frozenset({"QAI", "QEI", "QSI"})
# Node entities that do not enter the solution of the network (area, optical
# properties, position).
_GEOMETRIC_ENTITIES: Final[frozenset[str]] = frozenset({"A", "ALP", "EPS", "FX", "FY", "FZ"})
# A call of VFAC, which turns GV conductors into GR ones, outside a comment.
_VFAC_CALL_RE = re.compile(r"^(?![Cc*!](?:\s|$))[^#\n]*\bCALL\s+VFAC\b", re.MULTILINE)
# An assignment to STEFAN in an operations block (a comment line excluded).
_OPERATIONS_STEFAN_RE = re.compile(r"^(?![Cc*!](?:\s|$))[^#\n]*?\bSTEFAN\s*=", re.MULTILINE)
# METHOD set to a number on a line of its own in an operations block.
_OPERATIONS_METHOD_RE = re.compile(
    r"^(?![Cc*!](?:\s|$))[ \t]*METHOD[ \t]*=[ \t]*(\d+)[ \t]*(?:#.*)?$",
    re.MULTILINE | re.IGNORECASE,
)
# A node temperature read in an expression (``T12``), not part of a longer name.
_NODE_T_REF_RE = re.compile(r"(?<![A-Za-z0-9_.:])T(\d+)\b")
# ``TEMP = unit`` on the $MODEL line.
_TEMP_OPTION_RE = re.compile(r"^TEMP\s*=\s*([A-Za-z])$", re.IGNORECASE)
# A signed numeric literal and nothing else.
_ZERO_LITERAL_RE = re.compile(r"[+-]?\s*(?:0+(?:\.0*)?|\.0+)(?:[Ee][+-]?\d+)?")
_SIGNED_LITERAL_RE = re.compile(r"^[+-]?\s*(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?$")
# The TABS of a $CONTROL section (up to the next keyword).
_CONTROL_TABS_RE = re.compile(r"^\s*\$CONTROL\b[^$]*?\bTABS\s*=", re.MULTILINE | re.IGNORECASE)
# A name followed by a parenthesised list without parentheses inside: an
# array element when the name is an array's (``KVEC(2)``, ``CX(1, N)``).
_ARRAY_ELEMENT_RE = re.compile(r"(?<![A-Za-z0-9_.])([A-Za-z_]\w*)\s*\(([^()]*)\)")
# How deep an element may be nested in the index of another one.
_MAX_ELEMENT_NESTING: Final[int] = 8
# A STEFAN within this relative difference of pycanha's is the same one.
_STEFAN_REL_TOL: Final[float] = 1e-9
# A name of :data:`control.DEFAULTS` read in an expression.
_CONTROL_REF_RE = re.compile(r"\b(TABS|STEFAN)\b")

#: The scale of an analysis file's temperatures: see
#: :meth:`ESATANReader.parse_analysis_file`.
type TemperatureUnits = Literal["auto", "C", "K"] | float


@dataclass(frozen=True)
class _PendingFormula:
    """A NODE/CONDUCTOR expression whose formula is attached only after the
    whole network is built (the expression may reference other nodes/couplings).

    ``node2 is None`` marks a node attribute (``kind`` is the ESATAN attribute,
    e.g. ``"QI"``); otherwise it is a coupling (``kind`` is ``"GL"`` / ``"GR"``).
    """

    expr: str
    kind: str
    node1: int
    node2: int | None = None

    @property
    def label(self) -> str:
        if self.node2 is None:
            return f"{self.kind}{self.node1}"
        return f"{self.kind}({self.node1},{self.node2})"

    def entity(self, network: Any) -> Any:
        """Build the pycanha-core ``Entity`` this formula targets."""
        if self.node2 is not None:
            entity = pcc.parameters.Entity
            factories: dict[str, Any] = {"GL": entity.gl, "GR": entity.gr, "GF": entity.gf}
            return factories[self.kind](network, self.node1, self.node2)
        factory = getattr(pcc.parameters.Entity, ESATAN_NODE_ATTRS[self.kind].lower())
        return factory(network, self.node1)


class ESATANReader:
    """Read ESATAN results (``.tmd``) and analysis files (``.d``).

    The reader is bound to a :class:`pycanha.ThermalModel` (preferred) or a
    bare :class:`pycanha_core.tmm.ThermalMathematicalModel` (legacy).  All
    parsing methods accept raw strings so individual blocks can be
    reprocessed in isolation, e.g.::

        reader = ESATANReader(tm)
        reader.parse_constants("$CONSTANTS\\n$REAL\\n  k = 0.5;\\n")
        reader.parse_nodes("D1 = 'a', T = 20.0; D2 = 'b', T = 30.0;")
        reader.parse_conductors("GL(1,2) = k * 2;", conductor_type="GL")

    or in one shot::

        reader.parse_analysis_file("model.d")

    What a ``.d`` file expresses and the model does not hold is reported as a
    :class:`~pycanha.io.diagnostics.Diagnostic` with a stable code, collected
    on :attr:`diagnostics`.  ``strict=True`` raises
    :class:`~pycanha.io.esatan.errors.EsatanParseError` on the first one of
    severity ``unsupported`` or ``error``; ``on_diagnostic`` receives each one
    as it is produced.

    ``argument_mismatch`` says what becomes of an expression that passes an
    interpolation function a value of another type than the double precision
    it takes (a REAL literal without a D exponent, an INTEGER): ``"refuse"``
    (the default) leaves the entity without its formula, with an error;
    ``"convert"`` reads the value as meant, with a warning.  ESATAN-TMS's
    compiled program reads such a value as a double precision one, so neither
    gives ESATAN-TMS's number.

    ``solver="esatan"`` puts the model's Crank-Nicolson on ESATAN-TMS's
    iteration, with the refresh of the temperature-dependent data the file's
    METHOD asks for (``formula_iterations``); the default, ``"pycanha"``,
    leaves the solvers as they are.

    ``operations="keep"`` is for a caller that runs the operations blocks
    itself, as :func:`pycanha.io.esatan.run` does: they stay as text on
    :attr:`block_texts`, are not translated to Python, and nothing says that
    they, or the control constants they use, are not applied.

    A file with submodels keeps them: each submodel's nodes go to a
    pycanha-core submodel with their numbers as written (``PANEL:3`` is node
    3 of submodel ``panel``; a submodel of a submodel, ``MID:LEAF``, is
    ``mid__leaf``), joined by the conductors between submodels and by the
    supernodes, as ESATAN-TMS joins them (:mod:`pycanha.io.esatan.submodels`).
    :attr:`submodel_nodes` says where each node went; ``tmm.flatten()`` gives
    plain numbers to a tool that wants them.
    """

    def __init__(
        self,
        tm: ThermalModel | Any,
        *,
        strict: bool = False,
        on_diagnostic: Callable[[Diagnostic], None] | None = None,
        argument_mismatch: Literal["refuse", "convert"] = "refuse",
        solver: Literal["pycanha", "esatan"] = "pycanha",
        operations: Literal["translate", "keep"] = "translate",
    ) -> None:
        # Accept either a pycanha ThermalModel (preferred) or a bare TMM.
        # Internally everything goes through ``self._tmm``.
        self._tm = tm
        if hasattr(tm, "tmm"):
            self._tmm: Any = tm.tmm
        else:
            self._tmm = tm
        self._strict = strict
        self._on_diagnostic = on_diagnostic
        if argument_mismatch not in ("refuse", "convert"):
            msg = f"argument_mismatch must be 'refuse' or 'convert', not {argument_mismatch!r}"
            raise ValueError(msg)
        self._argument_mismatch = argument_mismatch
        if solver not in ("pycanha", "esatan"):
            msg = f"solver must be 'pycanha' or 'esatan', not {solver!r}"
            raise ValueError(msg)
        self._solver = solver
        if operations not in ("translate", "keep"):
            msg = f"operations must be 'translate' or 'keep', not {operations!r}"
            raise ValueError(msg)
        self._operations = operations
        self._reset("")

    def _reset(self, source: str) -> None:
        """Forget what an earlier file left: everything below is per file."""
        self._diagnostics = DiagnosticCollector(
            source=source,
            strict=self._strict,
            operation="Read ESATAN analysis file",
            on_diagnostic=self._on_diagnostic,
        )
        # Block text cache populated by parse_analysis_file.
        self._block_texts: dict[str, str] = {}
        # The operations blocks with their D exponents, which the parser above rewrites.
        self._written_operations: dict[str, str] = {}
        # The lines between $MODEL and the first block keyword.
        self._title = ""
        # Locals dict from the most recent parse_locals call.
        self._locals: dict[str, str] = {}
        # Initial node temperatures (recorded as nodes are parsed): in kelvin, and as written.
        self._initial_temps: dict[int, float] = {}
        self._written_temperatures: dict[int | str, float] = {}
        # Parsed $ARRAYS: as numpy arrays, and as written (for their elements).
        self._arrays: dict[str, np.ndarray] = {}
        self._array_definitions: dict[str, deck_arrays.DeckArray] = {}
        # User constants written without a type that are INTEGER.
        self._untyped_integers: set[str] = set()
        # $TABLE arrays of $ARRAYS.
        self._tables: dict[str, deck_arrays.DeckTable] = {}
        # Non-numeric NODE/CONDUCTOR expressions, attached as formulas only
        # after the whole network is built (entities need their nodes /
        # couplings to exist).
        self._pending_formulas: list[_PendingFormula] = []
        # Conductors declared more than once for the same pair (in either
        # order) are parallel paths and are added. Keyed by (kind, smaller
        # node, larger node): the sum of the numeric ones, and the index in
        # ``_pending_formulas`` of the pair's formula when one of them is
        # symbolic.
        self._conductor_sums: dict[tuple[str, int, int], float] = {}
        self._conductor_formula_idx: dict[tuple[str, int, int], int] = {}
        # Number of conductors of each pair declared more than once in the
        # current parse_conductors call, for its one summary record.
        self._parallel_counts: dict[tuple[str, int, int], int] = {}
        # Best-effort Python translation of the imperative blocks, keyed by
        # block keyword (e.g. "$INITIAL"); emitted to <basename>.py on request.
        self._translated_blocks: dict[str, list[str]] = {}
        # $ALIAS: node names usable wherever a node number is.
        self._aliases: dict[str, int] = {}
        # Fluid nodes met in $NODES: not in the model, so neither are the
        # conductors that reach them.
        self._fluid_nodes: set[int] = set()
        # Inactive (X) nodes and the conductors that reach them: outside the
        # network, as ESATAN-TMS leaves them out of the solution.
        # Keyed by number; after the nodes of submodels are placed, a node of a
        # submodel by its pycanha-core text ("panel:3").
        self._inactive_nodes: dict[int | str, Any] = {}
        self._inactive_conductors: list[tuple[str, int | str, int | str, float | str]] = []
        # INTEGER constants folded into a node or conductor expression.
        self._folded_constants: set[str] = set()
        # The constants, those of $CONTROL too, that the file computes from others.
        self._derived_constants: dict[str, str] = {}
        self._constant_links: tuple[dict[str, frozenset[str]], dict[str, list[str]]] | None = None
        # The names that node expressions read, but those of initial temperatures.
        self._node_formula_names: set[str] = set()
        # TABS of the model: a temperature is stored as the written one plus
        # TABS (pycanha works in kelvin). The file or the caller resets it.
        self._tabs: float = control.TABS
        # What settled TABS before the data blocks are read, when $CONTROL did
        # not: the caller's temperature_units, or an operations block ("auto").
        self._scale_given: TemperatureUnits | None = None
        # The D-node temperatures given by an expression: initial values,
        # computed once the nodes are read (ESATAN-TMS does not re-evaluate them).
        self._initial_temperature_exprs: dict[int, tuple[str, str]] = {}
        # Every node entity given by an expression, as written: ("T", 3) -> "T9 + 5.0".
        self._node_expressions: dict[tuple[str, int], str] = {}
        # Those whose expression became a number at reading, and the conductors'.
        self._fixed_nodes: dict[tuple[str, int], float] = {}
        self._fixed_conductors: set[tuple[str, int, int]] = set()
        # Unit of the literal temperatures of $NODES ($MODEL ..., TEMP = unit).
        self._temperature_unit = "C"
        # Whether a designator in a model with another TABS was reported.
        self._designator_tabs_reported = False
        # Whether the $MODEL line announces an analysis case definition file.
        self._acd_announced = False
        # $CONTROL constants of $CONSTANTS, by name.
        self._control: dict[str, float | int | str] = {}
        # Whether a radiative conductor was read.
        self._radiative_read = False
        # Node labels of $NODES: node number -> label.
        self._node_labels: dict[int | str, str] = {}
        # View factors (GV) of a model whose operations call VFAC: node pair, expression.
        self._view_factors: list[tuple[int, int, str]] = []
        # Couplings set and not yet written into the model, per kind: pair -> value.
        self._coupling_buffer: dict[str, dict[tuple[int, int], float]] = {
            "GL": {},
            "GR": {},
            "GF": {},
        }
        # The node numbers of the model while conductors are read.
        self._known_nodes: set[int] | None = None
        # The conductors of each pair, in order: the value, None for an expression.
        # Keyed by node number; by the node's place ("panel:3") once placed in a submodel.
        self._conductor_parts: dict[tuple[str, int | str, int | str], list[float | None]] = {}
        # The expressions of the conductors that are None there, in order.
        self._conductor_expressions: dict[tuple[str, int, int], list[str]] = {}
        # Of each pair, the numbers of the conductors an expression reads apart
        # from the others.  Keyed as _conductor_parts.
        self._conductors_read: dict[tuple[str, int | str, int | str], set[int]] = {}
        # How many of a pair's conductors come from the analysis case definition file.
        self._acd_parts: dict[tuple[str, int, int], int] = {}
        # Tables of the model made from an array for interpolation calls: array
        # name -> the table's name, or the (values, hat) tables of a $TABLE of
        # two variables.
        self._linear_tables: dict[str, str] = {}
        self._bilinear_tables: dict[str, list[tuple[str, str]]] = {}
        # Entities whose expression passes an interpolation function a value of
        # another type than double precision, as written: (entity or conductor
        # kind, node, other node or None) -> what is passed.
        self._argument_mismatches: dict[tuple[str, int, int | None], str] = {}
        # Node entities given by a data-block expression: (entity, node).
        self._formula_targets: set[tuple[str, int]] = set()
        # Whether a straight-line $INITIAL was applied to the model.
        self._initial_applied = False
        # The submodels of the file, joined into the model.
        self._joined: Flattened | None = None

    # --------------------------------------------------- public accessors

    @property
    def diagnostics(self) -> DiagnosticCollector:
        """What the file expressed that the model does not hold, one coded record each.

        Started afresh by every :meth:`parse_analysis_file`; the block parsers
        add to it.
        """
        return self._diagnostics

    @property
    def locals(self) -> dict[str, str]:
        """Substitution dictionary built by the most recent ``parse_locals``.

        Maps ESATAN ``$LOCALS`` symbol names to their textual value.  Empty
        when ``parse_locals`` has not yet run (or no ``$LOCALS`` block was
        present in the parsed file).
        """
        return dict(self._locals)

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        """Parsed ``$ARRAYS`` keyed by name, as 2-D ``numpy.ndarray``.

        Populated by ``parse_arrays`` / ``parse_analysis_file``.  These are
        also registered as :class:`pycanha_core.tmm.LookupTableVec1D`
        entries on ``tm.thermal_data.tables``.
        """
        return dict(self._arrays)

    @property
    def array_definitions(self) -> dict[str, deck_arrays.DeckArray]:
        """Every array of ``$ARRAYS`` as the file writes it: type, dimensions and values."""
        return dict(self._array_definitions)

    @property
    def untyped_integers(self) -> frozenset[str]:
        """User constants defined without a type that ESATAN-TMS takes for INTEGER.

        ``MODE = 1;`` before any ``$REAL`` or ``$INTEGER``
        (:func:`.fortran.untyped_kind`).  The model holds them as real
        numbers, so that its formulas read them.
        """
        return frozenset(self._untyped_integers)

    @property
    def written_temperatures(self) -> dict[int | str, float]:
        """The temperature of every node of ``$NODES`` as written, in the file's scale.

        A node of a submodel is keyed as pycanha-core writes it (``"panel:3"``).
        The model holds this value plus :attr:`tabs`.
        """
        return dict(self._written_temperatures)

    @property
    def node_labels(self) -> dict[int | str, str]:
        """The label of every node of ``$NODES`` that has one, by node number.

        A node of a submodel is keyed as pycanha-core writes it (``"panel:3"``).
        ESATAN-TMS uses labels to name nodes in its outputs and to select
        them in group strings; the model has no place for them.
        """
        return dict(self._node_labels)

    @property
    def tables(self) -> dict[str, deck_arrays.DeckTable]:
        """``$TABLE`` arrays keyed by name: their variables and tabulated points."""
        return dict(self._tables)

    @property
    def tabs(self) -> float:
        """The model's ``TABS``: a temperature is stored as the written one plus this.

        273.15 (temperatures written in degC) unless the file sets it, in a
        ``$CONTROL`` section or in an operations block, or the caller does
        (``temperature_units``); 0.0 means the file is written in kelvin.
        """
        return self._tabs

    @property
    def aliases(self) -> dict[str, int]:
        """Node aliases of the ``$ALIAS`` block: name -> node number."""
        return dict(self._aliases)

    @property
    def title(self) -> str:
        """The title block: the lines between ``$MODEL`` and the first block, comments removed."""
        return self._title

    @property
    def inactive_nodes(self) -> dict[int | str, Any]:
        """Inactive (``X``) nodes by number, as :class:`pycanha_core.tmm.Node` objects.

        Not in the model's network: ESATAN-TMS leaves them out of the
        solution, but their entities hold what the file gave them.
        """
        return dict(self._inactive_nodes)

    @property
    def inactive_conductors(self) -> list[tuple[str, int | str, int | str, float | str]]:
        """Conductors that reach an inactive node: ``(kind, n1, n2, value or expression)``."""
        return list(self._inactive_conductors)

    @property
    def submodels(self) -> tuple[str, ...]:
        """The submodels of the file by their concatenated names below the main model.

        In file order (``("MID", "MID:LEAF", "ARM")``); empty for a file of one
        model.  Their nodes, conductors, constants and arrays are in the model
        (see :mod:`pycanha.io.esatan.submodels`).
        """
        return self._joined.submodels if self._joined is not None else ()

    @property
    def submodel_nodes(self) -> dict[str, str]:
        """Each node of a submodel -> the node it is in the model, as pycanha-core writes it.

        Keyed as ESATAN-TMS names it from the main model: ``"PANEL:3"`` ->
        ``"panel:3"`` (node 3 of submodel ``panel``), ``"MID:LEAF:12"`` ->
        ``"mid__leaf:12"``; a constituent of a supernode gives the supernode
        (``"1"`` for one of the main model, in ROOT).  The main model's nodes
        are ROOT's, with their numbers, and are not listed.
        """
        return dict(self._joined.core_labels) if self._joined is not None else {}

    @property
    def supernodes(self) -> dict[str, tuple[str, ...]]:
        """Each supernode (``"1"``, ``"mid:30"``) -> its constituents, which left the model.

        The constituents as ESATAN-TMS names them from the main model (``"PANEL:3"``).
        """
        if self._joined is None:
            return {}
        flat = self._joined.flat_labels
        return {
            flat.get(number, str(number)): parts
            for number, parts in self._joined.supernodes.items()
        }

    @property
    def submodel_names(self) -> dict[str, str]:
        """``"PANEL:QP"`` -> the model's name of a submodel's constant, array, local or alias."""
        return dict(self._joined.names) if self._joined is not None else {}

    @property
    def conductor_parts(self) -> dict[tuple[str, int | str, int | str], list[float | None]]:
        """The conductors of every pair defined more than once, by ``(kind, n1, n2)``, ``n1 < n2``.

        A node of a submodel is named as pycanha-core writes it (``"panel:3"``).

        ESATAN-TMS keeps each conductor, in the order the file (and the
        analysis case definition file) gives them, and an operations block
        addresses one by its sequence number: ``GL(n1, n2, 2)``.  The model
        holds their sum.  A value is ``None`` where the conductor is given by
        an expression.  The values follow a straight-line ``$INITIAL`` the
        reader applied; hand them to the operations blocks' model view
        (:class:`pycanha.io.esatan.ops.ThermalModelView`, ``conductor_parts``).
        """
        return {key: list(parts) for key, parts in self._conductor_parts.items() if len(parts) > 1}

    @property
    def conductors_read(self) -> dict[tuple[str, int | str, int | str], frozenset[int]]:
        """Of each pair of :attr:`conductor_parts`, the conductors an expression reads by number.

        ``GL(1, 2)`` in a data block is the first conductor of the pair.  The
        model holds the pair's sum, so the formula takes the values of the
        others from it, as numbers: the others must keep theirs.
        """
        return {key: frozenset(numbers) for key, numbers in self._conductors_read.items()}

    @property
    def folded_constants(self) -> frozenset[str]:
        """The INTEGER constants whose value a node or conductor expression holds, not their name.

        An operations block that changes one of them does not change those
        expressions here, as it does in ESATAN-TMS.
        """
        return frozenset(self._folded_constants)

    @property
    def derived_constants(self) -> dict[str, frozenset[str]]:
        """The constants given by an expression of others, with the names each reads.

        ``K2 = K1 * 2.0;`` -> ``{"K2": {"K1"}}``, in the order of the file.
        ESATAN-TMS computes them again with every ``$VARIABLES1``, as the
        expressions of the nodes and conductors; the model holds their value,
        which does not follow the constants they read
        (:meth:`constant_by_expression`).
        """
        return dict(self._links()[0])

    def _links(self) -> tuple[dict[str, frozenset[str]], dict[str, list[str]]]:
        """The names each derived constant reads, and the ones that read each name, upper case."""
        if self._constant_links is None:
            known = {name.upper(): name for name in (*control.DEFAULTS, *self._tmm.parameters.data)}
            reads: dict[str, frozenset[str]] = {}
            readers: dict[str, list[str]] = {}
            for name, expr in self._derived_constants.items():
                read = {one.upper() for one in fortran.names(expr)} & known.keys()
                reads[name] = frozenset(known[one] for one in read)
                for one in read:
                    readers.setdefault(one, []).append(name)
            self._constant_links = reads, readers
        return self._constant_links

    def computed_from(self, name: str) -> list[str]:
        """The :attr:`derived_constants` that read ``name`` (in any case), through others too."""
        readers = self._links()[1]
        found: set[str] = set()
        pending = [name.upper()]
        while pending:
            new = [one for one in readers.get(pending.pop(), ()) if one not in found]
            found.update(new)
            pending += [one.upper() for one in new]
        return [one for one in self._derived_constants if one in found] if found else []

    def constant_model(self, name: str) -> str:
        """The submodel (``"MID:LEAF"``) that defines a constant; ``""`` for the main model."""
        if self._joined is not None:
            for written, joined in self._joined.names.items():
                if joined == name:
                    return written.rpartition(":")[0]
        return ""

    def constant_by_expression(self, name: str) -> float | int:
        """The expression of one of :attr:`derived_constants`, with the constants of now."""
        value = fortran.evaluate(
            self._derived_constants[name], self._constant_value, self._element_value
        )
        # An assignment to an INTEGER truncates.
        if name in self._untyped_integers:
            return float(int(value.value))
        whole = isinstance(self._tmm.parameters.get_parameter(name), int)
        return int(value.value) if whole else float(value)

    @property
    def node_formula_names(self) -> frozenset[str]:
        """The names, upper case, that the other expressions of the node definitions read."""
        return frozenset(self._node_formula_names)

    @property
    def block_texts(self) -> dict[str, str]:
        """Raw text for each ESATAN block found by ``parse_analysis_file``.

        Includes the operations blocks (``$EVENTS``, ``$SUBROUTINES``,
        ``$INITIAL``, ``$EXECUTION``, ``$VARIABLES1/2``, ``$OUTPUTS``), whose
        literals keep their ``D`` exponents: ``0.1D0`` is double precision and
        ``0.1E0`` is not (:func:`pycanha.io.esatan.run` runs these blocks).
        """
        return dict(self._block_texts)

    # ------------------------------------------------------------------ TMD

    def read_tmd(
        self,
        filepath: str | Path,
        engine: str = "python",
        verbose: bool = False,
    ) -> None:
        """Read the network of the first dump of a ``.TMD`` file into the model.

        ``engine="python"`` (default) reads it with h5py; ``engine="cpp"``
        uses the reader of pycanha-core. Several conductors between the same
        two nodes become one coupling with the sum of their values.
        """
        path = Path(filepath)

        if engine == "cpp":
            self._read_tmd_cpp(path, verbose=verbose)
            return
        if engine == "python":
            self._read_tmd_python(path, verbose=verbose)
            return

        msg = f"Unsupported ESATAN reader engine: {engine!r}"
        raise ValueError(msg)

    def _read_tmd_cpp(self, filepath: Path, *, verbose: bool) -> None:
        reader = pcc.tmm.ESATANReader(self._tmm)
        reader.verbose = verbose
        if verbose:
            log.info(f"Reading ESATAN TMD with C++ engine: {filepath}")
        reader.read_tmd(str(filepath))

    def _read_tmd_python(self, filepath: Path, *, verbose: bool) -> None:
        if verbose:
            log.info(f"Reading ESATAN TMD with Python engine: {filepath}")

        with h5py.File(filepath, "r") as handle:
            analysis_group: Any = handle[_ANALYSIS_GROUP]
            data_group: Any = analysis_group[_DATA_GROUP]

            node_numbers_with_inactive = np.asarray(analysis_group["thermalNodes"])[:, 0]
            # Only the first dump is read: indexing the h5py dataset reads
            # that slice alone, where np.asarray would load every dump.
            node_real_data = np.asarray(data_group["thermalNodesRealData"][0])
            node_types = np.asarray(data_group["thermalNodesStringData"][0, :, 0]).astype("U")

            active_node_mask = node_types != "X"
            active_node_numbers = node_numbers_with_inactive[active_node_mask]
            active_node_types = node_types[active_node_mask]
            active_node_real_data = node_real_data[active_node_mask]

            if verbose:
                inactive_numbers = node_numbers_with_inactive[~active_node_mask]
                log.info(
                    "Loaded ESATAN node table: "
                    f"{active_node_numbers.size} active, {inactive_numbers.size} inactive"
                )

            # The file's temperatures balance with the constant of its run.
            if "StefanBoltzmann" in analysis_group.attrs:
                self._tmm.stefan_boltzmann = float(analysis_group.attrs["StefanBoltzmann"])

            names, places = _tmd_submodels(analysis_group)
            ids = [0]
            for name in names[1:]:
                known = self._tmm.submodel_id(name)
                ids.append(self._tmm.add_submodel(name) if known is None else known)
            node_submodels = np.array(ids, dtype=np.uint16)[places]

            # Temperatures are stored relative to the file's TAbs.
            t_abs = float(analysis_group.attrs.get("TAbs", control.TABS))
            self._add_tmd_nodes(
                active_node_numbers,
                node_submodels[active_node_mask],
                active_node_types,
                active_node_real_data,
                _tmd_node_columns(analysis_group),
                t_abs,
            )
            parallel = self._add_tmd_couplings(
                analysis_group, data_group, active_node_mask, node_submodels, "GL"
            )
            parallel |= self._add_tmd_couplings(
                analysis_group, data_group, active_node_mask, node_submodels, "GR"
            )
            _log_parallel_conductors("TMD", parallel)

    def _add_tmd_nodes(
        self,
        node_numbers: np.ndarray,
        node_submodels: np.ndarray,
        node_types: np.ndarray,
        node_real_data: np.ndarray,
        columns: dict[str, int],
        t_abs: float,
    ) -> None:
        values = {
            name: np.ascontiguousarray(node_real_data[:, column], dtype=np.float64)
            for name, column in columns.items()
        }
        if "T" in values:
            values["T"] = values["T"] + t_abs
        numbers = np.ascontiguousarray(node_numbers, dtype=np.int64)
        boundary = node_types == "B"
        # One bulk insertion per node type.
        for node_type, mask in (
            (pcc.NodeType.DIFFUSIVE, ~boundary),
            (pcc.NodeType.BOUNDARY, boundary),
        ):
            if not mask.any():
                continue
            self._tmm.add_nodes(
                np.ascontiguousarray(numbers[mask]),
                node_type,
                submodel=np.ascontiguousarray(node_submodels[mask]),
                **{name: np.ascontiguousarray(column[mask]) for name, column in values.items()},
            )

    def _add_tmd_couplings(
        self,
        analysis_group: Any,
        data_group: Any,
        active_node_mask: np.ndarray,
        node_submodels: np.ndarray,
        kind: str,
    ) -> dict[tuple[str, int | str, int | str], int]:
        """Add the ``kind`` ("GL" / "GR") conductors of the file to the model.

        Returns the pairs that had parallel conductors, with their count.
        """
        # A model without conductors of this kind has no such datasets.
        if f"conductors{kind}" not in analysis_group or f"conductorData{kind}" not in data_group:
            return {}
        node_numbers = np.asarray(analysis_group["thermalNodes"])[:, 0].astype(np.int64)
        pair_indices = np.asarray(analysis_group[f"conductors{kind}"])[:, :2] - 1
        # First dump only (see _read_tmd_python).
        values = np.asarray(data_group[f"conductorData{kind}"][0, :, 0])

        valid_pair_mask = (
            active_node_mask[pair_indices[:, 0]] & active_node_mask[pair_indices[:, 1]]
        )
        pairs = pair_indices[valid_pair_mask]
        # Several conductors between the same two nodes are parallel paths (one
        # row each, with a sequence number in the third column): they are added.
        # A coupling the model had already takes the sum of the file.
        ordered = np.sort(pairs, axis=1)
        _, first, group = np.unique(
            ordered[:, 0] * len(node_numbers) + ordered[:, 1],
            return_index=True,
            return_inverse=True,
        )
        joined = pairs[first]
        sums = np.bincount(group, weights=values[valid_pair_mask], minlength=len(first))
        tmm = self._tmm
        couplings = tmm.conductive_couplings if kind == "GL" else tmm.radiative_couplings
        couplings.add_couplings(
            node_numbers[joined[:, 0]],
            node_numbers[joined[:, 1]],
            np.ascontiguousarray(sums, dtype=np.float64),
            pcc.tmm.CouplingMerge.OVERWRITE,
            submodel_1=node_submodels[joined[:, 0]],
            submodel_2=node_submodels[joined[:, 1]],
        )
        # The place of a node in the file tells two nodes of one number apart.
        counts = _parallel_counts(kind, pairs)
        labels = {
            int(row): f"{tmm.submodel_name(int(node_submodels[row]))}:{node_numbers[row]}"
            if node_submodels[row]
            else int(node_numbers[row])
            for _, one, other in counts
            for row in (one, other)
        }
        return {(kind, labels[one], labels[two]): n for (_, one, two), n in counts.items()}

    # ------------------------------------------------------------- .d driver

    def parse_analysis_file(
        self,
        filepath: str | Path,
        *,
        emit_python_script: bool = False,
        python_script_path: str | Path | None = None,
        relocate_includes: bool = False,
        apply_initial: bool = False,
        temperature_units: TemperatureUnits = "auto",
    ) -> DiagnosticCollector:
        """Parse a complete ESATAN ``.d`` file end-to-end.

        The declarative blocks populate the model.  The imperative blocks
        (``$INITIAL``/``$EXECUTION``/``$VARIABLES1``/``$VARIABLES2``/
        ``$SUBROUTINES``) are translated best-effort to Python; pass
        ``emit_python_script=True`` to write them to ``<basename>.py`` next
        to the source file (or to ``python_script_path`` if given).  By
        default the model is never mutated by the imperative blocks;
        ``apply_initial=True`` applies a straight-line ``$INITIAL`` block,
        which runs once before the solution (see :meth:`apply_initial`).

        Temperatures are stored in kelvin, as the written value plus the
        deck's ``TABS`` (:attr:`tabs`).  ``temperature_units`` gives the scale
        of the deck's temperatures: ``"C"``, ``"K"`` or that offset.
        ``"auto"`` takes the ``TABS`` the deck sets, in ``$CONTROL`` or in an
        operations block, or 273.15 when it sets none; it raises when the deck
        sets it more than once, or in an operations block to something that is
        not a number.  With an explicit scale, a different ``TABS`` in the
        deck is a warning.  The scale applies to node temperatures and to
        ``Tn`` and ``TABS`` in expressions.  Literals with a unit
        (``72.5[K]``) and the literal temperatures of a ``$MODEL`` with
        ``TEMP = unit`` are taken in their own unit; only in a deck whose
        ``$CONTROL`` resets ``TABS`` are they the number of degrees Celsius,
        read in the deck's scale, as ESATAN-TMS does (a warning).

        An ``$INCLUDE`` that cannot be found raises.  ``relocate_includes=True``
        reads include paths written for another folder from this deck's folder
        (or one above it), with one old -> new folder pair for the whole read.

        Returns the diagnostics of this file (also on :attr:`diagnostics`); one
        log line sums them up, at the level of the worst, and names the file
        that lists them all.  What an earlier file left on this reader is
        forgotten first.
        """
        units = _checked_temperature_units(temperature_units)
        if emit_python_script and self._operations == "keep":
            msg = "emit_python_script needs operations='translate'"
            raise ValueError(msg)
        path = Path(filepath)
        self._reset(str(path))
        source = expand_includes(path, relocate_includes=relocate_includes)
        raw = self._join_submodels(source)
        sanitised = sanitise_d_notation(raw)

        # Capture model name from the $MODEL header. Every $MODEL that starts
        # a line was joined above; one inside a line is no keyword ESATAN-TMS reads.
        uncommented = strip_data_comments(sanitised)
        models = _MODEL_RE.findall(uncommented)
        if len(models) > 1:
            names = ", ".join(name for name, _ in models)
            msg = (
                f"{path.name}: more than one $MODEL ({names}), not each at the start of a "
                "line; ESATAN-TMS reads a keyword only there"
            )
            raise EsatanParseError(msg)
        _refuse_copied_model(path, uncommented)
        model_match = _MODEL_RE.search(sanitised)
        if model_match is not None:
            options = (model_match.group(2) or "").strip().lstrip(",").strip()
            options = self._read_model_options(model_match.group(1), options)
            if options:
                self._diagnostics.warning(
                    "DECK_MODEL_OPTION",
                    f"$MODEL {model_match.group(1)}: options {options!r} are not applied",
                )
            # ThermalModel.name is a read-only property that proxies the owned
            # TMM, so set the name on the TMM (which always has a setter).
            self._tmm.name = model_match.group(1)
            # The line widths of the file as written, before any submodel was joined.
            self._read_envelope(source, sanitised, uncommented, model_match)

        # Strip the $MODEL/$ENDMODEL envelope before splitting blocks.
        body = _ENDMODEL_RE.sub("", _MODEL_RE.sub("", sanitised))

        parts = self._split_into_blocks(body)
        self._block_texts = {keyword: "\n".join(texts) for keyword, texts in parts.items()}
        if raw != sanitised:
            self._use_written_blocks(parts, _ENDMODEL_RE.sub("", _MODEL_RE.sub("", raw)))
        self._parse_data_blocks(parts, units)
        log.info(
            f"{path.name}: temperatures read with TABS = {self._tabs!r} (kelvin = value + TABS)"
        )
        self._find_argument_mismatches(raw)
        self._check_designator_order(body)
        if self._acd_announced:
            self._read_model_acd(path, self._tmm.name)
        self._apply_vfac()

        # Now that every node and coupling exists, attach the formulas that
        # were deferred because their entities reference them.
        self._apply_pending_formulas()
        if apply_initial and "$INITIAL" in self._block_texts:
            # As written: a D exponent makes a literal double precision.
            self.apply_initial(_block_as_written(raw, "$INITIAL"))
        # After $INITIAL, which may set a control constant.
        self._report_control_constants()
        # The nodes of the submodels to their pycanha-core submodels, with their
        # numbers as written; the operations blocks name them so from here on.
        self._place_submodel_nodes()

        self._read_operations_blocks()
        if emit_python_script:
            target = (
                Path(python_script_path)
                if python_script_path is not None
                else path.with_suffix(".py")
            )
            emit_script(target, path.stem, self._translated_blocks)
        self._diagnostics.report()
        return self._diagnostics

    def _read_operations_blocks(self) -> None:
        """Translate the imperative blocks best-effort to Python (no model change)."""
        for block in _OPERATIONS_BLOCKS if self._operations == "translate" else ():
            if block in self._block_texts:
                method = getattr(self, "parse_" + block.lstrip("$").lower())
                method(self._block_texts[block])
        # Whoever runs the blocks needs the precision of their literals.
        self._block_texts.update(self._written_operations)

    def _join_submodels(self, text: str) -> str:
        """``text`` as one model when it holds submodels (as ESATAN-TMS joins them)."""
        if submodels.model_count(text) < 2:
            return text
        self._joined = submodels.flatten(text)
        for message in self._joined.messages:
            getattr(self._diagnostics, message.severity)(message.code, message.text)
        return self._joined.text

    def _place_submodel_nodes(self) -> None:
        """Move each submodel's nodes to its pycanha-core submodel, numbered as in the file.

        The file was read as one model in which a submodel's numbers may have
        been moved up to keep them apart (:func:`submodels.flatten`); the
        core's ``unflatten`` gives every such node its submodel and its own
        number, its couplings and formulas going with it.  What the reader
        keeps by node number follows, as the core writes the node
        (``"panel:3"``), and so do the operations blocks' references.
        """
        joined = self._joined
        if joined is None or not joined.placements:
            return
        tmm = self._tmm
        ids = {label: tmm.add_submodel(name) for label, name in joined.core_names.items()}
        entries = np.array(
            sorted(
                (flat, pcc.tmm.node_key_make(number, ids[label]))
                for label, number, flat in joined.placements
            ),
            dtype=np.int64,
        )
        tmm.unflatten(pcc.tmm.FlattenMapping(entries[:, 0].copy(), entries[:, 1].copy()))
        labels = joined.flat_labels
        self._node_labels = {_placed(n, labels): text for n, text in self._node_labels.items()}
        self._written_temperatures = {
            _placed(n, labels): value for n, value in self._written_temperatures.items()
        }
        self._inactive_nodes = {
            _placed(n, labels): node for n, node in self._inactive_nodes.items()
        }
        self._inactive_conductors = [
            (kind, _placed(n1, labels), _placed(n2, labels), value)
            for kind, n1, n2, value in self._inactive_conductors
        ]
        self._conductor_parts = {
            (kind, _placed(n1, labels), _placed(n2, labels)): parts
            for (kind, n1, n2), parts in self._conductor_parts.items()
        }
        self._conductors_read = {
            (kind, _placed(n1, labels), _placed(n2, labels)): numbers
            for (kind, n1, n2), numbers in self._conductors_read.items()
        }
        for texts in (self._block_texts, self._written_operations):
            for block in _OPERATIONS_BLOCKS:
                if block in texts:
                    texts[block] = submodels.core_syntax(texts[block], labels)
        self._diagnostics.info(
            "DECK_SUBMODEL_NODES_PLACED",
            f"{len(joined.placements)} nodes in {len(ids)} submodels, with their numbers as "
            "written; reader.submodel_nodes gives each one",
        )

    def _report_control_constants(self) -> None:
        """Apply STEFAN to the network and say what becomes of the other control constants.

        TABS is applied when the temperatures are read.  STEFAN, the file's
        or ESATAN-TMS's default, becomes the network's Stefan-Boltzmann
        constant, so the radiative conductors exchange as in the file; a model
        with radiative conductors and a STEFAN other than pycanha's default
        gets an info record, and a warning when an operations block assigns
        another (not applied).  With ``solver="esatan"``, the Crank-Nicolson
        takes ESATAN-TMS's iteration and METHOD's ``formula_iterations``.  The
        others with a counterpart in pycanha's solvers are on
        :attr:`solver_settings`, not applied; the rest are only stored.
        """
        settings = self.solver_settings
        kept = self._operations == "keep"  # The caller applies them.
        unmapped = [] if kept else sorted(settings.others)
        if unmapped:
            self._diagnostics.warning(
                "DECK_CONTROL_NOT_APPLIED",
                f"$CONTROL {', '.join(unmapped)}: no counterpart in pycanha's solvers; stored "
                "as parameters, not applied",
            )
        mapped = sorted(set(self._control) & set(control.CONTROL_NAMES) - {"TABS", "METHOD"})
        if mapped and not kept:
            self._diagnostics.info(
                "DECK_SOLVER_SETTINGS",
                f"$CONTROL {', '.join(mapped)}: on reader.solver_settings, not applied to a solver",
            )
        if not kept:
            self._apply_formula_iterations(settings)
        try:
            self._tmm.stefan_boltzmann = settings.stefan
        except ValueError:
            self._diagnostics.error(
                "DECK_STEFAN",
                f"STEFAN = {settings.stefan!r} is not a Stefan-Boltzmann constant (finite and "
                f"positive): the network keeps pycanha's default {control.PYCANHA_STEFAN!r}",
            )
            return
        scale = settings.stefan_scale()
        if self._radiative_read and abs(scale - 1.0) > _STEFAN_REL_TOL:
            origin = "the file's" if "STEFAN" in self._control else "ESATAN-TMS's default"
            assigned = [
                block
                for block in _OPERATIONS_BLOCKS
                if not kept
                and _OPERATIONS_STEFAN_RE.search(self._block_texts.get(block, ""))
                and not (block == "$INITIAL" and self._initial_applied)
            ]
            report = self._diagnostics.warning if assigned else self._diagnostics.info
            later = (
                f"; {', '.join(assigned)} assigns another, which is not applied" if assigned else ""
            )
            report(
                "DECK_STEFAN",
                f"STEFAN = {settings.stefan!r} ({origin}{later}) is the network's "
                f"Stefan-Boltzmann constant, not pycanha's default {control.PYCANHA_STEFAN!r}",
            )

    @property
    def control_constants(self) -> dict[str, float | int | str]:
        """The control constants of ``$CONTROL``, by name."""
        return dict(self._control)

    @property
    def solver_settings(self) -> control.SolverSettings:
        """The control constants that have a counterpart in pycanha's solvers.

        Not applied to any solver, except ``formula_iterations`` with
        ``solver="esatan"``: see :class:`~pycanha.io.esatan.control.SolverSettings`.
        A METHOD that ``$EXECUTION`` sets to a number counts as the file's.
        """
        return control.SolverSettings.from_constants(self._control, self._operations_method())

    def _operations_method(self) -> float | None:
        """The METHOD ``$EXECUTION`` sets to a number (its last such line), or None."""
        found = _OPERATIONS_METHOD_RE.findall(self._block_texts.get("$EXECUTION", ""))
        return float(found[-1]) if found else None

    def _apply_formula_iterations(self, settings: control.SolverSettings) -> None:
        """With ``solver="esatan"``, put the model's Crank-Nicolson on ESATAN-TMS's iteration.

        ESATAN-TMS's own iteration of a step refreshes the temperature-dependent
        data at its start and before its first two iterations under the default
        METHOD, before every iteration with METHOD = 2: that is
        ``formula_iterations``, which describes ESATAN-TMS's iteration only.
        So with ``solver="esatan"`` the reader sets ``iteration_method = ESATAN``
        and ``formula_iterations`` from METHOD; by default the Crank-Nicolson is
        left as it is (its own iteration, the data refreshed before every
        iteration), and a METHOD the file sets is only reported.
        """
        if self._operations_method() is not None:
            source = "$EXECUTION"
        elif "METHOD" in self._control:
            source = "$CONTROL"
        else:
            source = "ESATAN-TMS's default"
        refresh = (
            "before every iteration"
            if settings.formula_iterations == 0
            else f"at the start of a step and before its first {settings.formula_iterations} "
            "iterations"
        )
        if self._solver != "esatan":
            if source != "ESATAN-TMS's default":
                self._diagnostics.info(
                    "DECK_FORMULA_ITERATIONS",
                    f"METHOD ({source}) concerns ESATAN-TMS's own iteration, which refreshes "
                    f"the temperature-dependent data {refresh}: solver_settings."
                    f"formula_iterations = {settings.formula_iterations}, applied with "
                    "ESATANReader(tm, solver='esatan')",
                )
            return
        try:
            crank_nicolson: Any = self._tm.solvers.transient.crank_nicolson
        except (AttributeError, RuntimeError):
            # A bare model without solvers (one not owned by a ThermalModel).
            crank_nicolson = None
        if crank_nicolson is None or not hasattr(crank_nicolson, "formula_iterations"):
            self._diagnostics.warning(
                "DECK_FORMULA_ITERATIONS",
                "solver='esatan': the model has no Crank-Nicolson with ESATAN-TMS's iteration "
                "and formula_iterations; its transient is left as it is",
            )
            return
        crank_nicolson.iteration_method = pcc.solvers.IterationMethod.ESATAN
        crank_nicolson.formula_iterations = settings.formula_iterations
        self._diagnostics.info(
            "DECK_FORMULA_ITERATIONS",
            "solver='esatan': the Crank-Nicolson iterates as ESATAN-TMS does and refreshes the "
            f"temperature-dependent data {refresh} (METHOD: {source}; formula_iterations = "
            f"{settings.formula_iterations})",
        )

    def _read_model_acd(self, deck: Path, model: str) -> None:
        """Read the analysis case definition file that ``$MODEL ..., ACDFILE`` announces."""
        acd = acd_path(deck, model)
        if acd is None:
            # As ESATAN-TMS reads a skeleton file without data.
            self._diagnostics.warning(
                "DECK_ACD_MISSING",
                f"$MODEL {model}, ACDFILE: {model.upper()}.acd is not beside {deck.name}; "
                "the radiative conductors and fluxes it would hold are missing",
            )
            return
        self.parse_acd(acd)

    def parse_acd(self, filepath: str | Path) -> None:
        """Read the static radiative results of an analysis case definition file.

        Its radiative conductors join those of ``$CONDUCTORS``, a conductor of
        the same pair as a parallel one, and its solar fluxes replace the QS
        of the nodes, as ESATAN-TMS does; its albedo and planet fluxes replace
        their QA and QE likewise.
        Call it after the nodes and conductors are read
        (:meth:`parse_analysis_file` does, for a ``$MODEL`` line with
        ``ACDFILE``).  A file that holds anything else -- time-dependent
        results, deferred arrays, submodels, another layout -- is an error
        and nothing of it is used.
        """
        path = Path(filepath)
        try:
            data = read_acd(path)
        except (AcdError, OSError, KeyError, ValueError) as exc:
            self._diagnostics.error("DECK_ACD_NOT_READ", f"{path.name}: {exc}; nothing read")
            return
        self._apply_acd_fluxes(path.name, data)
        self._parallel_counts = {}
        unknown = 0
        known = set(self._tmm.nodes.node_numbers().tolist())
        for (n1, n2), value in zip(data.gr_pairs.tolist(), data.gr_values.tolist(), strict=True):
            if n1 in self._inactive_nodes or n2 in self._inactive_nodes:
                self._inactive_conductors.append(("GR", n1, n2, value))
                continue
            if n1 not in known or n2 not in known:
                unknown += 1
                continue
            self._add_conductor("GR", n1, n2, repr(value), value, from_acd=True)
        self._flush_couplings()
        self._report_parallel(path.name)
        if unknown:
            self._diagnostics.error(
                "DECK_ACD_UNKNOWN_NODE",
                f"{path.name}: {unknown} radiative conductors reach nodes the file does not "
                "define; not read",
            )
        self._diagnostics.info(
            "DECK_ACD_READ",
            f"{path.name}: {len(data.gr_values) - unknown} radiative conductors and the "
            f"fluxes of {len(data.node_numbers)} nodes read",
        )

    def _apply_acd_fluxes(self, source: str, data: AcdData) -> None:
        """Set the fluxes of an analysis case definition file, replacing those of ``$NODES``."""
        nodes = self._tmm.nodes
        unknown: set[int] = set()
        for entity, values in data.fluxes.items():
            attr = ESATAN_NODE_ATTRS[entity]
            for number, value in zip(data.node_numbers.tolist(), values.tolist(), strict=True):
                if nodes.is_node(number):
                    getattr(nodes, "set_" + attr)(number, value)
                elif number in self._inactive_nodes:
                    setattr(self._inactive_nodes[number], attr, value)
                else:
                    unknown.add(number)
        # A formula of $NODES for an entity the file sets would overwrite it.
        listed = set(data.node_numbers.tolist())
        replaced = [
            p
            for p in self._pending_formulas
            if p.node2 is None and p.kind in data.fluxes and p.node1 in listed
        ]
        for pending in replaced:
            self._pending_formulas.remove(pending)
            self._diagnostics.info(
                "DECK_ACD_REPLACES",
                f"{pending.label} = {pending.expr!r}: replaced by the value of {source}",
            )
        if unknown:
            self._diagnostics.error(
                "DECK_ACD_UNKNOWN_NODE",
                f"{source}: fluxes of {len(unknown)} nodes the file does not define; not read",
            )

    def _read_model_options(self, model: str, options: str) -> str:
        """Apply the ``$MODEL`` options the reader knows; return the others.

        ``TEMP = unit`` sets the unit of the literal temperatures of ``$NODES``;
        ``ACDFILE`` announces the analysis case definition file.
        """
        rest: list[str] = []
        for option in (part.strip() for part in options.split(",")):
            if option.upper() == "ACDFILE":
                self._acd_announced = True
                continue
            temp = _TEMP_OPTION_RE.match(option)
            if temp is None:
                if option:
                    rest.append(option)
                continue
            unit = temp.group(1).upper()
            if unit not in UNITS:
                self._diagnostics.error(
                    "DECK_TEMP_UNIT",
                    f"$MODEL {model}: TEMP = {unit} is not a temperature unit (C, K, F, R); "
                    "not applied",
                )
                continue
            self._temperature_unit = unit
        return ", ".join(rest)

    def _convert_designators(
        self, text: str, temperature_axes: dict[str, tuple[bool, bool]] | None = None
    ) -> str:
        """Convert the unit-designated literals of a data block to degrees Celsius."""
        if not has_designators(text):
            return text
        self._report_designator_tabs()
        errors: list[str] = []
        text = convert_designators(text, errors, temperature_axes, shift=self._celsius_shift())
        for error in errors:
            self._diagnostics.error("DECK_DESIGNATOR_NOT_READ", f"{error}; left as written")
        return text

    def _celsius_shift(self) -> float:
        """What makes degrees Celsius a number of the deck's scale: 0 when ``$CONTROL`` sets it.

        ESATAN-TMS converts a designated literal to degrees Celsius whatever
        the ``TABS`` of ``$CONTROL``.  Under a scale the caller gives, or one
        an operations block sets, the literal keeps its own unit.
        """
        return 0.0 if self._scale_given is None else control.TABS - self._tabs

    def _report_designator_tabs(self) -> None:
        """Warn, once, of a designated temperature in a model whose $CONTROL resets TABS.

        ESATAN-TMS converts it to degrees Celsius all the same, and the
        model then reads that number in its own unit (300.0[K] is 26.85 K
        with TABS = 0); the reader does the same.
        """
        if (
            self._scale_given is not None
            or self._tabs == control.TABS
            or self._designator_tabs_reported
        ):
            return
        self._designator_tabs_reported = True
        self._diagnostics.warning(
            "DECK_DESIGNATOR_WITH_TABS",
            f"a designated temperature in a model with TABS = {self._tabs!r}: converted to "
            "degrees Celsius and read in the model's unit, as ESATAN-TMS does",
        )

    def _check_designator_order(self, body: str) -> None:
        """Report a TABS reset that follows a unit designator, which ESATAN-TMS refuses."""
        if self._scale_given is not None or self._tabs == control.TABS:
            return
        text = _data_block_text(body)
        reset = _CONTROL_TABS_RE.search(text)
        if reset is not None and has_designators(text[: reset.start()]):
            self._diagnostics.error(
                "DECK_TABS_AFTER_DESIGNATOR",
                "$CONTROL resets TABS after a unit designator is used, which ESATAN-TMS "
                "refuses; the designated values are read in degrees Celsius",
            )

    def _literal_temperature(self, node_num: int, expr: str) -> float | None:
        """A node's literal temperature in the unit of ``$MODEL ..., TEMP =``, in the deck's scale.

        ``None`` without a ``TEMP`` option, or for an expression, which the
        option does not concern.
        """
        if self._temperature_unit == "C":
            return None
        clean = sanitise_d_notation(expr).strip()
        if _SIGNED_LITERAL_RE.match(clean) is None:
            self._diagnostics.info(
                "DECK_TEMP_OPTION_EXPRESSION",
                f"T{node_num} = {clean!r}: TEMP = {self._temperature_unit} concerns literal "
                "temperatures only; the expression is read in the model's unit",
            )
            return None
        self._report_designator_tabs()
        celsius = to_celsius(esatan_float(clean.replace(" ", "")), self._temperature_unit)
        return celsius + self._celsius_shift()

    def _read_envelope(
        self, raw: str, sanitised: str, uncommented: str, model: re.Match[str]
    ) -> None:
        """The title block, the ``$ENDMODEL`` name and the line widths of the file."""
        following = _ANY_KEYWORD_RE.search(sanitised, model.end())
        title = sanitised[model.end() : following.start() if following else len(sanitised)]
        self._title = strip_data_comments(title).strip()
        end = _ENDMODEL_NAME_RE.search(uncommented)
        if end is not None and end.group(1).upper() != model.group(1).upper():
            self._diagnostics.warning(
                "DECK_ENDMODEL_NAME",
                f"$ENDMODEL {end.group(1)} does not name the model, {model.group(1)}",
            )
        long_lines = sum(len(line) > _LINE_WIDTH for line in raw.splitlines())
        if long_lines:
            self._diagnostics.warning(
                "DECK_LONG_LINE",
                f"{long_lines} lines are longer than the {_LINE_WIDTH} characters ESATAN-TMS "
                "reads; they were read whole",
            )

    def _strip_comments(self, text: str) -> str:
        """A data block's ``text`` without its comments; a Fortran comment line is reported."""
        skipped: list[str] = []
        text = strip_data_comments(text, skipped)
        for line in skipped:
            self._diagnostics.warning(
                "DECK_COLUMN1_COMMENT",
                f"{line.strip()[:40]!r}: only '#' starts a comment in an ESATAN-TMS data "
                "block; the line is skipped as a Fortran comment",
            )
        return text

    def _drop_functions(self, text: str) -> str:
        """``text`` without its one-line FUNCTION definitions, each reported."""

        def drop(match: re.Match[str]) -> str:
            self._diagnostics.error(
                "DECK_FUNCTION_NOT_READ",
                f"{match.group(0).split('=', 1)[0].strip()}: one-line functions are not read; "
                "an expression that calls it gets no formula",
            )
            return ""

        if "FUNCTION" not in text.upper():
            return text
        return _FUNCTION_DEF_RE.sub(drop, text)

    def _parse_data_blocks(self, parts: dict[str, list[str]], units: TemperatureUnits) -> None:
        """Parse the data blocks in a fixed order, whatever order the file uses.

        Repeated ``$CONSTANTS`` and ``$ARRAYS`` blocks are read one by one,
        each from its own start (its own default type).
        """
        if "$LOCALS" in parts:
            self.parse_locals(parts["$LOCALS"][-1])
        self._set_temperature_scale(units, parts.get("$CONSTANTS", []))
        for part in parts.get("$CONSTANTS", []):
            self.parse_constants(part)
        for part in parts.get("$ARRAYS", []):
            self.parse_arrays(part)
        # $ALIAS before $NODES: the aliases are read wherever a node number is.
        if "$ALIAS" in parts:
            self.parse_alias(parts["$ALIAS"][-1])
        if "$NODES" in parts:
            self.parse_nodes(parts["$NODES"][-1])
        if "$CONDUCTORS" in parts:
            self.parse_conductors(parts["$CONDUCTORS"][-1])

    def _use_written_blocks(self, parts: dict[str, list[str]], written_body: str) -> None:
        """Give the node and conductor blocks of ``parts`` their D exponents as written.

        A literal's D exponent decides its precision in a formula (see
        :meth:`_single_precision_literals`); the blocks are split again from
        the body as written, their diagnostics already made.  The operations
        blocks as written are kept apart, for :attr:`block_texts`.
        """
        collector, self._diagnostics = self._diagnostics, DiagnosticCollector()
        try:
            written = self._split_into_blocks(written_body)
        finally:
            self._diagnostics = collector
        for keyword in ("$NODES", "$CONDUCTORS"):
            texts = written.get(keyword, [])
            if keyword in parts and len(texts) == len(parts[keyword]):
                parts[keyword] = texts
        self._written_operations = {
            keyword: "\n".join(written[keyword])
            for keyword in _OPERATIONS_BLOCKS
            if keyword in written
        }

    def _split_into_blocks(self, text: str) -> dict[str, list[str]]:
        """Split a model body into ``{$BLOCK: [text, ...]}``, one text per occurrence.

        Keeps the original text per block so operations blocks can be
        retained verbatim for later phases.  A line whose first non-blank
        character is ``$`` holds a keyword, as in ESATAN-TMS.  One the reader
        does not know, or knows but does not read, gets a diagnostic and its
        text is skipped, rather than read as part of the block before it.
        """
        found = [
            (match.group(1).upper(), match)
            for match in _ANY_KEYWORD_RE.finditer(text)
            if match.group(1).upper() not in _SECTION_KEYWORDS
            and match.group(1).upper() != "$INCLUDE"
        ]
        out: dict[str, list[str]] = {}
        for i, (keyword, match) in enumerate(found):
            end = found[i + 1][1].start() if i + 1 < len(found) else len(text)
            block_text = text[match.end() : end]
            if not self._is_read(keyword, text, match):
                continue
            if keyword in _DATA_BLOCKS:
                block_text = self._strip_comments(block_text)
                if "//" in block_text and _STRING_CONTINUATION_RE.search(block_text):
                    self._diagnostics.warning(
                        "DECK_STRING_CONTINUATION",
                        f"{keyword}: a character string continued with '//' is read as "
                        "written, not joined",
                    )
            if keyword == "$EXECUTION":
                block_text = self._without_line_options(keyword, block_text)
            if keyword in out and keyword not in _REPEATABLE_BLOCKS:
                self._diagnostics.error(
                    "DECK_REPEATED_BLOCK",
                    f"{keyword} appears more than once, which ESATAN-TMS refuses; the last "
                    "one is read",
                )
            out.setdefault(keyword, []).append(block_text)
        for keyword, texts in out.items():
            if len(texts) > 1 and keyword not in _DATA_BLOCKS:
                self._diagnostics.info(
                    "DECK_OPERATIONS_JOINED",
                    f"{keyword} appears {len(texts)} times; the blocks are joined in order",
                )
        self._check_block_order([keyword for keyword, _ in found])
        return out

    def _is_read(self, keyword: str, text: str, match: re.Match[str]) -> bool:
        """Whether the block a keyword opens is read; a diagnostic says why when not."""
        if keyword in _BLOCK_KEYWORDS:
            return True
        line_end = text.find("\n", match.start())
        line = text[match.start() : line_end if line_end != -1 else len(text)].strip()
        if keyword in _OBSOLETE_BLOCKS:
            self._diagnostics.warning(
                "DECK_OBSOLETE_BLOCK", f"{line!r}: an obsolete block; its content is skipped"
            )
        elif keyword in _FOREIGN_KEYWORDS:
            self._diagnostics.error(
                "DECK_FOREIGN_KEYWORD",
                f"{line!r}: a keyword of another ESATAN-TMS input, not of an analysis file; "
                "its text is skipped",
            )
        else:
            self._diagnostics.error(
                "DECK_UNKNOWN_KEYWORD", f"{line!r}: unknown keyword; its text is skipped"
            )
        return False

    def _check_block_order(self, keywords: list[str]) -> None:
        """Report a $CONDUCTORS or $ALIAS before $NODES, which ESATAN-TMS refuses."""
        if "$NODES" not in keywords:
            return
        for block in ("$ALIAS", "$CONDUCTORS"):
            if block in keywords and keywords.index(block) < keywords.index("$NODES"):
                self._diagnostics.error(
                    "DECK_BLOCK_ORDER",
                    f"{block} comes before $NODES, which ESATAN-TMS refuses; both are read",
                )

    def _without_line_options(self, keyword: str, block_text: str) -> str:
        """``block_text`` without the options written on its keyword's line.

        ``$EXECUTION, DYSTOR = n`` sizes ESATAN-TMS's dynamic storage, which
        has no counterpart here; it is reported, not taken for a statement.
        """
        match = _LINE_OPTIONS_RE.match(block_text)
        if match is None:
            return block_text
        self._diagnostics.info(
            "DECK_EXECUTION_OPTION",
            f"{keyword}: options {match.group(1).strip()!r} have no effect here",
        )
        return block_text[match.end() :]

    # -------------------------------------------------------- block parsers

    def parse_locals(self, text: str) -> dict[str, str]:
        """Parse a ``$LOCALS`` block; returns and caches the substitution dict.

        As in ESATAN-TMS, each local constant is computed in order, from
        literals and the locals defined before it, with Fortran's arithmetic
        (with INTEGER locals ``I1 = 16`` and ``I2 = 19``, ``(I1 + I2) / 2`` is
        17; literals only are computed in real arithmetic, as in the data
        blocks), and takes its declared type -- or the type of its value when
        it has none.  A reference in another
        block is replaced by the value, so ``2 * L`` with ``L = 1 + 2`` is 6.
        The dictionary maps each name to the text of its value.
        """
        text = self._strip_comments(text)
        values: dict[str, fortran.Value | str] = {}
        for type_name, section in self._split_by_type_header(text, default=""):
            for match in self._definitions("$LOCALS", section):
                kind = (match.group(1) or type_name).upper()
                name = match.group(2)
                value = self._local_value(name, kind, match.group(3).strip(), values)
                if value is not None:
                    values[name] = value
        self._locals = {name: _local_text(value) for name, value in values.items()}
        return dict(self._locals)

    def _definitions(self, block: str, section: str) -> Iterator[re.Match[str]]:
        """The ``name = value;`` definitions of a section, in order.

        Text that is none is reported and skipped, up to its ``;``.  The
        block's own keyword may come first.
        """
        keyword = re.match(rf"\s*{re.escape(block)}\b", section, re.IGNORECASE)
        end = keyword.end() if keyword else 0
        for match in _CONSTANT_DEF_RE.finditer(section):
            *others, head = section[end : match.start()].split(";")
            end = match.end()
            for text in others:
                self._report_no_definition(block, text)
            if head.strip():  # 5K = 2.0 is no definition of K.
                text = head + match.group(0).rstrip(";")
                self._report_no_definition(block, text, lost=match.group(2))
                continue
            if not self._names_a_function(block, match.group(2)):
                yield match
        for text in section[end:].split(";"):
            self._report_no_definition(block, text)

    def _report_no_definition(self, block: str, text: str, *, lost: str = "") -> None:
        """Report *text*, and the name *lost* that would have been defined at its end."""
        written = " ".join(text.split())
        if written:
            code = "DECK_LOCAL_NOT_READ" if block == "$LOCALS" else "DECK_CONSTANT_NOT_READ"
            self._diagnostics.error(
                code,
                f"{block}: {written[:60]!r} is not a definition 'name = value;'; skipped"
                + (f", and {lost} is not defined by it" if lost else ""),
            )

    def _local_value(
        self, name: str, kind: str, expr: str, known: dict[str, fortran.Value | str]
    ) -> fortran.Value | str | None:
        """The value of one local constant, or None (reported)."""
        if kind == "CHARACTER" or (not kind and expr.startswith("'")):
            known_string = known.get(expr)
            string = known_string if isinstance(known_string, str) else _character_literal(expr)
            if string is None:
                self._diagnostics.error(
                    "DECK_LOCAL_NOT_READ",
                    f"$LOCALS '{name}': {expr!r} is not a character literal; not defined",
                )
            return string

        def local(reference: str) -> fortran.Value:
            value = known.get(reference)
            if not isinstance(value, fortran.Value):
                msg = f"{reference} is not a numeric local constant defined before {name}"
                raise fortran.FortranError(msg)
            return value

        # A definition may run over several lines.
        expr = " ".join(expr.split())
        try:
            value = fortran.evaluate(expr, local)
            if not fortran.has_names(expr) and fortran.truncating_literal_division(expr):
                # Literals only: real arithmetic, as for the data blocks (7 / 2 is 3.5).
                value = fortran.Value("R8", safe_arithmetic(expr))
        except (fortran.FortranError, SafeEvalError) as exc:
            self._diagnostics.error(
                "DECK_LOCAL_NOT_READ", f"$LOCALS '{name}': {expr!r} cannot be computed ({exc})"
            )
            return None
        wanted = {"INTEGER": "I", "REAL": "R8"}.get(kind, value.kind)
        if wanted != value.kind:
            # ESATAN-TMS takes the declared type, with a warning of its own.
            self._diagnostics.info(
                "DECK_LOCAL_TYPE_MISMATCH",
                f"$LOCALS '{name}': {kind} given a value of another type; converted",
            )
            value = (
                fortran.Value("I", int(value.value))
                if wanted == "I"
                else fortran.Value("R8", float(value.value))
            )
        return value

    def parse_constants(
        self,
        text: str,
        subs: dict[str, str] | None = None,
    ) -> None:
        """Parse a ``$CONSTANTS`` block into ``tm.parameters``."""
        text = self._strip_comments(text)
        substitutions = self._effective_subs(subs)
        text = self._drop_functions(_apply_substitutions(text, substitutions))

        # Walk type sections. A definition's own type (``INTEGER*N = 9;``)
        # overrides its section's; one without any takes its expression's.
        sections = self._split_by_type_header(text, default="")
        params = self._tmm.parameters
        for type_name, written in sections:
            section_text = self._convert_designators(written)
            for match in self._definitions("$CONSTANTS", section_text):
                name = match.group(2)
                expr = match.group(3).strip()
                kind = (match.group(1) or type_name).upper()
                untyped = not kind
                if untyped:
                    text_value = _character_literal(expr) is not None
                    kind = "CHARACTER" if text_value else fortran.untyped_kind(expr)
                if params.contains(name):
                    self._report_name_in_use(name)
                    continue
                if kind == "CHARACTER":
                    # Character constants are literal strings only.
                    string = _character_literal(expr)
                    if string is None:
                        self._diagnostics.error(
                            "DECK_CONSTANT_NOT_READ",
                            f"$CONSTANTS '{name}': {expr!r} is not a character literal; skipped",
                        )
                        continue
                    params.add_parameter(name, string)
                    continue
                if type_name == "CONTROL" and _character_literal(expr) is not None:
                    # A character control (HEADER, FORMAT...): kept, not applied.
                    self._control[name] = expr
                    params.add_parameter(name, _character_literal(expr))
                    continue
                value = self._safe_constant_value(name, expr)
                if value is None:
                    continue
                if type_name == "CONTROL" and not params.contains(name):
                    self._control[name] = value
                    if name.upper() == "TABS":
                        value = self._take_tabs(float(value))
                if kind == "INTEGER":
                    self._add_integer(name, expr, value, untyped=untyped)
                else:
                    params.add_parameter(name, float(value))

    def _names_a_function(self, block: str, name: str) -> bool:
        """Report a definition called as a function of Fortran 77, which is not kept."""
        if name not in functions.NAMES:
            return False
        self._diagnostics.error(
            "DECK_RESERVED_NAME",
            f"{block} '{name}': is a function of Fortran 77, which ESATAN-TMS takes for no "
            "constant or array; skipped",
        )
        return True

    def _add_integer(self, name: str, expr: str, value: float, *, untyped: bool) -> None:
        """Add an INTEGER constant, or report the one that passes the largest INTEGER."""
        if abs(value) <= fortran.INTEGER_MAX:
            whole = int(value)
            self._tmm.parameters.add_parameter(name, float(whole) if untyped else whole)
            if untyped:
                self._note_untyped_integer(name, expr, value)
            return
        self._derived_constants.pop(name, None)
        self._constant_links = None
        self._diagnostics.error(
            "DECK_CONSTANT_NOT_READ",
            f"$CONSTANTS '{name}': {expr!r} is INTEGER in ESATAN-TMS and {value:g} passes the "
            f"largest one, {fortran.INTEGER_MAX}; skipped (write $REAL before it for a real "
            "constant)",
        )

    def _note_untyped_integer(self, name: str, expr: str, value: float) -> None:
        """Keep the name of an INTEGER constant without a type, and say when it cuts its value."""
        self._untyped_integers.add(name)
        if int(value) != value:
            self._diagnostics.warning(
                "DECK_CONSTANT_TRUNCATED",
                f"$CONSTANTS '{name}': {expr!r} has no type and is INTEGER in ESATAN-TMS: "
                f"{value} is held as {int(value)}; write $REAL before it for a real constant",
            )

    def _report_name_in_use(self, name: str) -> None:
        """Report a constant not kept: the model holds its name, whose case it does not tell."""
        params = self._tmm.parameters
        held = next(key for key in params.data if key.lower() == name.lower())
        if params.is_internal_parameter(held):
            other = f"pycanha's own '{held}', the time of the solution"
        elif held != name:
            other = f"'{held}', which differs only in case"
        else:
            self._diagnostics.warning(
                "DECK_REPEATED_CONSTANT",
                f"$CONSTANTS '{name}': defined again; the first value is kept",
            )
            return
        self._diagnostics.error(
            "DECK_CONSTANT_NAME_IN_USE",
            f"$CONSTANTS '{name}': the model does not tell it from {other}; it is not kept, and "
            f"what the deck computes with '{name}' takes the value of '{held}'. Rename it",
        )

    def _set_temperature_scale(self, units: TemperatureUnits, constants: list[str]) -> None:
        """Settle the deck's ``TABS``; see :meth:`parse_analysis_file`.

        Run before any ``$CONSTANTS`` block is read, so a temperature is read
        with the model's TABS whichever block sets it.
        """
        # The first definition of $CONTROL counts, as for any constant.
        in_control = [tabs for text in constants for tabs in self._control_tabs(text)][:1]
        in_operations = [
            (block, expr)
            for block in _OPERATIONS_BLOCKS
            for expr in _assignments("TABS", self._block_texts.get(block, ""))
        ]
        if units != "auto":
            self._scale_given = units
            self._tabs = {"C": control.TABS, "K": 0.0}[units] if isinstance(units, str) else units
            for block, expr in in_operations:
                self._check_given_scale(block, expr, _number(expr))
            return
        if in_operations:
            source = Path(self._diagnostics.source).name
            retry = 'pass temperature_units ("C", "K" or the offset to kelvin) to set the scale'
            blocks = ["$CONSTANTS"] * len(in_control) + [block for block, _ in in_operations]
            if len(blocks) > 1:
                msg = f"{source}: TABS is set {len(blocks)} times ({', '.join(blocks)}); {retry}"
                raise EsatanParseError(msg)
            block, expr = in_operations[0]
            value = _number(expr)
            if value is None:
                msg = f"{source}: TABS = {expr} in {block} is not a number; {retry}"
                raise EsatanParseError(msg)
            self._scale_given = "auto"
            self._set_tabs(value, block)
        elif in_control:
            value = _number(in_control[0])
            if value is not None:  # Otherwise computed, or reported, when the block is read.
                self._tabs = value

    def _control_tabs(self, text: str) -> list[str]:
        """The ``TABS`` definitions in the ``$CONTROL`` sections of a ``$CONSTANTS`` block."""
        text = strip_data_comments(_apply_substitutions(text, self._locals))
        return [
            match.group(3).strip()
            for type_name, section in self._split_by_type_header(text)
            if type_name == "CONTROL"
            for match in _CONSTANT_DEF_RE.finditer(section)
            if match.group(2).upper() == "TABS"
        ]

    def _take_tabs(self, tabs: float) -> float:
        """The TABS the deck is read with, now that its ``$CONTROL`` gives ``tabs``."""
        if self._scale_given is None:
            self._set_tabs(tabs, "$CONTROL")
        else:
            self._check_given_scale("$CONTROL", repr(tabs), tabs)
        return self._tabs

    def _set_tabs(self, tabs: float, block: str) -> None:
        self._tabs = tabs
        if tabs != control.TABS:
            self._diagnostics.info(
                "DECK_TABS",
                f"TABS = {tabs!r} in {block}: temperatures are stored as the written value "
                "plus TABS",
            )

    def _check_given_scale(self, block: str, expr: str, value: float | None) -> None:
        """Warn of a TABS of the deck that is not the caller's scale."""
        if value is None or not math.isclose(value, self._tabs, abs_tol=1e-9):
            self._diagnostics.warning(
                "DECK_TABS_NOT_APPLIED",
                f"TABS = {expr} in {block} is not applied; temperature_units = "
                f"{self._scale_given!r} reads the temperatures with TABS = {self._tabs!r}",
            )

    def parse_arrays(
        self,
        text: str,
        subs: dict[str, str] | None = None,
    ) -> None:
        """Parse a ``$ARRAYS`` block.

        Every array -- of any number of dimensions, REAL, INTEGER or
        CHARACTER, with or without ``/SIZE = n/`` -- is stored as a numpy array
        on ``reader.arrays``: ``NAME(i, j)`` is ``arrays[NAME][j-1, i-1]``, an
        element no value reaches is NaN (REAL), 0 (INTEGER) or ``''``.  Each
        numeric two-dimensional array with two or more rows of x, y values
        (``Name(cols, rows)``) is also registered as a
        :class:`pycanha_core.tmm.LookupTableVec1D` in ``tm.thermal_data.tables``.
        ``$TABLE`` arrays of one or two independent variables are stored on
        ``reader.tables``.  What cannot be read -- a ``/DEFERRED/`` array, whose
        values are in the analysis case definition file, or a table of three
        variables -- is reported.
        """
        text = self._strip_comments(text)
        substitutions = self._effective_subs(subs)
        temperature_axes: dict[str, tuple[bool, bool]] = {}
        text = self._convert_designators(
            _apply_substitutions(text, substitutions), temperature_axes
        )
        for section_type, section_text in self._split_by_type_header(text, default=""):
            for definition in _split_top_level(section_text, ";"):
                if section_type == "TABLE":
                    self._parse_one_table(definition)
                else:
                    self._parse_one_array(definition, section_type or None, temperature_axes)

    def _parse_one_table(self, definition: str) -> None:
        try:
            parsed = deck_arrays.parse_table(definition)
        except deck_arrays.ArrayDefinitionError as exc:
            self._diagnostics.error("DECK_ARRAY_NOT_READ", f"$ARRAYS $TABLE: {exc}; skipped")
            return
        if isinstance(parsed, str):
            self._diagnostics.error(
                "DECK_ARRAY_DEFERRED",
                f"$ARRAYS: {parsed} is /DEFERRED/: its values are in the analysis case "
                "definition file; skipped",
            )
            return
        if not self._names_a_function("$ARRAYS", parsed.name):
            self._tables[parsed.name] = parsed

    def _parse_one_array(
        self,
        definition: str,
        section_type: str | None,
        temperature_axes: dict[str, tuple[bool, bool]],
    ) -> None:
        try:
            parsed = deck_arrays.parse_definition(definition, section_type)
        except deck_arrays.ArrayDefinitionError as exc:
            self._diagnostics.error("DECK_ARRAY_NOT_READ", f"$ARRAYS: {exc}; skipped")
            return
        if isinstance(parsed, str):
            self._diagnostics.error(
                "DECK_ARRAY_DEFERRED",
                f"$ARRAYS: {parsed} is /DEFERRED/: its values are in the analysis case "
                "definition file; skipped",
            )
            return
        if self._names_a_function("$ARRAYS", parsed.name):
            return
        array = parsed.as_array()
        self._arrays[parsed.name] = array
        self._array_definitions[parsed.name] = parsed
        if parsed.type != "CHARACTER" and array.ndim == 2 and array.shape[1] >= 2:
            # A lookup table of the complete x, y rows; two points make a table.
            rows = array[~np.isnan(array.astype(float)).any(axis=1)]
            if len(rows) >= 2:
                self._register_array_table(
                    parsed.name, rows, temperature_axes.get(parsed.name, (False, False))
                )

    def _register_array_table(
        self, name: str, table: np.ndarray, temperatures: tuple[bool, bool] = (False, False)
    ) -> None:
        """Register a 2-D array as a LookupTableVec1D in ThermalData.

        ``temperatures`` says whether its x and y values are temperatures (a
        ``[K, .]`` designator): those are in kelvin in the table, as the
        node temperatures are, while :attr:`arrays` keeps the file's unit.
        """
        thermal_data = getattr(self._tmm, "thermal_data", None)
        if thermal_data is None:
            return
        tables_attr = getattr(thermal_data, "tables", None)
        lookup_cls = getattr(pcc.tmm, "LookupTableVec1D", None)
        if tables_attr is None or lookup_cls is None:
            return
        x_offset, y_offset = (
            self._tabs if is_temperature else 0.0 for is_temperature in temperatures
        )
        try:
            x = np.ascontiguousarray(table[:, 0] + x_offset, dtype=float)
            y = np.ascontiguousarray(table[:, 1:] + y_offset, dtype=float)
            lookup = lookup_cls(x, y)
            tables_attr.add_table(name, lookup)
        except Exception as exc:
            self._diagnostics.warning(
                "DECK_LOOKUP_TABLE",
                f"$ARRAYS '{name}': could not register LookupTableVec1D ({exc})",
            )

    def parse_nodes(
        self,
        text: str,
        subs: dict[str, str] | None = None,
    ) -> None:
        """Parse a ``$NODES`` block."""
        text = self._strip_comments(text)
        substitutions = self._effective_subs(subs)
        text = sanitise_d_notation(
            self._single_precision_literals(text, _NODE_BODY_RE, substitutions)
        )
        text = self._drop_functions(_apply_substitutions(text, substitutions))
        text = self._resolve_aliases(text)

        for definition in _split_top_level(text, ";"):
            self._parse_one_node(definition)
        self._compute_initial_temperatures()

    def parse_alias(self, text: str, subs: dict[str, str] | None = None) -> dict[str, int]:
        """Parse an ``$ALIAS`` block: ``name = D|F n;`` definitions.

        An alias stands for its node number in the node pairs of conductors
        (``GL(5, probe)``) and in node entity references (``T:probe``) of the
        ``$NODES`` and ``$CONDUCTORS`` blocks.  Returns every alias known so far.
        """
        text = self._strip_comments(text)
        text = _apply_substitutions(text, self._effective_subs(subs))
        for definition in _split_top_level(text, ";"):
            match = _ALIAS_DEF_RE.match(definition)
            if match is None:
                self._diagnostics.error(
                    "DECK_ALIAS_NOT_READ", f"$ALIAS: cannot read {definition!r} as 'name = D|F n'"
                )
                continue
            self._aliases[match.group(1)] = int(match.group(3))
        return dict(self._aliases)

    def _resolve_aliases(self, text: str) -> str:
        """``text`` with every alias in a node pair or entity reference made a number.

        Character strings (node labels) are left alone.
        """
        if not self._aliases:
            return text
        aliases = self._aliases

        def pair(match: re.Match[str]) -> str:
            first, second = match.group(3), match.group(5)
            return "".join(
                (
                    match.group(1),
                    match.group(2),
                    str(aliases.get(first, first)),
                    match.group(4),
                    str(aliases.get(second, second)),
                    match.group(6),
                )
            )

        def entity(match: re.Match[str]) -> str:
            name, alias = match.group(1), match.group(2)
            if alias in aliases and name in _ALIAS_ENTITIES:
                return f"{name}{aliases[alias]}"
            return match.group(0)

        return map_outside_strings(
            text, lambda code: _ALIAS_ENTITY_RE.sub(entity, _CONDUCTOR_PAIR_RE.sub(pair, code))
        )

    def parse_conductors(
        self,
        text: str,
        subs: dict[str, str] | None = None,
        conductor_type: str | Sequence[str] = ("GL", "GR", "GF"),
    ) -> None:
        """Parse a ``$CONDUCTORS`` block.

        ``conductor_type`` filters which conductor kinds to ingest.  Pass a
        single string (``"GL"``, ``"GR"``, ``"GF"``) or a sequence
        (``("GL", "GR")``).  A conductor it leaves out gets an info
        diagnostic.  A GF is a one-way coupling, from its first node
        (upstream) to its second (downstream).  One the model cannot hold --
        M, GP, one to a fluid node, a definition that cannot be read -- gets an
        error (a GV is turned into GR when an operations block calls VFAC, and
        is only info otherwise, as it then carries no heat in ESATAN-TMS either).
        """
        if isinstance(conductor_type, str):
            wanted = {conductor_type.upper()}
        else:
            wanted = {ct.upper() for ct in conductor_type}

        text = self._strip_comments(text)
        substitutions = self._effective_subs(subs)
        text = sanitise_d_notation(
            self._single_precision_literals(text, _CONDUCTOR_VALUE_RE, substitutions)
        )
        text = self._drop_functions(_apply_substitutions(text, substitutions))
        text = self._convert_designators(self._resolve_aliases(text))

        self._parallel_counts = {}
        self._known_nodes = set(self._tmm.nodes.node_numbers().tolist())
        try:
            definitions = _split_top_level(text, ";")
            for definition in self._add_literal_conductors(definitions, wanted):
                self._parse_one_conductor(definition, wanted)
        finally:
            self._known_nodes = None
            self._flush_couplings()
        self._report_parallel("$CONDUCTORS")

    def _add_literal_conductors(self, definitions: list[str], wanted: set[str]) -> list[str]:
        """Add the conductors given by a number together; return the others, in order.

        A conductor is added here when it is a GL or GR the caller wants,
        given by a number (or by numbers multiplied and divided, which the
        one-by-one way reads as a number too), between two nodes of the
        model, and of a pair no other definition of the block (and no earlier
        one) gives by an expression: then the order of the pair's conductors
        among the other definitions does not matter.  Its pair gets the sum of
        its conductors, as one by one, in one insertion per kind.  Everything
        else -- and its diagnostics, a refusal by the model included -- goes
        the one-by-one way.
        """
        matches = [_NUMERIC_CONDUCTOR_RE.fullmatch(text) for text in definitions]
        rows = [match.groups() for match in matches if match is not None]
        known = self._known_nodes
        if not rows or known is None:
            return definitions
        kinds = np.array([row[0] for row in rows])
        first = np.fromiter(map(int, (row[1] for row in rows)), dtype=np.int64, count=len(rows))
        second = np.fromiter(map(int, (row[2] for row in rows)), dtype=np.int64, count=len(rows))
        values = _written_values([row[3] for row in rows])
        low, high = np.minimum(first, second), np.maximum(first, second)
        # What has no value (a quotient by zero, NaN here) or what the model
        # refuses (a pair of one node, a value that is negative or not finite)
        # goes one by one with its pair: it is then read, and refused in one
        # record with the block's other refusals, as before.
        refused = (first == second) | ~np.isfinite(values) | (values < 0.0)
        read = matches
        if refused.any():
            flags = iter(refused.tolist())
            read = [None if match is not None and next(flags) else match for match in matches]

        nodes = np.fromiter(known, dtype=np.int64, count=len(known))
        bulk = np.isin(kinds, sorted(wanted)) & np.isin(first, nodes) & np.isin(second, nodes)
        bulk &= ~refused
        held = self._pairs_held(definitions, read)
        if held:
            bulk &= np.array(
                [
                    (k, a, b) not in held
                    for k, a, b in zip(kinds.tolist(), low.tolist(), high.tolist(), strict=True)
                ]
            )
        self._add_conductor_groups(kinds[bulk], low[bulk], high[bulk], values[bulk])

        added = iter(bulk.tolist())
        return [
            text
            for text, match in zip(definitions, matches, strict=True)
            if match is None or not next(added)
        ]

    def _pairs_held(
        self, definitions: list[str], matches: list[re.Match[str] | None]
    ) -> set[tuple[str, int, int]]:
        """The pairs whose conductors go one by one: met before, or one given by an expression."""
        held = set(self._conductor_sums) | set(self._conductor_formula_idx)
        for text, match in zip(definitions, matches, strict=True):
            if match is None:
                head = _GL_RE.match(text) or _GR_RE.match(text)
                if head is not None:
                    n1, n2 = int(head.group(1)), int(head.group(2))
                    held.add((text[:2], min(n1, n2), max(n1, n2)))
        return held

    def _add_conductor_groups(
        self, kinds: np.ndarray, low: np.ndarray, high: np.ndarray, values: np.ndarray
    ) -> None:
        """Add conductors of pairs met for the first time: each pair gets their sum."""
        if values.size == 0:
            return
        radiative = kinds == "GR"
        order = np.lexsort((high, low, radiative))
        radiative, low, high, values = radiative[order], low[order], high[order], values[order]
        starts = np.flatnonzero(
            np.r_[True, (np.diff(low) != 0) | (np.diff(high) != 0) | (np.diff(radiative) != 0)]
        )
        counts = np.diff(np.r_[starts, values.size])
        group_kind = np.where(radiative[starts], "GR", "GL").tolist()
        group_low, group_high = low[starts].tolist(), high[starts].tolist()
        keys = list(zip(group_kind, group_low, group_high, strict=True))
        totals = values[starts] + 0.0
        # A pair of parallel conductors keeps each, in order (the sort is
        # stable), and their sum is made in that order, as one by one: numpy's
        # reduction adds in another order, which can change the last bit. One
        # of a single conductor is its sum (see _parts).
        for k in np.flatnonzero(counts > 1).tolist():
            start = int(starts[k])
            parts = values[start : start + int(counts[k])].tolist()
            total = 0.0
            for part in parts:
                total += part
            totals[k] = total
            self._conductor_parts[keys[k]] = parts
            self._parallel_counts[keys[k]] = int(counts[k])
        self._conductor_sums.update(zip(keys, totals.tolist(), strict=True))
        for kind, mask in (("GL", ~radiative[starts]), ("GR", radiative[starts])):
            if np.any(mask):
                if kind == "GR":
                    self._radiative_read = True
                self._add_coupling_arrays(kind, low[starts][mask], high[starts][mask], totals[mask])

    def _report_parallel(self, source: str) -> None:
        """One info record for the parallel conductors ``source`` added."""
        summary = _parallel_summary(source, self._parallel_counts)
        if summary:
            self._diagnostics.info("DECK_PARALLEL_CONDUCTORS", summary)

    # ------------------------------------------- stubs for later phases

    def parse_events(self, text: str, subs: dict[str, str] | None = None) -> None:
        _ = subs
        self._block_texts["$EVENTS"] = text
        # The block is kept but nothing is built from it, and the method
        # returns None either way, so this record is the caller's only signal.
        self._diagnostics.warning(
            "DECK_BLOCK_NOT_APPLIED", "$EVENTS is not implemented yet; stored, not applied"
        )

    def parse_subroutines(self, text: str, subs: dict[str, str] | None = None) -> None:
        _ = subs
        self._translate_operations("$SUBROUTINES", text)

    def parse_initial(self, text: str, subs: dict[str, str] | None = None) -> None:
        _ = subs
        if self._initial_applied:
            # Applied already: translated for the script, not reported as lost.
            self._block_texts["$INITIAL"] = text
            self._translated_blocks["$INITIAL"] = translate_block("$INITIAL", text, tabs=self._tabs)
            return
        self._translate_operations("$INITIAL", text)

    def apply_initial(self, text: str) -> bool:
        """Apply a straight-line ``$INITIAL`` block to the model; return whether it was.

        Its assignments -- to node entities (``T12``, ``QI5``), conductors
        (``GL(1, 2)``, the first of the pair as in ESATAN-TMS; ``GL(1, 2, 2)``
        the second), user constants and control constants -- are evaluated in
        order with Fortran's arithmetic, a real literal without a ``D``
        exponent in single precision, as the solution program compiles them.
        ``CALL STATST('Nn', 'B')`` / ``'D'`` makes a node boundary or
        diffusive.  As in ESATAN-TMS, an entity whose data-block value is an
        expression keeps it (the expression is evaluated again before the
        solution, and wins); one whose value is a literal takes the
        assignment.  A user constant changed here reaches the formulas that
        read it.

        A block holding anything else -- control flow, another call, a label,
        a name the model does not know -- is not applied at all: a warning
        names the first statement in the way.  ``text`` is the block as
        written, with its ``D`` exponents.
        """
        try:
            changes = self._initial_changes(text)
        except (initial.InitialNotSupportedError, fortran.FortranError) as exc:
            self._diagnostics.warning(
                "DECK_INITIAL_NOT_APPLIED", f"$INITIAL not applied to the model: {exc}"
            )
            return False
        for change in changes:
            change()
        self._compute_constants()
        if changes and list(self._tmm.formulas.formulas):
            # Changed constants reach the formulas, as before the solution.
            self._tmm.formulas.apply_formulas()
        self._initial_applied = True
        self._diagnostics.info(
            "DECK_INITIAL_APPLIED",
            f"$INITIAL applied to the model; statements that change it: {len(changes)}",
        )
        return True

    def _compute_constants(self) -> None:
        """Compute again the constants that others give, as the first ``$VARIABLES1`` does."""
        params = self._tmm.parameters
        for name in self._derived_constants:
            try:
                value = self.constant_by_expression(name)
            except fortran.FortranError as exc:
                self._diagnostics.warning(
                    "DECK_CONSTANT_NOT_COMPUTED",
                    f"$CONSTANTS '{name}': not computed again after $INITIAL ({exc}); it keeps "
                    f"{params.get_parameter(name)}",
                )
                continue
            if value != params.get_parameter(name):
                params.set_parameter(name, value)
                if name in self._control:
                    self._control[name] = value

    def _initial_changes(self, text: str) -> list[Callable[[], object]]:
        """The model changes of a straight-line ``$INITIAL``, worked out before any is made.

        Every statement is evaluated against the model as the earlier ones
        left it (a shadow of the changes), so that a statement in the way
        raises before the model is touched.  Local constants, aliases and
        unit designators are read as in the data blocks.
        """
        shadow: dict[str, fortran.Value] = {}
        changes: list[Callable[[], object]] = []
        text = _apply_substitutions(text, self._locals)
        text = self._convert_designators(self._resolve_aliases(text))

        def name(identifier: str) -> fortran.Value:
            return shadow[identifier] if identifier in shadow else self._initial_name(identifier)

        def call(function: str, args: tuple[fortran.Value, ...]) -> fortran.Value:
            if function in ("GL", "GR"):
                key = _conductor_key(function, args)
                return shadow[key] if key in shadow else self._conductor_part(function, args)
            return self._element_value(function, args)

        for statement in initial.statements(text):
            parsed = initial.parse_statement(statement)
            if isinstance(parsed, initial.StatusChange):
                changes.append(self._status_change(statement, parsed))
                continue
            value = fortran.evaluate(parsed.expr, name, call, single_precision=True)
            target = initial.conductor(parsed.target)
            if target is not None:
                indices = (target.node1, target.node2, target.sequence)
                shadow[
                    _conductor_key(target.kind, tuple(fortran.Value("I", i) for i in indices))
                ] = value
                change = self._initial_conductor_change(statement, target, value)
            else:
                shadow[parsed.target] = value
                change = self._initial_change(statement, parsed.target, value)
            if change is not None:
                changes.append(change)
        return changes

    def _initial_name(self, name: str) -> fortran.Value:
        """The value of an identifier ``$INITIAL`` reads: a node entity or a constant."""
        value = self._control.get(name)
        if isinstance(value, int | float):
            return fortran.Value("I" if isinstance(value, int) else "R8", value)
        try:
            return self._entity_value(name)
        except fortran.FortranError as exc:
            raise initial.InitialNotSupportedError(str(exc)) from exc

    def _parts(self, key: tuple[str, int, int]) -> list[float | None]:
        """The conductors of a pair, in order (None for an expression).

        A pair of one conductor added with others in one insertion keeps no
        list of its own: its one conductor is its sum.
        """
        parts: list[float | None] | None = self._conductor_parts.get(key)
        if parts is None and key in self._conductor_sums and key not in self._conductor_formula_idx:
            parts = [self._conductor_sums[key]]
            self._conductor_parts[key] = parts
        return parts if parts is not None else []

    def _conductor_part(self, kind: str, args: tuple[fortran.Value, ...]) -> fortran.Value:
        """The value of one conductor of a pair, the first unless a sequence number says."""
        if len(args) not in (2, 3) or any(arg.kind != "I" for arg in args):
            msg = f"{kind}{tuple(a.value for a in args)}: not a conductor"
            raise initial.InitialNotSupportedError(msg)
        n1, n2, sequence = (int(a.value) for a in (*args, fortran.Value("I", 1))[:3])
        parts = self._parts((kind, min(n1, n2), max(n1, n2)))
        if not 1 <= sequence <= len(parts):
            msg = f"{kind}({n1},{n2}) has no conductor {sequence}"
            raise initial.InitialNotSupportedError(msg)
        part = parts[sequence - 1]
        if part is None:
            if len(parts) != 1:
                msg = f"{kind}({n1},{n2}): a conductor given by an expression beside others"
                raise initial.InitialNotSupportedError(msg)
            couplings = self._couplings(kind)
            return fortran.Value("R8", float(couplings.get_coupling_value(n1, n2)))
        return fortran.Value("R8", part)

    def _initial_conductor_change(
        self, statement: str, target: initial.Conductor, value: fortran.Value
    ) -> Callable[[], object] | None:
        """The change an assignment to one conductor of a pair makes, not made yet."""
        key = (target.kind, min(target.node1, target.node2), max(target.node1, target.node2))
        parts = self._parts(key)
        if not 1 <= target.sequence <= len(parts):
            msg = f"{statement!r}: the pair has no conductor {target.sequence}"
            raise initial.InitialNotSupportedError(msg)
        if parts[target.sequence - 1] is None:
            self._diagnostics.info(
                "DECK_INITIAL_OVERWRITTEN",
                f"{statement!r}: the conductor's data-block expression is evaluated again "
                "before the solution and wins, as in ESATAN-TMS",
            )
            return None
        if None in parts:
            msg = f"{statement!r}: another conductor of the pair is given by an expression"
            raise initial.InitialNotSupportedError(msg)
        if self._conductors_read.get(key, set()) - {target.sequence}:
            msg = f"{statement!r}: a data-block expression reads another conductor of the pair"
            raise initial.InitialNotSupportedError(msg)
        new_parts = list(parts)
        new_parts[target.sequence - 1] = float(value)
        total = float(sum(part for part in new_parts if part is not None))

        def change() -> None:
            self._conductor_parts[key] = new_parts
            self._couplings(target.kind).set_coupling_value(target.node1, target.node2, total)

        return change

    def _initial_change(
        self, statement: str, target: str, value: fortran.Value
    ) -> Callable[[], object] | None:
        """The change ``target = value`` makes to the model, not made yet."""
        entity = _INACTIVE_ENTITY_REF_RE.fullmatch(target)
        params = self._tmm.parameters
        if entity is not None and not params.contains(target):
            attr = ESATAN_NODE_ATTRS[entity.group(1).upper()]
            node = int(entity.group(2))
            number = float(value) + (self._tabs if attr == "T" else 0.0)
            if (entity.group(1).upper(), node) in self._formula_targets:
                self._diagnostics.info(
                    "DECK_INITIAL_OVERWRITTEN",
                    f"{statement!r}: the entity's data-block expression is evaluated again "
                    "before the solution and wins, as in ESATAN-TMS",
                )
                return None
            if self._tmm.nodes.is_node(node):
                return partial(getattr(self._tmm.nodes, "set_" + attr), node, number)
            if node in self._inactive_nodes:
                return partial(setattr, self._inactive_nodes[node], attr, number)
            msg = f"{statement!r}: node {node} is not in the model"
            raise initial.InitialNotSupportedError(msg)
        return self._initial_constant(statement, target, value)

    def _initial_constant(
        self, statement: str, target: str, value: fortran.Value
    ) -> Callable[[], object] | None:
        """The change ``target = value`` makes to a constant, not made yet."""
        params = self._tmm.parameters
        if target == "TABS":
            msg = f"{statement!r}: TABS would give the stored temperatures another meaning"
            raise initial.InitialNotSupportedError(msg)
        folded = self._folded_constants.intersection([target, *self.computed_from(target)])
        if folded:
            msg = f"{statement!r}: {min(folded)} is folded into the expressions that read it"
            raise initial.InitialNotSupportedError(msg)
        if target in self._derived_constants:
            self._diagnostics.info(
                "DECK_INITIAL_OVERWRITTEN",
                f"{statement!r}: the constant's expression is evaluated again before the "
                "solution and wins, as in ESATAN-TMS",
            )
            return None
        if target in self._control or target in control.CONTROL_NAMES:
            number = int(value.value) if value.kind == "I" else float(value)

            def change() -> None:
                self._control[target] = number
                if params.contains(target):
                    # The formulas that read it see the new value too.
                    params.set_parameter(target, float(number))

            return change
        if params.contains(target):
            current = params.get_parameter(target)
            if target in self._untyped_integers:
                return partial(params.set_parameter, target, float(int(value.value)))
            if isinstance(current, int) and not isinstance(current, bool):
                # Fortran assignment to an INTEGER truncates.
                return partial(params.set_parameter, target, int(value.value))
            if isinstance(current, float):
                return partial(params.set_parameter, target, float(value))
        msg = f"{statement!r}: {target} is not a node entity, conductor or constant of the model"
        raise initial.InitialNotSupportedError(msg)

    def _status_change(self, statement: str, parsed: initial.StatusChange) -> Callable[[], object]:
        nodes = self._tmm.nodes
        if not nodes.is_node(parsed.node):
            msg = f"{statement!r}: node {parsed.node} is not in the model"
            raise initial.InitialNotSupportedError(msg)
        node_type = pcc.NodeType.BOUNDARY if parsed.boundary else pcc.NodeType.DIFFUSIVE
        return partial(nodes.set_type, parsed.node, node_type)

    def _couplings(self, kind: str) -> Any:
        return self._tmm.conductive_couplings if kind == "GL" else self._tmm.radiative_couplings

    def parse_execution(self, text: str, subs: dict[str, str] | None = None) -> None:
        _ = subs
        self._translate_operations("$EXECUTION", text)

    def parse_variables1(self, text: str, subs: dict[str, str] | None = None) -> None:
        _ = subs
        self._translate_operations("$VARIABLES1", text)

    def parse_variables2(self, text: str, subs: dict[str, str] | None = None) -> None:
        _ = subs
        self._translate_operations("$VARIABLES2", text)

    def _translate_operations(self, block: str, text: str) -> None:
        """Keep and translate an operations block; say that it is not applied."""
        self._block_texts[block] = text
        self._translated_blocks[block] = translate_block(block, text, tabs=self._tabs)
        # A call of VFAC is applied when the view factors are read, and a TABS
        # sets the scale of the temperatures or has a warning of its own.
        applied = len(_VFAC_ALONE_RE.findall(text)) + len(_assignments("TABS", text))
        count = count_statements(text) - applied
        if count > 0:
            # The model is built without these statements (loads, boundary
            # temperatures, case switches...), so its results can differ.
            statements = "1 statement" if count == 1 else f"{count} statements"
            self._diagnostics.warning(
                "DECK_OPERATIONS_NOT_APPLIED",
                f"{block}: {statements} not applied to the model "
                "(translated to a Python sketch only)",
            )

    def parse_outputs(self, text: str, subs: dict[str, str] | None = None) -> None:
        _ = subs
        self._block_texts["$OUTPUTS"] = text
        # As for $EVENTS: stored, not applied, and nothing in the return value
        # says so.
        self._diagnostics.warning(
            "DECK_BLOCK_NOT_APPLIED", "$OUTPUTS is not implemented yet; stored, not applied"
        )

    # -------------------------------------------------- internal helpers

    def _effective_subs(self, subs: dict[str, str] | None) -> dict[str, str]:
        return self._locals if subs is None else subs

    def _safe_constant_value(self, name: str, expr: str) -> float | int | None:
        """The value of a constant's expression, or None (reported).

        Literals only are folded in real arithmetic, as ESATAN-TMS's
        preprocessor does; an expression of constants follows Fortran 77,
        INTEGER constants dividing as integers.
        """
        # A definition may run over several lines.
        expr = " ".join(expr.split())
        try:
            return esatan_float(expr)
        except ValueError:
            pass
        try:
            if fortran.has_names(expr):
                self._note_literal_division(f"$CONSTANTS '{name}'", expr)
                value = fortran.evaluate(expr, self._constant_value, self._element_value).value
                if name.upper() != "TABS":
                    self._derived_constants[name] = expr
                    self._constant_links = None
                return value
            return safe_arithmetic(expr)
        except (SafeEvalError, fortran.FortranError) as exc:
            self._diagnostics.error(
                "DECK_CONSTANT_NOT_READ",
                f"$CONSTANTS '{name}': expression {expr!r} cannot be evaluated as a "
                f"plain constant ({exc}); skipped",
            )
            return None

    def _constant_value(self, name: str) -> fortran.Value:
        """A constant as a Fortran value: an INTEGER one is an integer.

        TABS and STEFAN are known with ESATAN-TMS's defaults when the file
        does not set them.
        """
        params = self._tmm.parameters
        if not params.contains(name) and name in control.DEFAULTS:
            return fortran.Value("R8", self._control_value(name))
        value = params.get_parameter(name) if params.contains(name) else None
        if isinstance(value, bool) or not isinstance(value, int | float):
            msg = f"{name} is not a numeric constant"
            raise fortran.FortranError(msg)
        if isinstance(value, int) or name in self._untyped_integers:
            return fortran.Value("I", int(value))
        return fortran.Value("R8", value)

    def _control_value(self, name: str) -> float:
        """The value of the control constant ``name`` of :data:`control.DEFAULTS`."""
        return self._tabs if name == "TABS" else control.DEFAULTS[name]

    def _entity_value(self, name: str) -> fortran.Value:
        """A constant or a node entity (``T5``, ``QI5``) as a Fortran value.

        A temperature is given in the model's unit, kelvin minus TABS, as the
        file's expressions read it.
        """
        try:
            return self._constant_value(name)
        except fortran.FortranError:
            pass
        match = _INACTIVE_ENTITY_REF_RE.fullmatch(name)
        if match is None:
            msg = f"{name} is neither a constant nor a node entity"
            raise fortran.FortranError(msg)
        entity, num = match.group(1).upper(), int(match.group(2))
        attr = ESATAN_NODE_ATTRS[entity]
        labels = self._joined.flat_labels if self._joined is not None else {}
        placed = _placed(num, labels)
        inactive = self._inactive_nodes.get(num, self._inactive_nodes.get(placed))
        key = num if self._tmm.nodes.is_node(num) else node_keys.parse(self._tmm, str(placed))
        if key is not None and node_keys.is_node(self._tmm, key):
            value = node_keys.get(self._tmm.nodes, attr, key)
        elif inactive is not None:
            value = float(getattr(inactive, attr))
        else:
            msg = f"{name}: node {num} is not defined"
            raise fortran.FortranError(msg)
        return fortran.Value("R8", value - self._tabs if attr == "T" else value)

    def initial_temperatures(
        self,
        given: Collection[int | str] = (),
        element: Callable[[str, tuple[int, ...]], object] | None = None,
    ) -> dict[int | str, float]:
        """The initial temperatures [K] given by an expression, with the constants of now.

        By node, a number or ``"panel:3"``: those of the nodes that are not
        boundary ones, for which the expression of ``T`` is a starting value.
        ESATAN-TMS computes them when the first solution starts, from what the
        operations blocks have made of the constants by then, and not for a
        node a block has given a temperature: those are ``given``, and keep it.
        ``element`` gives the present value of an array's element, by default
        the file's.
        """
        labels = self._joined.flat_labels if self._joined is not None else {}
        kept = {num for num in self._initial_temperature_exprs if _placed(num, labels) in given}
        found: dict[int | str, float] = {}
        for num in self._initial_temperature_exprs:
            if num not in kept:
                with contextlib.suppress(fortran.FortranError):  # Reported at reading.
                    value = self._initial_temperature(num, kept, element)
                    found[_placed(num, labels)] = value + self._tabs
        return found

    def temperature_by_expression(
        self,
        node: int | str,
        element: Callable[[str, tuple[int, ...]], object] | None = None,
    ) -> float:
        """The expression [K] of one of :meth:`initial_temperatures`, with all the values of now.

        What ESATAN-TMS gives the node while an operations block has made it a
        boundary.
        """
        labels = self._joined.flat_labels if self._joined is not None else {}
        nums = self._initial_temperature_exprs
        num = next(num for num in nums if _placed(num, labels) == node)
        return self._initial_temperature(num, nums, element) + self._tabs

    def _initial_temperature(
        self,
        num: int,
        given: Collection[int] = (),
        element: Callable[[str, tuple[int, ...]], object] | None = None,
    ) -> float:
        """The expression of ``T`` of node ``num``, in the model's unit.

        What it reads that has an expression too is computed first, whatever
        the order in the file.
        """
        written, folded = self._initial_temperature_exprs[num]
        under_way: set[tuple[str, int]] = {("T", num)}

        def element_of(name: str, args: tuple[fortran.Value, ...]) -> fortran.Value:
            deck = self._element_value(name, args)
            if element is not None:
                now = element(name, tuple(int(arg.value) for arg in args))
                if isinstance(now, int | float):
                    return fortran.Value(deck.kind, now)
            return deck

        def value_of(name: str) -> fortran.Value:
            match = _INACTIVE_ENTITY_REF_RE.fullmatch(name)
            entity = (match.group(1).upper(), int(match.group(2))) if match is not None else None
            expr = self._node_expressions.get(entity) if entity is not None else None
            if entity is None or expr is None or (entity[0] == "T" and entity[1] in given):
                return self._entity_value(name)
            if entity in under_way:
                msg = f"{name} is given by an expression that reads itself"
                raise fortran.FortranError(msg)
            under_way.add(entity)
            try:
                value = float(fortran.evaluate(expr, value_of, element_of))
            except fortran.FortranError:
                return self._entity_value(name)  # An interpolation, say: what the node holds.
            finally:
                under_way.discard(entity)
            return fortran.Value("R8", value)

        try:
            return float(fortran.evaluate(written, value_of, element_of))
        except fortran.FortranError as exc:
            try:
                return float(fortran.evaluate(folded, value_of))
            except fortran.FortranError:
                raise exc from None  # What the file wrote says why.

    @property
    def node_expressions(self) -> list[tuple[str, int | str]]:
        """The nodes' entities given by an expression, in the order of the file.

        ``("QI", 3)``, or ``("QI", "panel:3")`` of a submodel's node.
        """
        labels = self._joined.flat_labels if self._joined is not None else {}
        found = [(kind, num, _placed(num, labels)) for kind, num in self._node_expressions]
        out = self._inactive_nodes
        return [(kind, node) for kind, num, node in found if num not in out and node not in out]

    @property
    def fixed_entities(self) -> dict[tuple[int | str, ...], float]:
        """The entities given by an expression that is one number for the whole run.

        That of an expression whose only names are INTEGER constants, which are
        read into it: ``("QI", 3)`` or ``("GL", 1, "panel:3")`` -> its value
        (kelvin for a temperature).  ESATAN-TMS assigns them again during the
        solution, as it does the ones with a formula of the model.
        """
        labels = self._joined.flat_labels if self._joined is not None else {}
        found: dict[tuple[int | str, ...], float] = {
            (kind, _placed(num, labels)): value
            for (kind, num), value in self._fixed_nodes.items()
            if num not in self._inactive_nodes and _placed(num, labels) not in self._inactive_nodes
        }
        for kind, n1, n2 in self._fixed_conductors:
            if (kind, n1, n2) not in self._conductor_formula_idx:
                pair = (_placed(n1, labels), _placed(n2, labels))
                if not any(end in self._inactive_nodes for end in (n1, n2, *pair)):
                    found[(kind, *pair)] = self._conductor_sums[(kind, n1, n2)]
        return found

    @property
    def conductor_models(self) -> dict[tuple[int | str, ...], str]:
        """The submodel that defines a conductor, where its nodes are not both of it.

        ``("GL", "panel:1", "panel:2")`` -> ``""`` for one that the main model
        defines between two nodes of a submodel.  Of parallel conductors that
        several models define, the model of the one given by an expression.
        """
        found: dict[tuple[int | str, ...], str] = self._by_placed_pair("conductor_models")
        for pair, models in self._expression_models().items():
            found[pair] = models[-1]
        return found

    @property
    def shared_conductors(self) -> set[tuple[int | str, ...]]:
        """The pairs of nodes with conductors that several models give by an expression."""
        return {pair for pair, models in self._expression_models().items() if len(models) > 1}

    def _expression_models(self) -> dict[tuple[int | str, ...], list[str]]:
        """The models that give by an expression one of the conductors that several define."""
        found: dict[tuple[int | str, ...], list[str]] = {}
        parts: Any = self._conductor_parts
        for pair, models in self._by_placed_pair("shared_conductors").items():
            given = zip(models, parts.get(pair, ()), strict=False)
            by_expression = dict.fromkeys(model for model, value in given if value is None)
            if by_expression:
                found[pair] = list(by_expression)
        return found

    def _by_placed_pair(self, name: str) -> dict[tuple[int | str, ...], Any]:
        """What the text of the submodels says of some conductors, by their nodes in the model."""
        if self._joined is None:
            return {}
        labels = self._joined.flat_labels
        return {
            (kind, _placed(n1, labels), _placed(n2, labels)): value
            for (kind, n1, n2), value in getattr(self._joined, name).items()
            if not any(
                end in self._inactive_nodes
                for end in (n1, n2, _placed(n1, labels), _placed(n2, labels))
            )
        }

    def _compute_initial_temperatures(self) -> None:
        """Set the D-node temperatures given by an expression, once.

        ESATAN-TMS takes such a temperature as the node's initial value and
        does not re-evaluate it, unlike the other entities' expressions.
        """
        nodes = self._tmm.nodes
        for num, (_, expr) in self._initial_temperature_exprs.items():
            if num in self._written_temperatures:
                continue
            try:
                written = self._initial_temperature(num)
            except fortran.FortranError as exc:
                self._diagnostics.error(
                    "DECK_FORMULA_NOT_BUILT",
                    f"T{num} = {expr!r}: the initial temperature cannot be computed ({exc}); "
                    "left at its default",
                )
                continue
            value = written + self._tabs
            self._written_temperatures[num] = written
            if num in self._inactive_nodes:
                self._inactive_nodes[num].T = value
            else:
                nodes.set_T(num, value)
            self._initial_temps[num] = value

    def _integer_constant(self, name: str) -> int | None:
        """The value of an INTEGER user constant, or None."""
        params = self._tmm.parameters
        value = params.get_parameter(name) if params.contains(name) else None
        if name in self._untyped_integers and isinstance(value, int | float):
            return int(value)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def _note_literal_division(self, label: str, expr: str) -> None:
        """Note an integer division of literals beside a name, which truncates here.

        ESATAN-TMS compiles an expression that reads a name, so ``K + 1 / 2``
        is taken to add 0, as compiled Fortran does; no ESATAN-TMS run has
        settled it (an info record).
        """
        if fortran.truncating_literal_division(expr):
            self._diagnostics.info(
                "DECK_LITERAL_INTEGER_DIVISION",
                f"{label}: {expr!r} divides integer literals beside a name; read with "
                "Fortran's integer division, as compiled",
            )

    def _fold_integers(self, label: str, expr: str) -> str:
        """``expr`` with its integer parts folded, for the core's real-valued formulas.

        ESATAN-TMS computes a data-block expression that reads an INTEGER
        constant or an element of an INTEGER array with Fortran's integer
        division; the core's formulas compute in doubles and take no integer
        parameter, so those parts are folded into their values here (an info
        diagnostic names the constants).  An INTEGER constant written without
        a type is a real parameter of the model: it is folded only where a
        division or a power may truncate, and stays a name elsewhere, so that
        the formula follows it.  The elements of the other numeric
        arrays then enter by value.  An expression of literals only is left to
        real arithmetic.
        """
        if not fortran.has_names(expr):
            return expr
        self._note_literal_division(label, expr)
        folded, names = fortran.fold_integers(
            expr, self._integer_constant, self._integer_element, self._untyped_integers
        )
        if names:
            self._folded_constants.update(names)
            self._diagnostics.info(
                "DECK_INTEGER_FOLDED",
                f"{label}: the INTEGER constants {sorted(names)} are folded into the "
                "expression at reading",
            )
        return self._inline_array_elements(label, folded)

    def _integer_element(self, name: str, indices: tuple[int, ...]) -> int | None:
        """The element of an INTEGER array, or None."""
        array = self._array_definitions.get(name)
        if array is None or array.type != "INTEGER":
            return None
        try:
            element = array.element(indices)
        except deck_arrays.ArrayDefinitionError:
            return None
        return element if isinstance(element, int) else None

    def _element_value(self, name: str, args: tuple[fortran.Value, ...]) -> fortran.Value:
        """An array element as a Fortran value, for :func:`fortran.evaluate`."""
        array = self._array_definitions.get(name)
        if array is None or array.type == "CHARACTER":
            msg = f"{name}(...) is not an element of a numeric array"
            raise fortran.FortranError(msg)
        if any(arg.kind != "I" for arg in args):
            msg = f"{name}: an index is not an integer"
            raise fortran.FortranError(msg)
        try:
            element = array.element(tuple(int(arg.value) for arg in args))
        except deck_arrays.ArrayDefinitionError as exc:
            raise fortran.FortranError(str(exc)) from exc
        if element is None or isinstance(element, str):
            msg = f"{name}{tuple(int(a.value) for a in args)} is undefined"
            raise fortran.FortranError(msg)
        return fortran.Value("I" if array.type == "INTEGER" else "R8", element)

    def _inline_array_elements(self, label: str, expr: str) -> str:
        """``expr`` with every element of a numeric array replaced by its value.

        ``KVEC(2)`` and ``CX(1, 3)`` -- indices made of integers and INTEGER
        constants -- read the array as written: the operations blocks that
        could change it are not applied either.  An element out of bounds or
        undefined is an error diagnostic and is left as written.
        """
        if not self._array_definitions:
            return expr

        def value(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in self._array_definitions:
                return match.group(0)
            try:
                element = fortran.evaluate(
                    match.group(0), self._constant_value, self._element_value
                )
            except fortran.FortranError as exc:
                self._diagnostics.error(
                    "DECK_ARRAY_ELEMENT", f"{label}: {match.group(0)}: {exc}; left as written"
                )
                return match.group(0)
            number = float(element.value)
            return f"({number!r})" if number < 0 else repr(number)

        # Innermost first, so an index may itself be an element.
        for _ in range(_MAX_ELEMENT_NESTING):
            replaced = map_outside_strings(expr, lambda s: _ARRAY_ELEMENT_RE.sub(value, s))
            if replaced == expr:
                break
            expr = replaced
        return expr

    @staticmethod
    def _split_by_type_header(text: str, default: str = "REAL") -> list[tuple[str, str]]:
        """Split text into ``[(type_name, section_text), ...]`` chunks."""
        positions = list(_TYPE_HEADER_RE.finditer(text))
        if not positions:
            return [(default, text)]
        result: list[tuple[str, str]] = []
        # Anything before the first header gets the default type.
        if positions[0].start() > 0:
            head = text[: positions[0].start()].strip()
            if head:
                result.append((default, head))
        for i, match in enumerate(positions):
            type_name = match.group(1).upper()
            start = match.end()
            end = positions[i + 1].start() if i + 1 < len(positions) else len(text)
            result.append((type_name, text[start:end]))
        return result

    def _parse_one_node(self, definition: str) -> None:
        text = definition.strip()
        if not text:
            return
        head_match = _NODE_HEAD_RE.match(text)
        if head_match is None:
            fluid = _FLUID_NODE_HEAD_RE.match(text)
            if fluid is not None:
                number = int(fluid.group(2))
                self._fluid_nodes.add(number)
                self._diagnostics.error(
                    "DECK_FLUID_NODE",
                    f"{fluid.group(1)}{number}: fluid nodes are not supported; dropped, with "
                    "the conductors that reach it",
                )
                return
            self._diagnostics.error(
                "DECK_NODE_NOT_READ", f"$NODES: cannot parse node head in {text[:60]!r}; skipped"
            )
            return
        prefix = head_match.group(1).upper()
        node_num = int(head_match.group(2))

        rest = text[head_match.end() :]
        # Detect supernode merge syntax: "= A:5 + B:12" or any colon path. A
        # colon inside the label is not one ('<model>:<shell>').
        if ":" in text and ":" in _without_strings(text):
            self._diagnostics.error(
                "DECK_SUBMODEL_REFERENCE",
                f"$NODES: {text[:60]!r} names a submodel the file does not define; skipped",
            )
            return

        if self._tmm.nodes.is_node(node_num) or node_num in self._inactive_nodes:
            self._diagnostics.error(
                "DECK_REPEATED_NODE",
                f"{prefix}{node_num}: defined twice, which ESATAN-TMS refuses; the first "
                "definition is kept",
            )
            return
        node = pcc.tmm.Node(node_num)
        if prefix == "B":
            node.type = pcc.NodeType.BOUNDARY
        if head_match.group(3) is not None:
            self._node_labels[node_num] = head_match.group(3).replace("''", "'")

        pending = len(self._pending_formulas)
        if "T" not in self._read_node_entities(node, rest):
            labels = self._joined.flat_labels if self._joined is not None else {}
            placed = labels.get(node_num)
            name = f"{prefix}{node_num}" if placed is None else f"node {placed}"
            self._diagnostics.error(
                "DECK_NODE_WITHOUT_TEMPERATURE",
                f"{name}: has no temperature, which ESATAN-TMS refuses; it stays "
                "at 0 K until it is given one",
            )
        if prefix == "X":
            self._keep_inactive(node, pending)
            return
        self._tmm.add_node(node)

    def _keep_inactive(self, node: Any, pending: int) -> None:
        """Keep an inactive node aside, without the formulas recorded for it since ``pending``.

        ESATAN-TMS leaves an inactive node out of the solution, while its
        entities may still be read; outside the network there is no entity a
        formula could set.
        """
        for formula in self._pending_formulas[pending:]:
            self._diagnostics.warning(
                "DECK_INACTIVE_FORMULA",
                f"{formula.label} = {formula.expr!r}: node {formula.node1} is inactive; the "
                "expression is not evaluated and the entity keeps its default",
            )
        del self._pending_formulas[pending:]
        self._inactive_nodes[node.node_num] = node
        self._diagnostics.info(
            "DECK_INACTIVE_NODE",
            f"X{node.node_num}: inactive, kept aside on reader.inactive_nodes, outside the network",
        )

    def _read_node_entities(self, node: Any, rest: str) -> set[str]:
        """Set the entities of a node definition, after its head, on ``node``.

        Returns the names of the entities the definition gives.
        """
        node_num = node.node_num
        assignments = _node_entity_assignments(node_num, rest, self._diagnostics)
        for attr_name, written in assignments:
            if attr_name in _INCIDENT_FLUXES:
                self._diagnostics.warning(
                    "DECK_INCIDENT_FLUX",
                    f"{attr_name}{node_num}: incident fluxes have no place in the model "
                    "(they do not enter the heat balance); dropped",
                )
                continue
            if attr_name not in ESATAN_NODE_ATTRS:
                self._diagnostics.error(
                    "DECK_UNKNOWN_ENTITY",
                    f"{attr_name}{node_num}: not a thermal-node entity the model holds; dropped",
                )
                continue
            python_attr = ESATAN_NODE_ATTRS[attr_name]
            # Per entity: a designator gives the unit of its own literal, and
            # the $MODEL unit applies only to a temperature that has none.
            expr = self._convert_designators(written)
            value = None
            if attr_name == "T" and expr == written:
                value = self._literal_temperature(node_num, expr)
            if value is None:
                value = self._resolve_node_attribute_value(
                    node_num, attr_name, expr, boundary=node.type == pcc.NodeType.BOUNDARY
                )
            if value is not None:
                if attr_name == "T":
                    # Written in the model's unit, stored in kelvin.
                    self._written_temperatures[node_num] = value
                    value += self._tabs
                    self._initial_temps[node_num] = value
                setattr(node, python_attr, value)
        return {attr_name for attr_name, _ in assignments}

    def _resolve_node_attribute_value(
        self,
        node_num: int,
        attr_name: str,
        expr: str,
        *,
        boundary: bool = False,
    ) -> float | None:
        """Return a numeric value for a node attribute, or ``None``.

        Pure numbers and constant arithmetic (the hot path) are returned
        directly.  Anything referencing a symbol is recorded as a pending
        formula (attached once the network is fully built) and ``None`` is
        returned so the attribute keeps its default until the formula is
        applied.  The temperature of a node that is not a ``boundary`` one is
        an initial value: its expression is computed once the nodes are read.
        """
        clean = expr.strip().rstrip(";").strip()
        if _NUMBER_RE.fullmatch(clean):
            # A number, the common case.
            return _literal_float(clean)
        if ("*" in clean or "/" in clean) and _PRODUCT_RE.fullmatch(clean):
            # Numbers multiplied and divided (constants with their values in):
            # what the way below gives, without its look for names.
            value = _product_value(clean)
            if value is not None:
                return value
        clean = sanitise_d_notation(clean)
        if clean.upper() == "U":
            # ESATAN-TMS's undefined value: the entity keeps its default here.
            # Area, optical and position entities do not enter the network's
            # solution (an info record); the others do (a warning).
            report = (
                self._diagnostics.info
                if attr_name in _GEOMETRIC_ENTITIES
                else self._diagnostics.warning
            )
            report(
                "DECK_UNDEFINED_VALUE", f"{attr_name}{node_num} = U (undefined): left at default"
            )
            return None
        initial = attr_name == "T" and not boundary
        names = () if initial else fortran.names(clean)
        self._node_formula_names.update(name.upper() for name in names)
        folded = self._fold_integers(f"{attr_name}{node_num}", clean)
        if folded != clean and (attr_name != "T" or boundary):
            # Still an expression for $INITIAL, which it wins over (folded
            # only for the core's formulas).
            self._formula_targets.add((attr_name, node_num))
        self._node_expressions[(attr_name, node_num)] = clean
        written, clean = clean, folded
        value = _arithmetic_value(clean)
        if initial and fortran.has_names(written):
            self._initial_temperature_exprs[node_num] = (written, clean)
            return None
        if value is not None:
            if fortran.has_names(written) and attr_name in FORMULA_ENTITY_ATTRS:
                kelvin = self._tabs if attr_name == "T" else 0.0
                self._fixed_nodes[(attr_name, node_num)] = value + kelvin
            return value
        if initial:
            self._initial_temperature_exprs[node_num] = (written, clean)
        elif attr_name in FORMULA_ENTITY_ATTRS:
            formula = self._in_user_temperatures(clean)
            if attr_name == "T" and self._tabs != 0.0:
                # The expression gives the temperature in the model's unit.
                formula = f"({formula}) + {self._tabs!r}"
            self._pending_formulas.append(_PendingFormula(formula, attr_name, node_num))
        else:
            self._diagnostics.error(
                "DECK_FORMULA_NOT_BUILT",
                f"{attr_name}{node_num}: attribute {attr_name!r} cannot carry a "
                f"formula ({clean!r}); no formula attached",
            )
        return None

    def _parse_one_conductor(
        self,
        definition: str,
        wanted: set[str],
    ) -> None:
        text = definition.strip()
        if not text:
            return

        # Most conductors of a deck are a number: one match reads them.
        literal = _LITERAL_CONDUCTOR_RE.fullmatch(text)
        if literal is not None:
            kind, first, second, expr = literal.groups()
            n1, n2 = int(first), int(second)
        else:
            match = _GL_RE.match(text) or _GR_RE.match(text) or _GF_RE.match(text)
            if match is None:
                self._report_unread_conductor(text)
                return
            kind = text[:2]
            n1, n2, expr = int(match.group(1)), int(match.group(2)), match.group(3)

        label = f"{kind}({n1},{n2})"
        if kind not in wanted:
            self._diagnostics.info(
                "DECK_CONDUCTOR_TYPE_FILTER", f"{label}: left out by conductor_type"
            )
            return
        if self._reaches_unread_node(label, n1, n2):
            return

        value: float | None
        if literal is not None:
            written = clean_expr = expr
            value = _literal_float(expr)
        else:
            # Pure number or constant arithmetic -> set value directly.
            written = sanitise_d_notation(expr).rstrip(";").strip()
            clean_expr = self._fold_integers(label, written)
            value = _arithmetic_value(clean_expr)

        if n1 in self._inactive_nodes or n2 in self._inactive_nodes:
            # Out of the solution with its inactive node; kept as written.
            self._inactive_conductors.append((kind, n1, n2, clean_expr if value is None else value))
            self._diagnostics.info(
                "DECK_INACTIVE_CONDUCTOR",
                f"{kind}({n1},{n2}): reaches an inactive node; kept aside on "
                "reader.inactive_conductors",
            )
            return
        if value is None:
            clean_expr = self._in_user_temperatures(clean_expr)
        self._add_conductor(kind, n1, n2, clean_expr, value, expression=clean_expr != written)

    def _reaches_unread_node(self, label: str, n1: int, n2: int) -> bool:
        """Report a conductor to a fluid node or to an undefined one; whether it does."""
        if n1 in self._fluid_nodes or n2 in self._fluid_nodes:
            self._diagnostics.error("DECK_FLUID_NODE", f"{label}: reaches a fluid node; dropped")
            return True
        known = self._known_nodes
        if known is not None and n1 in known and n2 in known:
            return False
        undefined = [
            n
            for n in (n1, n2)
            if not (n in known if known is not None else self._tmm.nodes.is_node(n))
            and n not in self._inactive_nodes
        ]
        if undefined:
            self._diagnostics.error(
                "DECK_CONDUCTOR_UNKNOWN_NODE",
                f"{label}: node {undefined[0]} is not defined, which ESATAN-TMS refuses; dropped",
            )
        return bool(undefined)

    def _report_unread_conductor(self, text: str) -> None:
        """Report a ``$CONDUCTORS`` definition that is not a GL, GR or GF of two node numbers."""
        label = text.split("=", 1)[0].strip()[:40]
        other = _OTHER_COND_RE.match(text)
        kind = other.group(1).upper() if other is not None else ""
        if kind == "GV" and self._vfac_called():
            view_factor = _GV_RE.match(text)
            if view_factor is None:
                self._diagnostics.error(
                    "DECK_CONDUCTOR_NOT_READ", f"{label}: the node pair is not two node numbers"
                )
            else:
                n1, n2, expr = view_factor.groups()
                self._view_factors.append((int(n1), int(n2), expr.rstrip(";").strip()))
        elif kind == "GV":
            self._diagnostics.info(
                "DECK_GV_NO_VFAC",
                f"{label}: no operations block calls VFAC, so it carries no heat; dropped",
            )
        elif kind in ("M", "GP"):
            self._diagnostics.error(
                "DECK_FLUID_CONDUCTOR", f"{label}: fluid networks are not supported"
            )
        elif kind:
            self._diagnostics.error(
                "DECK_CONDUCTOR_NOT_READ",
                f"{label}: the node pair is not two node numbers (or it names a submodel "
                "the file does not define)",
            )
        else:
            self._diagnostics.error(
                "DECK_CONDUCTOR_NOT_READ", f"{label}: not a conductor definition"
            )

    def _in_user_temperatures(self, expr: str) -> str:
        """``expr`` with every node temperature ``Tn`` read in the model's unit.

        Node temperatures are stored in kelvin; an expression of the file reads
        them in the model's unit, which is kelvin minus TABS.  A user constant
        of the same name is left alone.
        """
        if self._tabs == 0.0:
            return expr
        params = self._tmm.parameters

        def user(match: re.Match[str]) -> str:
            name = match.group(0)
            return name if params.contains(name) else f"({name} - {self._tabs!r})"

        return _NODE_T_REF_RE.sub(user, expr)

    def _register_control_constants(self, exprs: Iterable[str]) -> None:
        """Add TABS and STEFAN as parameters, at their values, when ``exprs`` read them.

        ESATAN-TMS defines both whether or not the file sets them.
        """
        params = self._tmm.parameters
        for expr in exprs:
            for name in _CONTROL_REF_RE.findall(expr):
                if not params.contains(name):
                    params.add_parameter(name, self._control_value(name))

    def _vfac_called(self) -> bool:
        """Whether an operations block of the file calls VFAC."""
        return any(
            _VFAC_CALL_RE.search(self._block_texts.get(block, "")) for block in _OPERATIONS_BLOCKS
        )

    def _apply_vfac(self) -> None:
        """Turn the view factors (GV) into radiative conductors, as VFAC does.

        Every surface is a grey diffuse emitter and reflector of its node's
        area A and emissivity EPS.  A view factor given in one direction gives
        the other by reciprocity (A_i F_ij = A_j F_ji).  With reflections, the
        exchange factors are B = (I - F diag(1 - EPS))^-1 F diag(EPS), and
        GR(i, j) = A_i EPS_i B_ij for every pair that exchanges.  The model
        is read with them once: an emissivity changed by an operations block
        is not seen.
        """
        if not self._view_factors:
            return
        nodes = self._tmm.nodes
        pairs: list[tuple[int, int, float]] = []
        for n1, n2, expr in self._view_factors:
            label = f"GV({n1},{n2})"
            outside = [n for n in (n1, n2) if not nodes.is_node(n)]
            value = self._numeric_value(label, expr)
            if outside:
                self._diagnostics.error(
                    "DECK_GV_CONDUCTOR",
                    f"{label}: node {outside[0]} is not an active node of the model; dropped",
                )
            elif value is not None:
                pairs.append((n1, n2, value))
        numbers = sorted({n for n1, n2, _ in pairs for n in (n1, n2)})
        index = {number: k for k, number in enumerate(numbers)}
        area = np.array([float(nodes.get_a(n)) for n in numbers])
        eps = np.array([float(nodes.get_eps(n)) for n in numbers])
        if np.any(area <= 0.0):
            self._diagnostics.error(
                "DECK_GV_CONDUCTOR",
                "VFAC: a node with view factors has no area; no radiative conductor computed",
            )
            return
        view = np.zeros((len(numbers), len(numbers)))
        given = np.zeros(view.shape, dtype=bool)
        for n1, n2, value in pairs:
            view[index[n1], index[n2]] = value
            given[index[n1], index[n2]] = True
        rows, cols = np.nonzero(given & ~given.T)
        view[cols, rows] = area[rows] * view[rows, cols] / area[cols]
        exchange = np.linalg.solve(
            np.eye(len(numbers)) - view * (1.0 - eps)[None, :], view * eps[None, :]
        )
        conductance = area[:, None] * eps[:, None] * exchange
        conductance = 0.5 * (conductance + conductance.T)
        first, second = np.nonzero(np.triu(conductance, k=1) > 0.0)
        for a, b in zip(first.tolist(), second.tolist(), strict=True):
            value = float(conductance[a, b])
            self._add_conductor("GR", numbers[a], numbers[b], repr(value), value)
        self._flush_couplings()
        self._diagnostics.info(
            "DECK_GV_VFAC",
            f"VFAC: {len(pairs)} view factors give {len(first)} radiative conductors, with "
            "the reflections",
        )

    def _numeric_value(self, label: str, expr: str) -> float | None:
        """The value of an expression of literals and constants, or None (reported)."""
        clean = " ".join(sanitise_d_notation(expr).split())
        try:
            if fortran.has_names(clean):
                return float(fortran.evaluate(clean, self._constant_value, self._element_value))
            return float(safe_arithmetic(clean))
        except (SafeEvalError, fortran.FortranError) as exc:
            self._diagnostics.error(
                "DECK_CONDUCTOR_NOT_READ", f"{label} = {expr!r} cannot be computed ({exc})"
            )
            return None

    def _add_conductor(
        self,
        kind: str,
        n1: int,
        n2: int,
        clean_expr: str,
        value: float | None,
        *,
        expression: bool = False,
        from_acd: bool = False,
    ) -> None:
        """Add one conductor, summed with any declared before for the pair.

        ``value`` is the conductor's number, or ``None`` when ``clean_expr``
        is symbolic; ``expression`` says that a number was an expression
        folded at reading.  ``from_acd`` marks a conductor of the analysis
        case definition file.
        """
        key = (kind, *_pair(kind, n1, n2))
        if expression and value is not None:
            self._fixed_conductors.add(key)
        idx = self._conductor_formula_idx.get(key)
        if idx is not None or key in self._conductor_sums:
            self._parallel_counts[key] = self._parallel_counts.get(key, 1) + 1
        # Each conductor of the pair, in order (None for an expression). As
        # in ESATAN-TMS, the file's conductors of a pair come before the deck's.
        parts = self._conductor_parts[key] = self._parts(key)
        part = None if expression else value
        position = self._acd_parts.get(key, 0) if from_acd else len(parts)
        if part is None:
            text = clean_expr if value is None else repr(value)
            before = parts[:position].count(None)
            self._conductor_expressions.setdefault(key, []).insert(before, text)
        parts.insert(position, part)
        if from_acd:
            self._acd_parts[key] = position + 1

        if value is not None:
            total = self._conductor_sums.get(key, 0.0) + value
            self._conductor_sums[key] = total
            # Also when the pair has a formula: the numeric sum stays as the
            # value if that formula cannot be created.
            self._add_conductor_value(kind, n1, n2, total)
            if idx is not None:
                self._extend_pending_formula(idx, repr(value))
            return

        if idx is not None:
            self._extend_pending_formula(idx, clean_expr)
            return

        # Symbolic: create the coupling with a placeholder value and defer the
        # formula (the entity references this coupling, which must exist). The
        # formula sets the whole value, so it carries the numeric conductors
        # already declared for the pair.
        numeric = self._conductor_sums.get(key)
        if numeric is None:
            self._add_conductor_value(kind, n1, n2, 0.0)
        else:
            clean_expr = f"{numeric!r} + ({clean_expr})"
        self._conductor_formula_idx[key] = len(self._pending_formulas)
        self._pending_formulas.append(_PendingFormula(clean_expr, kind, n1, n2))

    def _extend_pending_formula(self, idx: int, term: str) -> None:
        """Add ``term`` to the pending conductor formula at ``idx``."""
        pending = self._pending_formulas[idx]
        self._pending_formulas[idx] = replace(pending, expr=f"({pending.expr}) + ({term})")

    def _add_conductor_value(
        self,
        kind: str,
        n1: int,
        n2: int,
        value: float,
    ) -> None:
        """Set the coupling of a pair; the model gets it at the next :meth:`_flush_couplings`."""
        if kind == "GR":
            self._radiative_read = True
        self._coupling_buffer[kind][_pair(kind, n1, n2)] = value

    def _flush_couplings(self) -> None:
        """Write the couplings set since the last flush into the model, one call per kind.

        A pair set again takes its last value, as ``add_coupling`` does.
        """
        for kind, buffer in self._coupling_buffer.items():
            if not buffer:
                continue
            pairs = np.array(list(buffer), dtype=np.int64)
            values = np.fromiter(buffer.values(), dtype=np.float64, count=len(buffer))
            buffer.clear()
            self._add_coupling_arrays(kind, pairs[:, 0], pairs[:, 1], values)

    def _add_coupling_arrays(
        self, kind: str, first: np.ndarray, second: np.ndarray, values: np.ndarray
    ) -> None:
        """Set couplings of one kind in the model in one call; report what it refuses.

        A GF goes from ``first`` (upstream) to ``second`` (downstream).
        """
        couplings: Any = {
            "GL": self._tmm.conductive_couplings,
            "GR": self._tmm.radiative_couplings,
            "GF": self._tmm.one_way_couplings,
        }[kind]
        report = couplings.add_couplings(
            np.ascontiguousarray(first, dtype=np.int64),
            np.ascontiguousarray(second, dtype=np.int64),
            np.ascontiguousarray(values, dtype=np.float64),
            pcc.tmm.CouplingMerge.OVERWRITE,
        )
        if report.rejected:
            self._diagnostics.error(
                "DECK_COUPLINGS_REJECTED",
                f"{kind}: {report.rejected} couplings refused by the model "
                f"({'; '.join(report.first_rejections)})",
            )

    def _apply_pending_formulas(self) -> None:
        """Attach deferred NODE/CONDUCTOR formulas now the network is built.

        Each non-numeric expression is handed to the pycanha-core formula
        engine via ``Formulas.create_formula(entity, expr)``, which parses it
        into an ``ExpressionFormula``:

        * parameter-only expressions (``k1*7.0+5.3``) -> kind ``PARAMETERS``
        * expressions referencing model entities (``3.0*C25``) -> kind ``ENTITIES``
        * the functions of Fortran 77 and ``TIMEM`` are written as the core
          names them (:mod:`pycanha.io.esatan.functions`);
        * the interpolation calls ``INTRP1``, ``NODFN1``, ``CNDFN1`` and
          ``INTRP2`` of order 1, the mean ``CNDFN3`` and the shorthands
          ``NODFNC`` / ``CNDFNC`` are first made calls of the model's tables
          (:mod:`pycanha.io.esatan.interpolation`);
        * other ESATAN intrinsics are rejected with ``ValueError``: an error
          record, and the entity is left without a formula.
        """
        self._flush_couplings()
        if not self._pending_formulas:
            return
        self._register_control_constants(pending.expr for pending in self._pending_formulas)
        network = self._tmm.network
        formulas = self._tmm.formulas
        attached = 0
        for pending in self._pending_formulas:
            if pending.node2 is None:
                self._formula_targets.add((pending.kind, pending.node1))
            try:
                entity = pending.entity(network)
            except Exception as exc:
                self._diagnostics.error(
                    "DECK_FORMULA_NOT_BUILT",
                    f"{pending.label}: could not build entity for {pending.expr!r} ({exc})",
                )
                continue
            if not self._argument_types_accepted(pending):
                continue
            try:
                expr = self._interpolations_in(self._conductors_in(pending), pending)
                expr = functions.for_the_core(expr)
            except (
                interpolation.InterpolationError,
                functions.FunctionError,
                _CircularConductorsError,
            ) as exc:
                self._diagnostics.error(
                    "DECK_FORMULA_NOT_BUILT",
                    f"{pending.label} = {pending.expr!r}: no formula attached ({exc})",
                )
                continue
            try:
                formula = formulas.create_formula(entity, self._inline_node_attributes(expr))
            except (ValueError, RuntimeError) as exc:
                # An ESATAN intrinsic, most often. TODO: GeneralFormula backend.
                self._diagnostics.error(
                    "DECK_FORMULA_NOT_BUILT",
                    f"{pending.label} = {pending.expr!r}: no formula attached ({exc})",
                )
                continue
            formulas.add_formula(formula)
            attached += 1

        if attached:
            try:
                formulas.apply_formulas()
            except Exception as exc:
                self._diagnostics.error(
                    "DECK_FORMULAS_NOT_APPLIED",
                    f"apply_formulas() failed after parsing ({exc}); call it manually "
                    "before solving",
                )

    def _conductors_in(self, pending: _PendingFormula) -> str:
        """The expression of ``pending`` with each conductor of a parallel pair on its own.

        ``GL(1, 2)`` is the first conductor of the pair and ``GL(1, 2, 2)`` the
        second, as in ESATAN-TMS, and the model's coupling is their sum.  In a
        pair of numbers one is that coupling less the others, so that it follows
        what a block gives it.  No block changes a pair with an expression: its
        numbers stand for themselves, and an expression for its text.
        """

        def alone(expr: str, inside: tuple[tuple[tuple[str, int, int], int], ...]) -> str:
            """``inside`` has the conductors whose expression this text is part of."""

            def one(match: re.Match[str]) -> str:
                kind = match.group(1).upper()
                key = (kind, *_pair(kind, int(match.group(2)), int(match.group(3))))
                parts = self._parts(key)
                number = int(match.group(4) or 1)
                if not 1 <= number <= len(parts):
                    return match.group(0)
                if len(parts) == 1:
                    return f"{kind}({match.group(2)},{match.group(3)})"
                part = parts[number - 1]
                if part is None:
                    if (key, number) in inside:
                        msg = f"{match.group(0)} is computed from itself"
                        raise _CircularConductorsError(msg)
                    text = self._conductor_expressions[key][parts[:number].count(None) - 1]
                    text = alone(text, (*inside, (key, number)))
                    # Its interpolations read the temperatures of its own nodes.
                    return f"({self._interpolations_in(text, _PendingFormula(text, *key))})"
                if None in parts:
                    return f"({part!r})"
                self._conductors_read.setdefault(key, set()).add(number)
                others = sum(p for k, p in enumerate(parts, start=1) if k != number and p)
                return f"({kind}({match.group(2)},{match.group(3)}) - ({float(others)!r}))"

            return _CONDUCTOR_REF_RE.sub(one, expr)

        return alone(pending.expr, ())

    def _inline_node_attributes(self, expr: str) -> str:
        """Replace ``A``/``ALP``/``EPS``/``FX``/``FY``/``FZ`` of a node by its value.

        The formula engine has entities for T, C, the heat sources and the
        conductors only. These geometric entities are fixed data in a deck,
        so their value can stand in for them; so is every entity of an
        inactive node, which is not in the network. A user constant of the
        same name is left alone.
        """
        nodes = self._tmm.nodes
        params = self._tmm.parameters

        def value(match: re.Match[str]) -> str:
            name = match.group(0)
            num = int(match.group(2))
            if params.contains(name) or not nodes.is_node(num):
                return name
            getter = getattr(nodes, "get_" + ESATAN_NODE_ATTRS[match.group(1).upper()])
            # In parentheses: a negative value must stay one operand (-0.5**2).
            return f"({float(getter(num))!r})"

        def inactive(match: re.Match[str]) -> str:
            # Every entity of an inactive node is fixed data: it is not solved.
            node = self._inactive_nodes.get(int(match.group(2)))
            if node is None or params.contains(match.group(0)):
                return match.group(0)
            entity = getattr(node, ESATAN_NODE_ATTRS[match.group(1).upper()])
            return f"({float(entity)!r})"

        return _NODE_ATTR_REF_RE.sub(value, _INACTIVE_ENTITY_REF_RE.sub(inactive, expr))

    # ------------------------------------------------- interpolation calls

    def _interpolations_in(self, expr: str, pending: _PendingFormula | None = None) -> str:
        """``expr`` with its interpolation calls made calls of the model's tables.

        See :mod:`pycanha.io.esatan.interpolation`; raises its
        ``InterpolationError`` for a call that cannot be made one.  ``pending``
        is the entity the expression gives, which the shorthands NODFNC and
        CNDFNC read their temperatures from.
        """
        if not interpolation.has_calls(expr):
            return expr
        return interpolation.rewrite_calls(expr, partial(self._table_call, pending=pending))

    def _shorthand_call(self, call: interpolation.Call, pending: _PendingFormula | None) -> str:
        """NODFNC(1, A, N) of a node entity, CNDFNC(1, A, N) / CNDFNC(3, A) of a GL, as a call.

        Made the call it stands for (NODFN1 at the node's temperature, CNDFN1
        or CNDFN3 between the conductor's two), which ESATAN-TMS writes for it.
        """
        try:
            kind = int(call.arguments[0])
        except ValueError:
            msg = f"{call.function}: the type {call.arguments[0]!r} is not an integer number"
            raise interpolation.InterpolationError(msg) from None
        node_function = call.function == "NODFNC"
        if pending is None or (pending.node2 is None) != node_function:
            where = "a node entity" if node_function else "a GL"
            msg = f"{call.function} is read in the expression of {where} only"
            raise interpolation.InterpolationError(msg)
        if not node_function and pending.kind != "GL":
            msg = "CNDFNC is read in the expression of a GL only"
            raise interpolation.InterpolationError(msg)
        temperatures = [self._in_user_temperatures(f"T{pending.node1}")]
        if pending.node2 is not None:
            temperatures.append(self._in_user_temperatures(f"T{pending.node2}"))
        arguments = call.arguments[1:]
        if kind == 1 and len(arguments) == 2:
            function = "NODFN1" if node_function else "CNDFN1"
            return self._table_call(interpolation.Call(function, (*temperatures, *arguments)))
        if kind == 3 and not node_function and len(arguments) == 1:
            return self._table_call(interpolation.Call("CNDFN3", (*temperatures, *arguments)))
        msg = f"{call.function} of type {kind} with {len(arguments)} more arguments is not read"
        raise interpolation.InterpolationError(msg)

    def _single_precision_literals(
        self, text: str, definition_re: re.Pattern[str], substitutions: dict[str, str]
    ) -> str:
        """``text`` with the REAL literals of its formulas at their single-precision value.

        A node or conductor value that reads a name -- a constant, a node
        entity, an array, a function -- is a formula of the Fortran program
        ESATAN-TMS builds, where a literal without a D exponent is a REAL (single
        precision) constant: in arithmetic with a double precision value it
        counts with its single-precision value (0.4 as 0.4000000059604645).  A
        value of literals only, local constants included (substituted as double
        precision literals), is computed in double precision, and so is a
        literal with a D exponent.  ``text`` is the block with its D exponents
        as written; ``definition_re`` finds its definitions (head, value).
        """
        if _REAL_LITERAL_RE.search(text) is None:
            return text
        locals_ = set(substitutions)

        def formula_names(value: str) -> bool:
            return any(
                name not in locals_
                and name.upper() not in _DEFINITION_WORDS
                and _NODE_HEAD_NAME_RE.fullmatch(name) is None
                for name in set(_NAME_TOKEN_RE.findall(_without_strings(value)))
            )

        if not formula_names(text):
            return text

        def rounded(value: str) -> str:
            if not formula_names(value):
                return value
            return map_outside_strings(value, lambda part: _REAL_LITERAL_RE.sub(_single, part))

        def definition(match: re.Match[str]) -> str:
            value = match.group("value")
            if definition_re is _CONDUCTOR_VALUE_RE:
                new = rounded(value)
            else:
                # The entities of a node, each its own value.
                fragments = _split_top_level(value, ",", keep_empty=True)
                parts = []
                for fragment in fragments:
                    entity, sign, written = fragment.partition("=")
                    if not sign:
                        # A value given by position.
                        entity, written = "", fragment
                    parts.append(f"{entity}{sign}{rounded(written)}")
                new = ",".join(parts) if parts != fragments else value
            return match.group("head") + new if new != value else match.group(0)

        return definition_re.sub(definition, text)

    def _find_argument_mismatches(self, raw: str) -> None:
        """Note the expressions that pass an interpolation function a value of another type.

        The interpolation functions take the values of their variables in
        double precision.  A REAL literal without a D exponent (``20.0``), an
        INTEGER one, an INTEGER constant, or an expression of only these, has
        another type; the compiled program reads its memory as a double
        precision number, so ESATAN-TMS does not interpolate at that value.
        The file is read as written here, before its D exponents are
        rewritten.  A REAL variable, constant or local, is double precision and
        is read correctly.  A literal such as ``20.0`` is read as practically
        zero, so a zero of any type is the zero written.
        """
        if not interpolation.has_calls(raw):
            return
        for keyword in ("$NODES", "$CONDUCTORS"):
            text = strip_data_comments(_block_as_written(raw, keyword))
            if not interpolation.has_calls(text):
                continue
            for definition in _split_top_level(self._resolve_aliases(text), ";"):
                if not interpolation.has_calls(definition):
                    continue
                for target, expr in self._written_expressions(keyword, definition):
                    passed = self._mismatched_argument(expr)
                    if passed is not None:
                        self._argument_mismatches.setdefault(target, passed)

    def _written_expressions(
        self, keyword: str, definition: str
    ) -> list[tuple[tuple[str, int, int | None], str]]:
        """The (target, expression) pairs of a definition as written."""
        if keyword == "$CONDUCTORS":
            match = _WRITTEN_CONDUCTOR_RE.match(definition)
            if match is None:
                return []
            kind, first, second, expr = match.groups()
            return [((kind, *_pair(kind, int(first), int(second))), expr)]
        head = _NODE_HEAD_RE.match(definition.strip())
        if head is None:
            return []
        node = int(head.group(2))
        rest = definition.strip()[head.end() :]
        # Its diagnostics are the read's, made already: a scratch collector.
        assignments = _node_entity_assignments(node, rest, DiagnosticCollector())
        return [((entity, node, None), expr) for entity, expr in assignments]

    def _mismatched_argument(self, expr: str) -> str | None:
        """What ``expr`` passes an interpolation function in another type, or None."""
        found: list[str] = []

        def check(call: interpolation.Call) -> str:
            for argument in interpolation.value_arguments(call):
                kind = self._written_kind(argument)
                if kind != "R8" and not _ZERO_LITERAL_RE.fullmatch(argument.strip()):
                    written = "REAL" if kind == "R4" else "INTEGER"
                    found.append(f"{call.function} is passed {argument} ({written})")
            # The call's own value is double precision.
            return "0.0D0"

        try:
            interpolation.rewrite_calls(expr, check)
        except interpolation.InterpolationError:
            return None  # reported when the formula is made
        return found[0] if found else None

    def _written_kind(self, text: str) -> str:
        """The Fortran type of a value as written: ``"I"``, ``"R4"`` or ``"R8"``.

        Fortran's mixed arithmetic takes the widest operand.  A literal with a
        D exponent is double precision, one with a decimal point or an E
        exponent single precision, one without either an integer.  A node
        entity, a REAL constant or local constant and an interpolation count
        as double precision (a REAL local is substituted as a double precision
        literal); an INTEGER constant or local and an element of an INTEGER
        array as integers.  A function of Fortran 77 has its own type (``REAL``,
        ``DBLE``) or that of its arguments (``SQRT``, ``MAX``).
        """
        kinds: set[str] = set()
        position = 0
        while (match := _KIND_TOKEN_RE.search(text, position)) is not None:
            position = match.end()
            number, name = match.group("number"), match.group("name")
            if match.group("call") is not None and name in functions.NAMES:
                kind = functions.result_kind(name)
                if kind is not None:
                    kinds.add(kind)
                    position = interpolation.closing(text, position - 1) + 1
            elif number is not None:
                exponent = match.group("exponent") or ""
                if exponent[:1] in ("D", "d"):
                    kinds.add("R8")
                elif exponent or "." in number:
                    kinds.add("R4")
                else:
                    kinds.add("I")
            elif name is not None:
                definition = _named(self._array_definitions, name)
                if match.group("call") is not None:
                    integer_array = definition is not None and definition.type == "INTEGER"
                    kinds.add("I" if integer_array else "R8")
                elif name in self._locals:
                    # Substituted as written: an INTEGER local as an integer
                    # literal, a REAL one as a double precision literal.
                    local = self._locals[name]
                    kinds.add("I" if local.lstrip("+-").isdigit() else "R8")
                else:
                    kinds.add("I" if self._integer_constant(name) is not None else "R8")
        if not kinds or "R8" in kinds:
            return "R8"
        return "R4" if "R4" in kinds else "I"

    def _argument_types_accepted(self, pending: _PendingFormula) -> bool:
        """Whether ``pending`` is made a formula, as ``argument_mismatch`` says for a mismatch."""
        target = (
            (pending.kind, pending.node1, None)
            if pending.node2 is None
            else (pending.kind, *_pair(pending.kind, pending.node1, pending.node2))
        )
        passed = self._argument_mismatches.get(target)
        if passed is None:
            return True
        if self._argument_mismatch == "refuse":
            self._diagnostics.error(
                "DECK_UNSUPPORTED_ARGUMENT",
                f"{pending.label}: {passed} where it takes double precision; the compiled "
                "program would read it as another type (a D exponent makes a double precision "
                "constant). No formula attached",
            )
            return False
        self._diagnostics.warning(
            "DECK_ARGUMENT_CONVERTED",
            f"{pending.label}: {passed}, converted to double precision (ESATAN-TMS reads it "
            "as another type)",
        )
        return True

    def _table_call(self, call: interpolation.Call, pending: _PendingFormula | None = None) -> str:
        """The calls of tables that compute one interpolation call."""
        if call.function in ("NODFNC", "CNDFNC"):
            return self._shorthand_call(call, pending)
        if call.function == "CNDFN3":
            # The mean between the two temperatures: a call with two arguments.
            first, second, name = call.arguments
            x, y = self._pairs_of(name)
            return f"{self._linear_table_of(name, x, y)}({first}, {second})"
        *arguments, name, order = call.arguments
        if call.function == "INTRP2":
            xs, ys, values = self._grid_of(name)
            self._check_order(call, order, 2)
            terms = [
                f"{values_table}({arguments[0]}) * {hat_table}({arguments[1]})"
                for values_table, hat_table in self._bilinear_tables_of(name, xs, ys, values)
            ]
            return "(" + " + ".join(terms) + ")"
        x, y = self._pairs_of(name)
        self._check_order(call, order, len(x) - 1)
        table = self._linear_table_of(name, x, y)
        if call.function == "CNDFN1":
            # At the mean of the two temperatures.
            return f"{table}((({arguments[0]}) + ({arguments[1]})) / 2.0)"
        return f"{table}({arguments[0]})"

    def _check_order(self, call: interpolation.Call, written: str, highest: int) -> None:
        """Refuse an order of interpolation other than 1 (linear).

        As ESATAN-TMS does, an order beyond the valid ones (0 to ``highest``)
        is taken as the nearest valid one, with an info record.
        """
        try:
            order = int(written)
        except ValueError:
            msg = f"{call.function}: the order {written!r} is not an integer number"
            raise interpolation.InterpolationError(msg) from None
        taken = min(max(order, 0), highest)
        if taken != order:
            self._diagnostics.info(
                "DECK_INTERPOLATION_ORDER",
                f"{call.function}(..., {order}): order {order} is out of range, taken as "
                f"{taken}, the nearest valid one",
            )
        if taken != 1:
            msg = f"{call.function}: interpolation of order {taken} is not read (order 1 only)"
            raise interpolation.InterpolationError(msg)

    def _pairs_of(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The x and y values of a $TABLE of one variable or a REAL array (2, n)."""
        table = _named(self._tables, name)
        if table is not None:
            if len(table.variables) != 1:
                msg = f"{name} is a $TABLE of {len(table.variables)} variables"
                raise interpolation.InterpolationError(msg)
            x, y = table.points[:, 0], table.points[:, 1]
        else:
            definition = _named(self._array_definitions, name)
            if definition is None or definition.type == "CHARACTER" or definition.dims[:1] != (2,):
                msg = f"{name} is neither a $TABLE of one variable nor a numeric array (2, n)"
                raise interpolation.InterpolationError(msg)
            rows = np.asarray(_named(self._arrays, name), dtype=np.float64)
            rows = rows[~np.isnan(rows).any(axis=1)]
            x, y = rows[:, 0], rows[:, 1]
        if len(x) < 2 or bool(np.any(np.diff(x) <= 0.0)):
            msg = f"{name}: two or more points with increasing x are needed"
            raise interpolation.InterpolationError(msg)
        return x, y

    def _grid_of(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The grid of a $TABLE of two variables (see ``interpolation.bilinear_grid``)."""
        table = _named(self._tables, name)
        if table is None or len(table.variables) != 2:
            msg = f"{name} is not a $TABLE of two variables"
            raise interpolation.InterpolationError(msg)
        xs, ys, values = interpolation.bilinear_grid(table.points)
        if len(xs) < 2 or len(ys) < 2:
            msg = f"{name}: two or more values of each variable are needed"
            raise interpolation.InterpolationError(msg)
        return xs, ys, values

    def _linear_table_of(self, name: str, x: np.ndarray, y: np.ndarray) -> str:
        """The model's table of an array of one variable, added at its first call."""
        table = self._linear_tables.get(name)
        if table is None:
            table = self._linear_tables[name] = self._add_table(name, x, y)
        return table

    def _bilinear_tables_of(
        self, name: str, xs: np.ndarray, ys: np.ndarray, values: np.ndarray
    ) -> list[tuple[str, str]]:
        """The (values in x, hat in y) tables of a $TABLE of two variables, one per y."""
        tables = self._bilinear_tables.get(name)
        if tables is None:
            tables = [
                (
                    self._add_table(f"{name}_G{j + 1}", xs, values[:, j]),
                    self._add_table(f"{name}_W{j + 1}", ys, np.eye(len(ys))[j]),
                )
                for j in range(len(ys))
            ]
            self._bilinear_tables[name] = tables
        return tables

    def _add_table(self, base: str, x: np.ndarray, y: np.ndarray) -> str:
        """Add a linear table, the end value outside its data, under a free name like ``base``."""
        params = self._tmm.parameters
        # Tables share the parameters' names, ignoring case.
        taken = {str(n).upper() for n in params.data} | {
            str(n).upper() for n in params.table_names()
        }
        name, suffix = base, 1
        while name.upper() in taken:
            suffix += 1
            name = f"{base}_{suffix}"
        table = pcc.tmm.LookupTable1D(
            np.ascontiguousarray(x, dtype=np.float64),
            np.ascontiguousarray(y, dtype=np.float64),
            pcc.tmm.InterpolationMethod.LINEAR,
            pcc.tmm.ExtrapolationMethod.CONSTANT,
        )
        try:
            params.add_table(name, table)
        except (ValueError, RuntimeError) as exc:
            msg = f"table {name!r} not added ({exc})"
            raise interpolation.InterpolationError(msg) from exc
        return name


# ---------------------------------------------------------- module helpers


def _placed(node: int | str, labels: dict[int, str]) -> int | str:
    """A node number of the one-model text as the node is once placed in its submodel."""
    return labels.get(node, node) if isinstance(node, int) else node


def _named[T](mapping: dict[str, T], name: str) -> T | None:
    """``mapping[name]``, the name compared without case when it is not there as written."""
    if name in mapping:
        return mapping[name]
    upper = name.upper()
    return next((value for key, value in mapping.items() if key.upper() == upper), None)


def _data_block_text(body: str) -> str:
    """The data blocks of a model body, in file order, without their comments.

    The title block and the operations blocks are free text or code, not data.
    """
    found = [
        match
        for match in _ANY_KEYWORD_RE.finditer(body)
        if match.group(1).upper() not in _SECTION_KEYWORDS and match.group(1).upper() != "$INCLUDE"
    ]
    parts = [
        body[match.start() : found[i + 1].start() if i + 1 < len(found) else len(body)]
        for i, match in enumerate(found)
        if match.group(1).upper() in _DATA_BLOCKS
    ]
    return strip_data_comments("\n".join(parts))


def _conductor_key(kind: str, args: tuple[fortran.Value, ...]) -> str:
    """``GL(1,2,1)``: one conductor of a pair, as ``$INITIAL`` keeps track of it."""
    numbers = [int(arg.value) for arg in args] + [1]
    n1, n2, sequence = numbers[0], numbers[1], numbers[2]
    return f"{kind}({min(n1, n2)},{max(n1, n2)},{sequence})"


def _refuse_copied_model(path: Path, uncommented: str) -> None:
    """Refuse a main model copied from elsewhere, which has no blocks of its own.

    It would be read as an empty model.
    """
    upper = uncommented.upper()
    if not any(f"${word}" in upper for word in ("ELEMENT", "EXTERNAL", "REPEAT", "VIRTUAL")):
        return
    implicit = _IMPLICIT_MODEL_RE.search(uncommented)
    if implicit is not None:
        msg = (
            f"{path.name}: ${implicit.group(1).upper()} defines the main model as a copy "
            "of another one, which has no blocks of its own here"
        )
        raise EsatanParseError(msg)


def _block_as_written(text: str, keyword: str) -> str:
    """The text of every ``keyword`` block of ``text``, joined, before any rewriting.

    A block ends at the next line whose first non-blank character is ``$``, as
    :meth:`ESATANReader._split_into_blocks` splits them.
    """
    start_re = re.compile(rf"^[ \t]*{re.escape(keyword)}\b[^\n]*\n?", re.MULTILINE | re.IGNORECASE)
    keyword_re = re.compile(r"^[ \t]*\$[A-Za-z]", re.MULTILINE)
    parts = []
    for match in start_re.finditer(text):
        end = keyword_re.search(text, match.end())
        parts.append(text[match.end() : end.start() if end else len(text)])
    return "\n".join(parts)


def _literal_float(text: str) -> float:
    """The value of a numeric literal, a Fortran D exponent allowed."""
    return float(text.replace("D", "e").replace("d", "e"))


def _product_value(expr: str) -> float | None:
    """The value of numbers multiplied and divided (``_PRODUCT_RE``); None for a quotient by zero.

    Left to right, as Python computes the same expression.
    """
    tokens = _PRODUCT_TOKEN_RE.findall(expr)
    value = _literal_float(tokens[0])
    for operator_, operand in zip(tokens[1::2], tokens[2::2], strict=True):
        number = _literal_float(operand)
        if operator_ == "/" and number == 0.0:
            return None
        value = value * number if operator_ == "*" else value / number
    return value


@lru_cache(maxsize=8192)
def _arithmetic_value(expr: str) -> float | None:
    """The value of a number or an expression of literals only, or None.

    A deck repeats such expressions (``9.5E-06 * 900.0 * 2700.0``), so each
    distinct one is evaluated once.
    """
    try:
        return esatan_float(expr)
    except ValueError:
        pass
    if _PRODUCT_RE.fullmatch(expr):
        return _product_value(expr)
    try:
        return safe_arithmetic(expr)
    except SafeEvalError:
        return None


def _single(match: re.Match[str]) -> str:
    """A REAL literal at its single-precision value, widened; an INTEGER one as written."""
    text = match.group(0)
    if "." not in text and "e" not in text and "E" not in text:
        return text
    value = float(np.float32(float(text)))
    return repr(value) if np.isfinite(value) else text


def _written_values(written: list[str]) -> np.ndarray:
    """The values of numbers, or of numbers multiplied and divided; NaN for a quotient by zero."""
    joined = "".join(written)
    products: dict[int, float | None] = {}
    if "*" in joined or "/" in joined:
        products = {
            i: _arithmetic_value(value)
            for i, value in enumerate(written)
            if "*" in value or "/" in value
        }
        written = list(written)
        for i in products:
            written[i] = "0"
    if "D" in joined or "d" in joined:
        written = [value.replace("D", "e").replace("d", "e") for value in written]
    values = np.fromiter(map(float, written), dtype=np.float64, count=len(written))
    for i, value in products.items():
        values[i] = np.nan if value is None else value
    return values


def _without_strings(text: str) -> str:
    """``text`` with the content of its quoted strings removed."""
    return STRING_RE.sub("''", text)


def _node_entity_assignments(
    node_num: int, rest: str, diagnostics: DiagnosticCollector
) -> list[tuple[str, str]]:
    """``(ENTITY, expression)`` pairs of a node definition after its head.

    Entities may be given by position, in ESATAN's order, until the first
    one given by name; the rest must be given by name (ESATAN User Manual,
    ``$NODES``): ``D4, 15.0, 3.0;`` is T = 15.0, C = 3.0.
    """
    assignments: list[tuple[str, str]] = []
    by_name = False
    fragments = _split_top_level(rest, ",", keep_empty=True)
    if fragments and not fragments[0]:
        # What precedes the comma after the head.
        fragments = fragments[1:]
    for position, raw_assignment in enumerate(fragments):
        if not raw_assignment:
            # Not legal; taken as "not given", so the later values keep
            # their positions.
            diagnostics.warning(
                "DECK_EMPTY_VALUE",
                f"$NODES: empty value at position {position + 1} in the definition "
                f"of node {node_num}; left unset",
            )
            continue
        if "=" in raw_assignment:
            by_name = True
            attr_text, expr = raw_assignment.split("=", 1)
            assignments.append((attr_text.strip().upper(), expr.strip()))
        elif not by_name and position < len(_POSITIONAL_NODE_ATTRS):
            assignments.append((_POSITIONAL_NODE_ATTRS[position], raw_assignment.strip()))
        else:
            diagnostics.error(
                "DECK_POSITIONAL_AFTER_NAMED",
                f"$NODES: value {raw_assignment.strip()!r} after an entity given by name "
                f"in the definition of node {node_num}; ignored",
            )
    return assignments


def _character_literal(expr: str) -> str | None:
    """``'text'`` -> ``text`` (a doubled quote is one quote); otherwise ``None``."""
    expr = expr.strip()
    if len(expr) >= 2 and expr[0] == expr[-1] == "'":
        return expr[1:-1].replace("''", "'")
    return None


def _local_text(value: fortran.Value | str) -> str:
    """The text that replaces a reference to a local constant."""
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return str(int(value.value)) if value.kind == "I" else repr(float(value.value))


def _checked_temperature_units(units: object) -> TemperatureUnits:
    """``units`` if it is a valid ``temperature_units``; raises ``ValueError`` otherwise."""
    if units == "auto":
        return "auto"
    if units == "C":
        return "C"
    if units == "K":
        return "K"
    if isinstance(units, int | float) and not isinstance(units, bool) and math.isfinite(units):
        return float(units)
    msg = f'temperature_units must be "auto", "C", "K" or a finite offset to kelvin, not {units!r}'
    raise ValueError(msg)


def _assignments(name: str, text: str) -> list[str]:
    """The expression of each assignment to the constant ``name`` in an operations block.

    ``200.0 + TABS`` reads it and does not count.
    """
    assignment = re.compile(rf"(?<![\w.]){name}\s*=(?!=)\s*([^;]+)", re.IGNORECASE)
    return [
        match.group(1).strip()
        for line in code_lines(text)
        for match in assignment.finditer(_without_strings(line))
    ]


def _number(expr: str) -> float | None:
    """The value of a constant expression, or ``None``."""
    try:
        return esatan_float(expr)
    except ValueError:
        pass
    try:
        return safe_arithmetic(expr)
    except SafeEvalError:
        return None


def _apply_substitutions(text: str, subs: dict[str, str]) -> str:
    """Every whole-word reference to a name of ``subs`` replaced by its value, in one pass.

    Character strings are left alone, and so is the exponent of a number
    (``1.E+2`` with a constant ``E``).  A value that is not an unsigned
    number or a string is put in parentheses unless it stands alone
    (``T = N;``, ``GL(N, 2)``, ``N[C]``), so ``2 * N`` and ``N ** 2`` keep
    their meaning when ``N`` is negative or an expression.
    """
    if not subs:
        return text
    # Longest first, so "Cp_Delrin_X" is not read as "Cp_Delrin". A string
    # matches first and is left as it is: one pass over the whole text.
    # The lookahead on the first characters lets the scan skip every other
    # position cheaply.
    names = list(subs)
    names.sort(key=len, reverse=True)
    first = re.escape("".join(sorted({name[0] for name in names} | {"'", '"'})))
    pattern = re.compile(
        f"(?=[{first}])(?:({STRING_RE.pattern})|"
        + r"\b(?<!\d\.)(?:"
        + "|".join(re.escape(n) for n in names)
        + r")\b)"
    )

    def value_of(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            return match.group(0)
        value = subs[match.group(0)]
        if _PLAIN_VALUE_RE.fullmatch(value):
            return value
        before = _neighbour(text, match.start() - 1, -1)
        after = _neighbour(text, match.end(), 1)
        if before in ("", "=", ",", "(") and after in ("", ",", ";", ")", "["):
            return value
        return f"({value})"

    return pattern.sub(value_of, text)


def _neighbour(text: str, index: int, step: int) -> str:
    """The first character from ``index`` on, going ``step``, that is not blank.

    A quote (the edge of a character string) and the edge of the text read
    as nothing.
    """
    while 0 <= index < len(text) and text[index].isspace():
        index += step
    if not 0 <= index < len(text) or text[index] in "'\"":
        return ""
    return text[index]


def _split_top_level(text: str, sep: str, *, keep_empty: bool = False) -> list[str]:
    """Split ``text`` on top-level occurrences of ``sep``, respecting parens and strings.

    A separator inside ``GL(1,2)`` or ``CNDFN1(...)`` does not split, and
    neither a separator nor a parenthesis inside a quoted string counts:
    ``D7 = 'PANEL;A(1', T = 0.0;`` is one definition.  Each fragment is
    stripped and empty fragments are dropped, unless ``keep_empty``.

    The text is cut at every separator, and a piece that leaves a string or
    a parenthesis open is joined to the next: the string methods do the
    scanning, so a block of many definitions costs little more than its
    length.
    """
    parts: list[str] = []
    pending = ""
    for piece in text.split(sep):
        pending = f"{pending}{sep}{piece}" if pending else piece
        if _is_closed(pending):
            parts.append(pending.strip())
            pending = ""
    if pending or not parts:
        parts.append(pending.strip())
    if keep_empty:
        return parts
    return [p for p in parts if p]


def _is_closed(text: str) -> bool:
    """Whether ``text`` closes every string and parenthesis it opens."""
    if "'" in text or '"' in text:
        text = STRING_RE.sub("", text)
        if "'" in text or '"' in text:
            return False
    return text.count("(") == text.count(")")


class _CircularConductorsError(ValueError):
    """A conductor of a parallel pair whose expression reads itself."""


def _pair(kind: str, n1: int, n2: int) -> tuple[int, int]:
    """The node pair a conductor is kept under: as written for a one-way GF, sorted otherwise."""
    if kind == "GF" or n1 <= n2:
        return n1, n2
    return n2, n1


def _parallel_counts(kind: str, pairs: np.ndarray) -> dict[tuple[str, int, int], int]:
    """Pairs (node numbers, ``(n, 2)``) given more than once -> how many times."""
    if pairs.size == 0:
        return {}
    ordered = np.sort(pairs, axis=1)
    unique, counts = np.unique(ordered, axis=0, return_counts=True)
    return {
        (kind, int(a), int(b)): int(c)
        for (a, b), c in zip(unique[counts > 1], counts[counts > 1], strict=True)
    }


def _parallel_summary(
    source: str,
    counts: Mapping[tuple[str, int, int], int] | Mapping[tuple[str, int | str, int | str], int],
) -> str:
    """One line on the parallel conductors added into one coupling ('' when none)."""
    if not counts:
        return ""
    shown = ", ".join(f"{k}({a},{b}) x{c}" for (k, a, b), c in list(counts.items())[:5])
    more = ", ..." if len(counts) > 5 else ""
    pairs = "1 node pair has" if len(counts) == 1 else f"{len(counts)} node pairs have"
    return f"{source}: {pairs} parallel conductors, added into one coupling each: {shown}{more}"


def _log_parallel_conductors(
    source: str, counts: Mapping[tuple[str, int | str, int | str], int]
) -> None:
    """One INFO record for the parallel conductors added into one coupling."""
    summary = _parallel_summary(source, counts)
    if summary:
        log.info(summary)
