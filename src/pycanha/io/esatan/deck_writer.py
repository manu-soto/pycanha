"""Write a thermal model as an ESATAN analysis file (``.d``).

:func:`write_analysis_file` is the inverse of
:meth:`~pycanha.io.ESATANReader.parse_analysis_file` where the file has a place for
what the model holds, and says so with a diagnostic where it has not.  Two decisions
shape the file:

* **A formula is the expression of its entity in a data block** (``QI = K * 2.0D0``)
  whenever the block can hold it: ESATAN evaluates it again during the solution, and
  the reader makes it a formula of the model again.  One that reads the time, calls a
  function of Fortran or, for a node of a submodel, reads something outside it is a
  statement of the main model's ``$VARIABLES1`` instead, which ESATAN and
  :func:`pycanha.io.esatan.run` evaluate as often; the reader alone keeps the value the
  data block has, that of now.
* **The order of the formulas is kept.**  ESATAN evaluates ``$VARIABLES1`` and then the
  expressions in the order of the data blocks, and pycanha its formulas in the order they
  were added.  A formula that reads what an earlier one gives has that one's expression
  written into it when the file would evaluate it too late.

Every number of an expression is written in double precision (``0.5D0``): ESATAN compiles
the expression, where ``0.5`` is a single-precision constant and ``1 / 2`` is zero.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple

import numpy as np
import pycanha_core as pcc

from pycanha.tmm import keys as node_keys

from .attributes import ESATAN_NODE_ATTRS
from .lang.diagnostics import DiagnosticCollector
from .ops.entities import CONTROL_CONSTANTS
from .ops.fortran_intrinsics import INTRINSICS
from .ops.ftypes import FType
from .ops.library_names import ESATAN_LIBRARY
from .submodels import _ENTITIES

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from numpy.typing import NDArray

    from pycanha.io.diagnostics import Diagnostic

__all__ = ["write_analysis_file"]

_ZERO_CELSIUS: Final = 273.15
_LARGEST_NUMBER: Final = 2**31 - 1
#: The entities of a node in the order they are written, by the core's name of each.
_NODE_ENTITIES: Final = {attr.upper(): name for name, attr in ESATAN_NODE_ATTRS.items()}
_KINDS: Final = ("GL", "GR", "GF")
#: The operations blocks, in the order ESATAN-TMS writes them.
_OPERATIONS: Final = (
    "$SUBROUTINES",
    "$INITIAL",
    "$EXECUTION",
    "$VARIABLES1",
    "$VARIABLES2",
    "$OUTPUTS",
)
#: The functions of a formula, as Fortran calls them.
_FUNCTIONS: Final = {
    **{name: name.upper() for name in ("exp", "log", "sqrt", "abs", "max", "min", "atan2")},
    **{name: name.upper() for name in ("sin", "cos", "tan", "asin", "acos", "atan")},
    **{name: name.upper() for name in ("sinh", "cosh", "tanh")},
    "ln": "LOG",
}
_MATHEMATICAL: Final = {"pi": math.pi, "E": math.e, "e": math.e}
#: What a constant or an array cannot be called.
_RESERVED: Final = frozenset(
    {
        *CONTROL_CONSTANTS,
        *ESATAN_LIBRARY,
        *(name.upper() for name in INTRINSICS),
        *("U", "SIZE", "DEFERRED", "CURRENT", "ONLY", "FUNCTION", "GENMOR"),
        *("IF", "THEN", "ELSE", "ENDIF", "DO", "FOR", "WHILE", "CALL", "GOTO", "RETURN", "END"),
    }
)
#: An entity of a node, its label (``L12``) or the node itself (``D12``).
_ENTITY_RE = re.compile(rf"(?:{'|'.join(_ENTITIES)}|[LDBX])\d+", re.IGNORECASE)
_LEGAL_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_NAME_RE = re.compile(r"[^\W\d]\w*")
#: What the expression of a formula is made of.
_WORD_RE = re.compile(
    r"\s*(?:(?P<pair>(?i:GL|GR|GF)\s*\([^(),]+,[^(),]+\))"
    r"|(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    r"|(?P<name>[^\W\d]\w*(?::\w+)*)"
    r"|(?P<sign>\*\*|[-+*/^(),]))"
)
#: How tightly the parts of a Fortran expression hold together.
_SUM, _PRODUCT, _POWER, _ATOM = range(4)
_OPERATORS: Final[dict[type[ast.operator], tuple[str, int]]] = {
    ast.Add: ("+", _SUM),
    ast.Sub: ("-", _SUM),
    ast.Mult: ("*", _PRODUCT),
    ast.Div: ("/", _PRODUCT),
}
#: The width of the lines, that of a Fortran 77 statement for those of the operations.
_WIDTH, _STATEMENT_WIDTH = 100, 72
#: The longest expression of an earlier formula that is written inside another.
_LONGEST_INSIDE: Final = 1000
#: What ESATAN-TMS takes, in characters: the name of a constant or an array, that of a
#: model, the label of a node and the text of a constant.
_LONGEST_NAME, _LONGEST_MODEL, _LONGEST_LABEL, _LONGEST_TEXT = 18, 24, 24, 132
#: The longest expression of a data block, without its blanks: ESATAN-TMS stops with one a
#: little longer, and takes a statement of $VARIABLES1 of any length.
_LONGEST_EXPRESSION: Final = 500


class _ElsewhereError(Exception):
    """This place of the file cannot hold the expression; another one can."""


class _TooLongError(Exception):
    """The expression is too long, for itself or for the formulas that it reads."""

    def __str__(self) -> str:
        return "is too long for a data block"


class _NoEquivalentError(Exception):
    """Nothing in an analysis file says the same as the expression."""


class _Place(NamedTuple):
    """An entity: its kind and the key of its node, or of its two in ascending order."""

    kind: str
    nodes: tuple[int, ...]


class _Scope(NamedTuple):
    """Where an expression is written: a model of the file, and a data block or not."""

    #: The submodel's place among those of the model, from 1; 0 for the main model.
    model: int
    in_data_block: bool
    #: When ESATAN evaluates it, against the others.
    order: tuple[int, ...]


@dataclass(frozen=True)
class _Formula:
    """An expression as a syntax tree whose names, ``w0``, ``w1``..., stand for ``words``."""

    tree: ast.expr
    words: tuple[str, ...]
    #: Its place in the order of the formulas.
    number: int

    def word(self, node: ast.Name) -> str:
        return self.words[int(node.id[1:])]


@dataclass(frozen=True)
class _Array:
    """A table of the parameters as an array of the file."""

    name: str
    points: NDArray[np.float64]
    #: Of one that repeats: its period, and what is added to the argument before.
    period: float = 0.0
    offset: float = 0.0


@dataclass
class _Model:
    """What is written of the main model or of a submodel."""

    name: str
    nodes: list[str] = field(default_factory=list)
    conductors: list[str] = field(default_factory=list)
    constants: dict[str, list[str]] = field(default_factory=dict)
    arrays: list[str] = field(default_factory=list)

    def data_blocks(self) -> Iterator[str]:
        yield from ("  $NODES", *self.nodes, "  $CONDUCTORS", *self.conductors, "  $CONSTANTS")
        for section, lines in self.constants.items():
            yield from (f"    {section}", *lines)
        yield "  $ARRAYS"
        if self.arrays:
            yield from ("    $REAL", *self.arrays)


def write_analysis_file(
    model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel,
    filepath: str | Path,
    *,
    name: str = "",
    labels: Mapping[int | str, str] | None = None,
    temperature_units: Literal["C", "K"] = "C",
    blocks: Mapping[str, str] | None = None,
    strict: bool = False,
    on_diagnostic: Callable[[Diagnostic], None] | None = None,
) -> DiagnosticCollector:
    """Write the thermal model as an ESATAN analysis file (``.d``), replacing the file.

    The nodes with their entities, the GL, GR and GF conductors, the parameters
    (constants), the tables (arrays), the formulas and the submodels are written so
    that :class:`~pycanha.io.ESATANReader` reads the same model back.  The model is not
    changed.  :doc:`/import_export/esatan_write` says how each one is written and what
    the file has no place for, which the returned collector reports.

    Parameters
    ----------
    model
        A :class:`~pycanha.ThermalModel` or its TMM.
    filepath
        The file.
    name
        The name after ``$MODEL``; by default the model's own.
    labels
        The label of each node, by its number (``"panel:3"`` in a submodel), as
        :attr:`ESATANReader.node_labels <pycanha.io.ESATANReader.node_labels>` gives
        them.  The model has none.
    temperature_units
        ``"C"`` writes the temperatures in degrees Celsius, as ESATAN takes them by
        default, and ``"K"`` in kelvin, with ``TABS = 0.0``.
    blocks
        The text of the operations blocks, by keyword: ``{"$EXECUTION": "      CALL
        SOLVFM"}``.  A ``$VARIABLES1`` goes after the statements that the formulas need.
    strict, on_diagnostic
        As in :class:`~pycanha.io.ESATANReader`: raise on the first diagnostic of
        severity ``unsupported`` or ``error``, and receive each one.

    Returns
    -------
    DiagnosticCollector
        What the file does not hold, or holds in another way.

    Raises
    ------
    ValueError
        If a node number is one that ESATAN does not take, or a keyword of ``blocks``
        is of no operations block.
    """
    if temperature_units not in ("C", "K"):
        msg = f"temperature_units must be 'C' or 'K', not {temperature_units!r}"
        raise ValueError(msg)
    given = {keyword.upper(): text for keyword, text in (blocks or {}).items()}
    unknown = sorted(given.keys() - {*_OPERATIONS})
    if unknown:
        msg = f"{', '.join(unknown)}: not an operations block ({', '.join(_OPERATIONS)})"
        raise ValueError(msg)
    target = Path(filepath)
    diagnostics = DiagnosticCollector(
        source=target.name,
        strict=strict,
        operation="Wrote ESATAN analysis file",
        on_diagnostic=on_diagnostic,
    )
    writer = _Writer(model, diagnostics, kelvin=temperature_units == "K")
    lines = writer.lines(name, labels or {}, given)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    diagnostics.report()
    return diagnostics


# --------------------------------------------------------------------------- text


def _real(value: float, exponent: str = "E") -> str:
    """The shortest text that gives ``value`` back; with ``"D"``, always with an exponent."""
    mantissa, _, power = repr(float(value)).partition("e")
    if "." not in mantissa:
        mantissa += ".0"
    if not power:
        return f"{mantissa}D0" if exponent == "D" else mantissa
    return f"{mantissa}{exponent}{int(power)}"


def _string(text: str) -> str:
    quoted = " ".join(text.splitlines()).replace("'", "''")
    return f"'{quoted}'"


def _length(text: str) -> int:
    """What a text counts for ESATAN-TMS: its bytes, each quote being two."""
    return len(_string(text).encode()) - 2


def _filled(items: Sequence[str], first: str, following: str) -> list[str]:
    """The items separated by commas, on lines of ``_WIDTH`` broken at blanks."""
    whole = first + ", ".join(items)
    if len(whole) <= _WIDTH:
        return [whole]
    lines, line = [], first
    for position, item in enumerate(items):
        comma = "," if position < len(items) - 1 else ""
        for word in ([item] if "'" in item else item.split(" ")) if item else ():
            if len(line) + len(word) >= _WIDTH and line.strip():
                lines.append(line.rstrip())
                line = following
            line += f"{word} "
        line = line.rstrip() + f"{comma} "
    return [*lines, line.rstrip()]


def _statement(text: str) -> list[str]:
    """A statement in fixed form: from column 7 to 72, a mark in column 6 of the next lines."""
    lines, start = [], "      "
    while len(start) + len(text) > _STATEMENT_WIDTH:
        room = _STATEMENT_WIDTH - len(start)
        # A word longer than a line goes on in the next one, at its column 7.
        end = text.rfind(" ", 0, room + 1)
        end = end if end > 0 else room
        lines.append(f"{start}{text[:end]}")
        text, start = text[end:], "     &"
    return [*lines, f"{start}{text}"]


@lru_cache(maxsize=4096)
def _tree(code: str) -> ast.expr:
    return ast.parse(code, mode="eval").body


def _parsed(expression: str, number: int) -> _Formula:
    """The expression of the formula with that place in their order."""
    code: list[str] = []
    words: list[str] = []
    text, position = expression.rstrip(), 0
    while position < len(text):
        found = _WORD_RE.match(text, position)
        if found is None:
            msg = f"{text[position:].strip()!r} is not read"
            raise _NoEquivalentError(msg)
        word = found.group(str(found.lastgroup))
        if found.lastgroup == "sign":
            code.append("**" if word == "^" else word)
        else:
            code.append(f"w{len(words)}")
            words.append(word)
        position = found.end()
    try:
        return _Formula(_tree(" ".join(code)), tuple(words), number)
    except SyntaxError as error:
        msg = "it is not read"
        raise _NoEquivalentError(msg) from error


def _place(entity: pcc.parameters.Entity) -> _Place:
    kind, first, second = entity.type.name, entity.key_1, entity.key_2
    if entity.node_count == 1:
        return _Place(kind, (first,))
    # Only a one-way conductor has a direction.
    return _Place(kind, (first, second) if kind == "GF" or first < second else (second, first))


def _array_of(name: str, table: pcc.tmm.LookupTable1D) -> _Array:
    """The table as points between which ESATAN interpolates linearly.

    A step becomes two points a billionth of the table's length apart, and the points
    of a table that repeats start at zero, as ``INTCY1`` takes them.
    """
    x, y = np.asarray(table.x, dtype=np.float64), np.asarray(table.y, dtype=np.float64)
    if len(x) == 1:
        x, y = np.append(x, x[0] + 1.0), np.append(y, y[0])
    if table.interpolation_method != pcc.tmm.InterpolationMethod.LINEAR:
        side = np.minimum(1e-9 * (x[-1] - x[0]), 1e-3 * np.diff(x))
        if table.interpolation_method == pcc.tmm.InterpolationMethod.NEAREST_UPPER:
            after = np.maximum(x[:-1] + side, np.nextafter(x[:-1], np.inf))
            x = np.concatenate(([x[0]], np.column_stack([after, x[1:]]).ravel()))
            y = np.concatenate(([y[0]], np.repeat(y[1:], 2)))
        else:
            before = np.minimum(x[1:] - side, np.nextafter(x[1:], -np.inf))
            x = np.concatenate((np.column_stack([x[:-1], before]).ravel(), [x[-1]]))
            y = np.concatenate((np.repeat(y[:-1], 2), [y[-1]]))
        # Between two numbers without another in the middle there is no point to add.
        kept = np.append(np.diff(x) > 0.0, True)
        x, y = x[kept], y[kept]
    if table.extrapolation_method != pcc.tmm.ExtrapolationMethod.PERIODIC:
        return _Array(name, np.column_stack([x, y]))
    period = float(x[-1] - x[0])
    return _Array(name, np.column_stack([x - x[0], y]), period, -float(x[0]) % period)


# ------------------------------------------------------------------------- writer


class _Writer:
    """One pass over a model, producing the lines of one file."""

    def __init__(
        self,
        model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel,
        diagnostics: DiagnosticCollector,
        *,
        kelvin: bool,
    ) -> None:
        self.model = model
        self.tmm = model.tmm if isinstance(model, pcc.tmm.ThermalModel) else model
        self.diagnostics = diagnostics
        #: What is added to a temperature of the file to have it in kelvin (``TABS``).
        self.tabs = 0.0 if kelvin else _ZERO_CELSIUS
        self.keys = node_keys.keys(self.tmm)
        self.row = {key: row for row, key in enumerate(self.keys)}
        ids = [s for s in self.tmm.submodel_ids() if s != node_keys.ROOT]
        self.model_of = {node_keys.ROOT: 0, **{s: i for i, s in enumerate(ids, start=1)}}
        self.models = [_Model(self.tmm.name)]
        for submodel in ids:
            self.models.append(_Model(self._submodel(submodel)))
        #: The model and the name in it of each parameter, and the array of each table.
        self.constants: dict[str, tuple[int, str]] = {}
        self.arrays: dict[str, tuple[int, _Array]] = {}
        self.taken: set[str] = set()
        #: The value and the expression in a data block of the entities with a formula, and
        #: the model whose block it is.
        self.values: dict[_Place, float] = {}
        self.expressions: dict[_Place, str] = {}
        self.defined_in: dict[_Place, int] = {}
        #: The formulas written so far, and when the file evaluates each.
        self.written: dict[_Place, tuple[tuple[int, ...], _Formula | None]] = {}
        self.statements: list[str] = []
        #: Whether a formula reads the entities as they are, whatever formula they have.
        self.as_they_are = False
        self.reads_time = False

    def _submodel(self, submodel: int) -> str:
        wanted = str(self.tmm.submodel_name(submodel)).upper()
        others = {str(self.tmm.submodel_name(s)).upper() for s in self.model_of if s} - {wanted}
        name = self._model_name(wanted, others | {model.name for model in self.models[1:]})
        if name != wanted:
            self._renamed(f"the submodel {wanted.lower()!r}", name)
        return name

    def lines(
        self, name: str, labels: Mapping[int | str, str], blocks: Mapping[str, str]
    ) -> list[str]:
        self._check_numbers()
        self._report_left_out()
        formulas = list(self.tmm.formulas.formulas) if self._formulas_active() else []
        self._write_constants(formulas)
        for formula in formulas:
            self._add_formula(formula)
        self._write_nodes(labels)
        self._write_conductors()
        now = self.tmm.parameters.get_parameter("time") if self.reads_time else 0.0
        if now:
            self.diagnostics.warning(
                "DECK_WRITE_TIME",
                f"the formulas read the time, {now:g} s in the model now; ESATAN-TMS solves a "
                "steady state at time zero unless an operations block sets TIMEM",
            )

        main, *submodels = self.models
        main.name = self._main_name(name)
        unit = "degrees Celsius" if self.tabs else "kelvin"
        found = [f"$MODEL {main.name}", f"# Written by pycanha. Temperatures in {unit}."]
        for submodel in submodels:
            found += [f"$MODEL {submodel.name}", *submodel.data_blocks()]
            found.append(f"$ENDMODEL {submodel.name}")
        found += main.data_blocks()
        for keyword in _OPERATIONS:
            found.append(f"  {keyword}")
            if keyword == "$VARIABLES1":
                found += self.statements
            found += blocks.get(keyword, "").splitlines()
        return [*found, f"$ENDMODEL {main.name}"]

    # -- what the file has no place for ----------------------------------------------

    def _check_numbers(self) -> None:
        for key in self.keys:
            if not 0 < node_keys.number(key) <= _LARGEST_NUMBER:
                msg = (
                    f"node {node_keys.label(self.tmm, key)} cannot be written: ESATAN-TMS takes "
                    f"node numbers from 1 to {_LARGEST_NUMBER}"
                )
                raise ValueError(msg)

    def _formulas_active(self) -> bool:
        formulas = self.tmm.formulas
        if not formulas.active and list(formulas.formulas):
            self.diagnostics.warning(
                "DECK_WRITE_FORMULAS_OFF",
                "the formulas of the model are off: the values of now are written instead",
            )
        return bool(formulas.active)

    def _report_left_out(self) -> None:
        for name in self.tmm.heaters.names:
            self.diagnostics.unsupported(
                "DECK_WRITE_HEATER",
                f"the heater {name} is not written; the power it gives now stays in the loads "
                "of its nodes",
            )
        callbacks = getattr(self.model, "callbacks", None)
        for hook in ("solver_loop", "time_change", "after_timestep"):
            if getattr(callbacks, hook, None) is not None:
                self._callback(hook)
        for hook in ("solver_loop", "transient_time_change", "transient_after_timestep"):
            function = getattr(self.tmm, f"python_extern_callback_{hook}")
            # That of a ThermalModel itself is not a Python function.
            if function is not None and type(function).__module__ != "nanobind":
                self._callback(f"{hook} of the TMM")

    def _callback(self, name: str) -> None:
        self.diagnostics.unsupported(
            "DECK_WRITE_CALLBACK", f"the callback {name}, a Python function, is not written"
        )

    # -- names -----------------------------------------------------------------------

    def _main_name(self, given: str) -> str:
        wanted = given or self.tmm.name or "MAIN"
        name = self._model_name(wanted, {model.name for model in self.models[1:]})
        if name != wanted:
            self._renamed(f"the model {wanted!r}", name)
        return name

    @staticmethod
    def _model_name(wanted: str, others: set[str]) -> str:
        return _unused(wanted, _LONGEST_MODEL, lambda name: name.upper() not in others)

    def _renamed(self, what: str, name: str) -> None:
        self.diagnostics.warning(
            "DECK_WRITE_RENAMED",
            f"{what} is {name} in the file: its own name is taken, or one that ESATAN-TMS refuses",
        )

    def _named(self, name: str, what: str) -> tuple[int, str]:
        """The model that defines the constant or array, and its name there.

        The reader gives ``QP`` of the submodel ``PANEL`` the name ``PANEL__QP``, so one
        called so goes back to its submodel.
        """
        owners = [
            i
            for i, model in enumerate(self.models)
            if i and name.startswith(f"{model.name}__") and _is_free(name[len(model.name) + 2 :])
        ]
        if owners and name.upper() not in self.taken:
            self.taken.add(name.upper())
            owner = max(owners, key=lambda i: len(self.models[i].name))
            return owner, name[len(self.models[owner].name) + 2 :]
        legal = _unused(
            name, _LONGEST_NAME, lambda one: _is_free(one) and one.upper() not in self.taken
        )
        self.taken.add(legal.upper())
        if legal != name:
            self._renamed(f"the {what} {name!r}", legal)
        return 0, legal

    # -- constants and arrays ----------------------------------------------------------

    def _write_constants(self, formulas: Sequence[pcc.parameters.Formula]) -> None:
        params = self.tmm.parameters
        tables = [params.table(name) for name in params.table_names()]
        # The names in the text: the dependencies lack those of a part that cancels out.
        texts = [f.expression for f in formulas if isinstance(f, pcc.parameters.ExpressionFormula)]
        read = {name.lower() for text in texts for name in _NAME_RE.findall(text)}
        read.update(table.evaluated_at.lower() for table in tables)
        control = {"STEFAN": _real(self.tmm.stefan_boltzmann, "D")}
        if not self.tabs:
            control["TABS"] = _real(0.0)
        of_control = []
        given = {n: v for n, v in params.data.items() if not params.is_internal_parameter(n)}
        # Those with a legal name first, so that no other takes it.
        for name in sorted(given, key=lambda n: (not _is_free(n), n)):
            value = given[name]
            if name in ("TABS", "STEFAN"):
                if value == (self.tabs if name == "TABS" else self.tmm.stefan_boltzmann):
                    self.constants[name.lower()] = (0, name)
                    continue
                if name.lower() not in read:
                    continue
            elif name.lower() not in read and (text := _control_text(name, value)):
                control[name] = text
                of_control.append(name)
                continue
            written = _constant_text(value)
            if written is None:
                self.diagnostics.warning(
                    "DECK_WRITE_PARAMETER",
                    f"the parameter {name} is not written: {_kind_of(value)} is no constant of an "
                    "analysis file",
                )
                continue
            section, text = written
            owner, constant = self.constants[name.lower()] = self._named(name, "parameter")
            lines = self.models[owner].constants.setdefault(section, [])
            lines += _filled([f"{constant} = {text};"], "      ", "        ")
        self.models[0].constants["$CONTROL"] = [f"      {n} = {t};" for n, t in control.items()]
        if of_control:
            self.diagnostics.info(
                "DECK_WRITE_CONTROL",
                f"{', '.join(of_control)}: parameters with the name of a control constant of "
                "ESATAN-TMS, written as such",
            )
        for table in tables:
            self._write_table(table, called=table.name.lower() in read)
        self._write_thermal_data()

    def _write_table(self, table: pcc.parameters.Table, *, called: bool) -> None:
        data = table.lookup_table
        owner, name = self._named(table.name, "table")
        array = _array_of(name, data)
        self.arrays[table.name.lower()] = (owner, array)
        self._write_array(owner, name, array.points)
        methods = pcc.tmm.ExtrapolationMethod
        if data.extrapolation_method in (methods.LINEAR, methods.THROW):
            self.diagnostics.warning(
                "DECK_WRITE_EXTRAPOLATION",
                f"the table {table.name} has the extrapolation {data.extrapolation_method.name}; "
                "in the file the end value holds outside its data",
            )
        if not called:
            self.diagnostics.info(
                "DECK_WRITE_UNUSED_TABLE",
                f"no formula calls the table {table.name}: an array of the file, which the "
                "reader gives to thermal_data.tables",
            )

    def _write_thermal_data(self) -> None:
        """The tables of ``thermal_data``, but the copies the reader makes of the others."""
        store = self.tmm.thermal_data.tables
        for name in store.table_names:
            table = store.get_table(name)
            points = np.column_stack([np.asarray(table.x), np.asarray(table.y)])
            same = self.arrays.get(name.lower())
            if same is None or not np.array_equal(same[1].points, points):
                self._write_array(*self._named(name, "table of thermal_data"), points)

    def _write_array(self, owner: int, name: str, points: NDArray[np.float64]) -> None:
        rows = [", ".join(map(_real, row)) for row in points.tolist()]
        rows[-1] += ";"
        count, columns = points.shape
        self.models[owner].arrays += _filled(
            rows, f"      {name}({columns}, {count}) = ", "        "
        )

    # -- formulas ------------------------------------------------------------------------

    def _add_formula(self, formula: pcc.parameters.Formula) -> None:
        """Give the formula its place in the file, or its entity the value of now."""
        entity = formula.entity
        place, label = _place(entity), entity.string_representation()
        if place.kind == "T" and self.row[place.nodes[0]] < self.tmm.nodes.num_diff_nodes:
            self.diagnostics.warning(
                "DECK_WRITE_DIFFUSIVE_T",
                f"the formula of {label} is not written: the temperature of a diffusive node is an "
                "initial value in an analysis file",
            )
            return
        if not isinstance(formula, pcc.parameters.ExpressionFormula):
            self.diagnostics.unsupported(
                "DECK_WRITE_FORMULA",
                f"the formula of {label} is a Python function; its value of now is written",
            )
            return
        value = formula.get_value()
        if value is not None:
            self.values[place] = value
        if formula.kind == pcc.parameters.FormulaKind.CONSTANT:
            return
        try:
            self._write_in_order(place, formula.expression, label)
        except _NoEquivalentError as error:
            self.diagnostics.unsupported(
                "DECK_WRITE_FORMULA",
                f"the formula of {label}, {formula.expression}, is not written: {error}. Its "
                f"value of now is, {value}",
            )

    def _write_in_order(self, place: _Place, expression: str, label: str) -> None:
        """Write the formula with what the earlier ones give now or, if it is too long, before."""
        number = len(self.written)
        try:
            self._write_formula(place, _parsed(expression, number), label)
        except (_TooLongError, RecursionError):
            self.as_they_are = True
            try:
                self._write_formula(place, _parsed(expression, number), label)
            except RecursionError as error:
                msg = "it is too deep"
                raise _NoEquivalentError(msg) from error
            finally:
                self.as_they_are = False
            self.diagnostics.warning(
                "DECK_WRITE_ORDER",
                f"the formula of {label} reads what other formulas give, which the file evaluates "
                "after it: it takes their values of the evaluation before",
            )

    def _write_formula(self, place: _Place, formula: _Formula, label: str) -> None:
        kind, nodes = place
        owners = {self.model_of[node_keys.submodel(node)] for node in nodes}
        own = owners.pop() if len(owners) == 1 else 0
        if len(nodes) == 1:
            order = (0, self.row[nodes[0]], list(_NODE_ENTITIES).index(kind))
        else:
            order = (1, formula.number, 0)
        # A submodel's expressions run before the main model's $VARIABLES1, and that
        # before the expressions of the main model.
        scopes = [_Scope(own, True, (0 if own else 2, own, *order))]
        if own and len(nodes) == 2:
            scopes.append(_Scope(0, True, (2, 0, *order)))
        why = ""
        for scope in scopes:
            try:
                text = self._value_text(place, formula, scope)
            except (_ElsewhereError, _TooLongError) as error:
                why = why or str(error)
                continue
            if len(text.replace(" ", "")) > _LONGEST_EXPRESSION:
                why = why or str(_TooLongError())
                continue
            self.expressions[place] = text
            self.defined_in[place] = scope.model
            self.written[place] = (scope.order, formula)
            return
        scope = _Scope(0, False, (1, formula.number))
        text = self._value_text(place, formula, scope)
        self.written[place] = (scope.order, formula)
        self.statements += _statement(f"{self._entity_text(place, scope)} = {text}")
        if "CNDFN3(" in text:
            self.diagnostics.warning(
                "DECK_WRITE_VARIABLES1_MEAN",
                f"the formula of {label} {why}: it is a statement of $VARIABLES1, which ESATAN-TMS "
                "evaluates; pycanha.io.esatan.run refuses it, for it does not have CNDFN3 there",
            )
            return
        self.diagnostics.info(
            "DECK_WRITE_VARIABLES1",
            f"the formula of {label} {why}: it is a statement of $VARIABLES1, which ESATAN-TMS and "
            "pycanha.io.esatan.run evaluate; ESATANReader alone keeps its value of now",
        )

    def _value_text(self, place: _Place, formula: _Formula, scope: _Scope) -> str:
        """The formula as the file gives the entity, a temperature in the file's unit."""
        tree = formula.tree
        if place.kind != "T" or not self.tabs:
            return self._text(tree, formula, scope)[0]
        match tree:
            case ast.BinOp(left=left, op=ast.Add(), right=right) if self._is_tabs(right, formula):
                return self._text(left, formula, scope)[0]
        return f"{self._text(tree, formula, scope)[0]} - {_real(self.tabs, 'D')}"

    def _text(self, node: ast.expr, formula: _Formula, scope: _Scope) -> tuple[str, int]:
        """A part of an expression in Fortran, and how tightly it holds together."""
        match node:
            case ast.Name():
                return self._word(formula.word(node), formula, scope)
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                text, holds = f"-{self._part(operand, _PRODUCT, formula, scope)}", _SUM
            case ast.UnaryOp(op=ast.UAdd(), operand=operand):
                return self._text(operand, formula, scope)
            case ast.BinOp(left=left, op=ast.Pow(), right=right):
                exponent = _exponent(right, formula) or self._part(right, _ATOM, formula, scope)
                text, holds = f"{self._part(left, _ATOM, formula, scope)}**{exponent}", _POWER
            case ast.BinOp(op=ast.Sub()) if bare := self._bare_temperature(node, formula, scope):
                text, holds = bare, _ATOM
            case ast.BinOp(op=op) if type(op) in _OPERATORS:
                text, holds = self._chain(node, formula, scope)
            case ast.Call(func=ast.Name() as function, args=args):
                texts = [self._text(arg, formula, scope)[0] for arg in args]
                text, holds = self._call(formula.word(function), texts, scope), _ATOM
            case _:
                msg = "it is not read"
                raise _NoEquivalentError(msg)
        return text, holds

    def _part(self, node: ast.expr, least: int, formula: _Formula, scope: _Scope) -> str:
        """The text of a part, between parentheses if it holds together less than ``least``."""
        text, holds = self._text(node, formula, scope)
        return text if holds >= least else f"({text})"

    def _chain(self, node: ast.BinOp, formula: _Formula, scope: _Scope) -> tuple[str, int]:
        """Sums and products from left to right: one after another, for there may be thousands."""
        first: ast.expr = node
        chain: list[ast.BinOp] = []
        while isinstance(first, ast.BinOp) and type(first.op) in _OPERATORS:
            if isinstance(first.op, ast.Sub) and self._bare_temperature(first, formula, scope):
                break
            chain.append(first)
            first = first.left
        text, holds = self._text(first, formula, scope)
        pieces = [text]
        for one in reversed(chain):
            sign, level = _OPERATORS[type(one.op)]
            if holds < level:
                pieces = ["(", *pieces, ")"]
            pieces.append(f" {sign} {self._part(one.right, level + 1, formula, scope)}")
            holds = level
        return "".join(pieces), holds

    def _is_tabs(self, node: ast.expr, formula: _Formula) -> bool:
        """Whether a part of an expression is what makes a temperature of the file absolute."""
        if not isinstance(node, ast.Name):
            return False
        word = formula.word(node)
        if _is_number(word):
            return float(word) == self.tabs
        return self.constants.get(word.lower()) == (0, "TABS")

    def _word(self, word: str, formula: _Formula, scope: _Scope) -> tuple[str, int]:
        """A number, a parameter, a table evaluated at one, or an entity."""
        if _is_number(word):
            return _real(float(word), "D"), _ATOM
        params = self.tmm.parameters
        table = params.find_table(word)
        if table is not None:
            at = self._word(table.evaluated_at, formula, scope)[0]
            return self._call(word, [at], scope), _ATOM
        if word.lower() in self.constants:
            return self._in_model(*self.constants[word.lower()], scope), _ATOM
        if params.is_internal_parameter(word):
            if scope.in_data_block:
                msg = "reads the time"
                raise _ElsewhereError(msg)
            self.reads_time = True
            return "TIMEM", _ATOM
        if params.contains(word):
            msg = f"the parameter {word} is not in the file"
            raise _NoEquivalentError(msg)
        entity = self.tmm.find_entity(word)
        if entity is not None:
            return self._entity(_place(entity), formula, scope)
        if word in _MATHEMATICAL:
            return _real(_MATHEMATICAL[word], "D"), _ATOM
        msg = f"{word} is no number of Fortran"
        raise _NoEquivalentError(msg)

    def _in_model(self, owner: int, name: str, scope: _Scope) -> str:
        """The name of a constant or an array, as a model of the file refers to it."""
        if owner == scope.model or name in ("TABS", "STEFAN"):
            return name
        if scope.model:
            msg = f"reads {name}, which is not of its submodel"
            raise _ElsewhereError(msg)
        return f"{self.models[owner].name}:{name}"

    def _late(self, place: _Place, formula: _Formula, scope: _Scope) -> _Formula | None:
        """The formula of an entity that ``formula`` reads, if the model evaluates it before
        ``formula`` and the file would do it after."""
        order, earlier = self.written.get(place, ((), None))
        if (
            self.as_they_are
            or earlier is None
            or earlier.number >= formula.number
            or order < scope.order
        ):
            return None
        return earlier

    def _entity(self, place: _Place, formula: _Formula, scope: _Scope) -> tuple[str, int]:
        """An entity that a formula reads, a temperature in kelvin."""
        late = self._late(place, formula, scope)
        if late is not None:
            text, holds = self._text(late.tree, late, scope)
            if len(text) > _LONGEST_INSIDE:
                raise _TooLongError
            return text, holds
        text = self._entity_text(place, scope)
        if place.kind == "T" and self.tabs:
            return f"{text} + {_real(self.tabs, 'D')}", _SUM
        return text, _ATOM

    def _bare_temperature(self, node: ast.BinOp, formula: _Formula, scope: _Scope) -> str:
        """``T12`` for ``T12 - 273.15`` when the file is in Celsius; else nothing."""
        if not (self.tabs and isinstance(node.left, ast.Name)):
            return ""
        if not self._is_tabs(node.right, formula):
            return ""
        word = formula.word(node.left)
        if _is_number(word) or self.tmm.parameters.contains(word):
            return ""
        entity = self.tmm.find_entity(word)
        if entity is None or entity.type.name != "T":
            return ""
        place = _place(entity)
        return "" if self._late(place, formula, scope) else self._entity_text(place, scope)

    def _entity_text(self, place: _Place, scope: _Scope) -> str:
        kind = place.kind
        names = [self._node(node, scope) for node in place.nodes]
        if len(names) == 2:
            return f"{kind}({names[0]}, {names[1]})"
        return f"{kind}:{names[0]}" if ":" in names[0] else f"{kind}{names[0]}"

    def _node(self, key: int, scope: _Scope) -> str:
        number, submodel = node_keys.split(key)
        owner = self.model_of[submodel]
        if owner == scope.model:
            return str(number)
        if scope.model:
            msg = f"reads node {node_keys.label(self.tmm, key)}, which is not of its submodel"
            raise _ElsewhereError(msg)
        return f"{self.models[owner].name}:{number}"

    def _call(self, word: str, arguments: Sequence[str], scope: _Scope) -> str:
        """A call of a table at a value or between two, or of a function."""
        found = self.arrays.get(word.lower())
        if found is not None:
            owner, array = found
            name = self._in_model(owner, array.name, scope)
            if len(arguments) == 2:
                if array.period:
                    msg = f"{word} repeats, and no function of the library gives its mean"
                    raise _NoEquivalentError(msg)
                return f"CNDFN3({arguments[0]}, {arguments[1]}, {name})"
            (argument,) = arguments
            if not array.period:
                return f"INTRP1({argument}, {name}, 1)"
            if scope.in_data_block:
                msg = f"reads {word}, which repeats"
                raise _ElsewhereError(msg)
            period, offset = _real(array.period, "D"), array.offset
            if argument != "TIMEM":
                # INTCY1 is for what is not negative, as the time.
                argument, offset = f"MOD({argument}, {period})", offset + array.period
            return f"INTCY1({argument}, {name}, 1, {period}, {_real(offset, 'D')})"
        function = _FUNCTIONS.get(word)
        if function is None:
            msg = f"Fortran has no function {word}"
            raise _NoEquivalentError(msg)
        if scope.in_data_block:
            msg = f"calls {function}"
            raise _ElsewhereError(msg)
        return f"{function}({', '.join(arguments)})"

    # -- nodes and conductors ----------------------------------------------------------

    def _write_nodes(self, labels: Mapping[int | str, str]) -> None:
        nodes = self.tmm.nodes
        members = pcc.tmm.NodeAttribute.__members__
        columns: dict[str, list[float]] = {
            kind: np.asarray(nodes.get_values(members[kind]), dtype=np.float64).tolist()
            for kind in _NODE_ENTITIES
        }
        for row, key in enumerate(self.keys):
            number, submodel = node_keys.split(key)
            diffusive = row < nodes.num_diff_nodes
            named = labels.get(node_keys.label(self.tmm, key) if submodel else number)
            head = f"{'D' if diffusive else 'B'}{number}"
            items = [head if named is None else f"{head} = {self._label(named, key)}"]
            for kind, name in _NODE_ENTITIES.items():
                place = _Place(kind, (key,))
                text = self.expressions.get(place)
                if text is None:
                    value = self.values.get(place, columns[kind][row])
                    if value == 0.0 and not (kind == "T" or (kind == "C" and diffusive)):
                        continue
                    text = self._number(value, place)
                items.append(f"{name} = {text}")
            items[-1] += ";"
            self.models[self.model_of[submodel]].nodes += _filled(items, "    ", "      ")

    def _label(self, text: str, key: int) -> str:
        """The label of a node, without the characters that ESATAN-TMS leaves out."""
        kept = text
        while _length(kept) > _LONGEST_LABEL:
            kept = kept[:-1].rstrip()
        if kept != text:
            self.diagnostics.warning(
                "DECK_WRITE_LABEL",
                f"the label of node {node_keys.label(self.tmm, key)} is {kept!r} in the file: "
                f"ESATAN-TMS takes {_LONGEST_LABEL} characters",
            )
        return _string(kept)

    def _number(self, value: float, place: _Place) -> str:
        """The value of a node's entity, ``U`` (undefined) for one that is no number."""
        if not math.isfinite(value):
            self.diagnostics.error(
                "DECK_WRITE_NOT_FINITE",
                f"{place.kind} of node {node_keys.label(self.tmm, place.nodes[0])} is {value}: "
                "left undefined",
            )
            return "U"
        return _real(self._written_temperature(value) if place.kind == "T" else value)

    def _written_temperature(self, kelvin: float) -> float:
        """A temperature in the file's unit, without the digits that the subtraction adds."""
        value = kelvin - self.tabs
        short = round(value, 10)
        return short if abs(short + self.tabs - kelvin) < 1e-13 else value

    def _write_conductors(self) -> None:
        tmm = self.tmm
        found = (
            node_keys.coupling_keys(tmm.conductive_couplings),
            node_keys.coupling_keys(tmm.radiative_couplings),
            node_keys.one_way_couplings(tmm),
        )
        for kind, (first, second, values) in zip(_KINDS, found, strict=True):
            held: list[float] = values.tolist()
            for one, other, value in zip(first.tolist(), second.tolist(), held, strict=True):
                pair = (one, other) if kind == "GF" or one < other else (other, one)
                place = _Place(kind, pair)
                if place not in self.expressions:
                    self._write_conductor(place, self.values.get(place, value))
        # Those with an expression last, in the order of the formulas.
        for place, text in self.expressions.items():
            if place.kind in _KINDS:
                owner = self.defined_in[place]
                entity = self._entity_text(place, _Scope(owner, True, ()))
                self.models[owner].conductors += _filled([f"{entity} = {text};"], "    ", "      ")

    def _write_conductor(self, place: _Place, value: float) -> None:
        owners = {self.model_of[node_keys.submodel(node)] for node in place.nodes}
        owner = owners.pop() if len(owners) == 1 else 0
        entity = self._entity_text(place, _Scope(owner, True, ()))
        if not math.isfinite(value):
            self.diagnostics.error("DECK_WRITE_NOT_FINITE", f"{entity} is {value}: not written")
            return
        self.models[owner].conductors.append(f"    {entity} = {_real(value)};")


# -------------------------------------------------------------------------- helpers


def _is_number(word: str) -> bool:
    return word[0].isdigit() or word[0] == "."


def _exponent(node: ast.expr, formula: _Formula) -> str:
    """The exponent of a power when it is a whole number: ``2`` or ``(-2)``."""
    negative = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
    inner = node.operand if isinstance(node, ast.UnaryOp) and negative else node
    if not isinstance(inner, ast.Name):
        return ""
    word = formula.word(inner)
    if not _is_number(word) or not float(word).is_integer() or float(word) > _LARGEST_NUMBER:
        return ""
    return f"(-{int(float(word))})" if negative else str(int(float(word)))


def _is_free(name: str) -> bool:
    """Whether ESATAN takes ``name`` for a constant or an array."""
    legal = _LEGAL_RE.fullmatch(name) is not None and len(name) <= _LONGEST_NAME
    return legal and name.upper() not in _RESERVED and _ENTITY_RE.fullmatch(name) is None


def _made_legal(name: str) -> str:
    legal = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return legal if legal[:1].isalpha() else f"P_{legal}"


def _unused(wanted: str, longest: int, is_free: Callable[[str], bool]) -> str:
    """``wanted``, or the name most like it that is free: with ``_`` or a number at its end."""
    legal = wanted if _LEGAL_RE.fullmatch(wanted) else _made_legal(wanted)
    name, number = legal[:longest], 1
    while not is_free(name):
        if len(name) < longest:
            name += "_"
            continue
        number += 1
        end = f"_{number}"
        name = legal[: longest - len(end)].rstrip("_") + end
    return name


def _constant_text(value: Any) -> tuple[str, str] | None:
    """The section of ``$CONSTANTS`` and the text of a parameter; None for what has none."""
    if isinstance(value, str):
        return ("$CHARACTER", _string(value)) if _length(value) <= _LONGEST_TEXT else None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return ("$INTEGER", str(value)) if abs(value) <= _LARGEST_NUMBER else None
    if isinstance(value, float) and math.isfinite(value):
        return "$REAL", _real(value)
    return None


def _kind_of(value: Any) -> str:
    if isinstance(value, str):
        return f"a text of more than {_LONGEST_TEXT} characters"
    return f"{value}" if isinstance(value, int | float) else f"a {type(value).__name__}"


def _control_text(name: str, value: Any) -> str:
    """The parameter as the control constant of its name, or nothing if it cannot be that."""
    kind, _ = CONTROL_CONSTANTS.get(name, (None, None))
    if kind is FType.CHARACTER:
        short = isinstance(value, str) and _length(value) <= _LONGEST_TEXT
        return _string(value) if short else ""
    if kind is None or isinstance(value, bool) or not isinstance(value, int | float):
        return ""
    if kind is FType.INTEGER:
        return str(int(value)) if float(value).is_integer() else ""
    return _real(value, "D") if math.isfinite(value) else ""
