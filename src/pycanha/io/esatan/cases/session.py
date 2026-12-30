"""The state an ESATAN model's files build up when they are read in order.

ESATAN reads a model's files -- the geometry, then the radiative cases, then
the analysis cases -- into one database, and each file sees what the earlier
ones declared: a case file may use a REAL matrix, a PROPERTY or a GROUP
declared with the geometry.  A :class:`WorkbenchSession` is that database for
pycanha's readers: the values with their kinds and shapes
(:class:`ValueStore`), every symbol declared with its kind, the geometry and
the records its read kept.  The readers run on one session in the order ESATAN
runs the files.

Nothing here imports the compiled core until a geometry is read: a session
can hold a geometry model but does not need one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..includes import IncludeResolver
from ..lang import ast
from ..lang.diagnostics import DiagnosticCollector
from ..lang.evaluate import EvaluationError, evaluate
from ..lang.parser import INCLUDE_SUFFIXES, parse_file
from ..lang.signatures import Matrix, matrix_from
from .analysis import ConditionRecord
from .specs import PropertySpec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    import pycanha_core as pcc

    from pycanha.io.coverage import CoverageTally
    from pycanha.io.diagnostics import Diagnostic

    from ..geometry.deferred import Deferred
    from ..lang.evaluate import Value
    from .analysis import AnalysisCaseSpec, AnalysisCaseState, RecordedAction
    from .cavities import CavitySpec
    from .specs import RadiativeCaseSpec, RadiativeCaseState

__all__ = ["VALUE_KINDS", "CaseFileRead", "ValueStore", "WorkbenchSession", "read_erg_session"]

#: Declaration kinds whose symbols hold a value an expression can read.
VALUE_KINDS = frozenset({"REAL", "INTEGER", "LOGICAL", "STRING", "POINT", "COORDINATE"})

#: Elements of a POINT and of a COORDINATE.
_COMPOUND_SIZES = {"POINT": 3, "COORDINATE": 6}


class ValueStore:
    """The variables of a model: value, kind and shape of each.

    :attr:`variables` is what expressions read; a matrix is held there as its
    elements row by row, its shape in :attr:`shapes`.  A scalar declared
    without a value has none (:meth:`is_unassigned`), as in the language,
    where reading it is refused; a vector or a matrix starts at zeros.

    The language is strongly typed: a REAL cannot take an INTEGER value nor an
    INTEGER a fractional one, and a CONST cannot be assigned again.  Each
    method returns why it refused, or an empty string, and leaves the reporting
    to its caller.
    """

    def __init__(self) -> None:
        self.variables: dict[str, Value] = {}
        self.kinds: dict[str, str] = {}
        self.shapes: dict[str, tuple[int, ...]] = {}
        self.constants: set[str] = set()

    def __contains__(self, name: object) -> bool:
        return name in self.kinds

    def kind_of(self, name: str) -> str | None:
        """The kind *name* was declared as; None when it is not a value."""
        return self.kinds.get(name)

    def is_unassigned(self, name: str) -> bool:
        """*name* is a declared scalar that no statement has given a value."""
        return name in self.kinds and name not in self.variables

    def declare(
        self,
        kind: str,
        name: str,
        shape: Sequence[int] = (),
        initial: Value | None = None,
        *,
        const: bool = False,
    ) -> str:
        """Reserve *name* of *kind* and *shape*, with its initial value if it has one."""
        kind = kind.upper()
        self.kinds[name] = kind
        self.shapes[name] = tuple(shape)
        self.variables.pop(name, None)
        if const:
            self.constants.add(name)
        else:
            self.constants.discard(name)
        if shape:
            self.variables[name] = self._zeros(kind, tuple(shape))
        if initial is None:
            return ""
        return self._store(name, initial)

    def assign(self, name: str, value: Value) -> str:
        """Give *name* a new value."""
        if name in self.constants and name in self.variables:
            return f"'{name}' is a CONST and keeps its value"
        return self._store(name, value)

    def assign_element(self, name: str, indices: Sequence[int], value: Value) -> str:
        """Give one element of a vector or a matrix a new value; indices count from one."""
        shape = self.shapes.get(name, ())
        if len(indices) != len(shape):
            return f"'{name}' has {len(shape)} dimension(s) and is indexed with {len(indices)}"
        if name in self.constants:
            return f"'{name}' is a CONST and keeps its value"
        why = _type_mismatch(self.kinds[name], value, element=True)
        if why:
            return why
        try:
            place = _place(name, shape, indices)
        except EvaluationError as exc:
            return str(exc)
        current = self.variables.get(name)
        if not isinstance(current, tuple):
            return f"'{name}' holds no elements"
        elements = list(current)
        elements[place] = _as_element(self.kinds[name], value)
        self.variables[name] = tuple(elements)
        return ""

    def matrix(self, name: str) -> Matrix | None:
        """The REAL matrix *name* holds, with its shape; None when it is no matrix."""
        shape = self.shapes.get(name, ())
        if self.kinds.get(name) != "REAL" or len(shape) != 2:
            return None
        try:
            return matrix_from(self.variables[name], shape)
        except EvaluationError:
            return None

    def delete(self, name: str) -> bool:
        """Free *name*; False when it was not a value."""
        if name not in self.kinds:
            return False
        for table in (self.variables, self.kinds, self.shapes):
            table.pop(name, None)
        self.constants.discard(name)
        return True

    def _store(self, name: str, value: Value) -> str:
        kind = self.kinds[name]
        shape = self.shapes.get(name, ())
        if shape:
            try:
                value = _shaped(kind, shape, value)
            except EvaluationError as exc:
                return f"'{name}' is not given {value!r}: {exc}"
        else:
            why = _type_mismatch(kind, value)
            if why:
                return f"'{name}' is not given {value!r}: {why}"
        self.variables[name] = value
        return ""

    @staticmethod
    def _zeros(kind: str, shape: tuple[int, ...]) -> Value:
        zero: Value = _ZEROS.get(kind, 0.0)
        if kind in _COMPOUND_SIZES:
            zero = (0.0,) * _COMPOUND_SIZES[kind]
        return (zero,) * _size(shape)


#: What an element of a vector or a matrix of each kind starts as.
_ZEROS: dict[str, Value] = {"REAL": 0.0, "INTEGER": 0, "LOGICAL": False, "STRING": ""}


def _as_element(kind: str, value: Value) -> Value:
    """*value* as an element of *kind*: a whole number in a REAL is read as a REAL."""
    if kind == "REAL" and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


@dataclass
class WorkbenchSession:
    """What the files of one model, read in order, have declared and built."""

    model_name: str = ""
    """The name the geometry's header gives."""

    markers: tuple[str, ...] = ()
    """The geometry header's markers (``WORKBENCH_V1``, ``ESARAD_GENERATED``)."""

    values: ValueStore = field(default_factory=ValueStore)
    symbols: dict[str, str] = field(default_factory=dict)
    """Every name declared, values included, with its kind in upper case."""

    geometry: object | None = None
    """The geometry model read, when one was."""

    deferred: Deferred | None = None
    """The statements the geometry read kept as records (groups, properties, ...)."""

    files: list[str] = field(default_factory=list)
    """The files read into the session, in order."""

    radiative_cases: dict[str, RadiativeCaseState] = field(default_factory=dict)
    """The radiative cases declared, by name, as their files left them."""

    properties: dict[str, PropertySpec] = field(default_factory=dict)
    """The properties a case file defined, by name."""

    cavities: dict[str, CavitySpec] = field(default_factory=dict)
    """The cavities a case file defined by their elements, by name."""

    optical_rows: dict[str, dict[str, tuple[float, ...]]] = field(default_factory=dict)
    """Every optical row the geometry gave, by optical and property environment
    (lower case; ``default`` for the row without one)."""

    opticals: dict[str, pcc.gmm.OpticalMaterial] = field(default_factory=dict)
    """The geometry's optical materials, by name, as its faces hold them."""

    analysis_cases: dict[str, AnalysisCaseState] = field(default_factory=dict)
    """The analysis cases declared, by name, as their files left them."""

    actions: list[RecordedAction] = field(default_factory=list)
    """File operations the case files asked for (copy, delete), recorded and not done."""

    conditions: dict[str, ConditionRecord] = field(default_factory=dict)
    """Boundary conditions and capacitance overrides a case file defined, by name."""

    def condition(self, name: str, case: str | None = None) -> ConditionRecord | None:
        """The definition *name* holds, from a case file or from the geometry; None if none.

        It may be given again, or its value changed, between the analysis files
        of two cases.  With the analysis case *case*, the definition is the one
        its file was last written with; the properties it names, as they were
        then, are in the case's ``written_properties``.
        """
        if case is not None and name in self.analysis_cases[case].written_conditions:
            return self.analysis_cases[case].written_conditions[name]
        found = self.conditions.get(name)
        if found is not None or self.deferred is None:
            return found
        kinds = (
            ("BOUNDARY_CONDITION", self.deferred.boundary_conditions),
            ("CAPACITANCE_OVERRIDE", self.deferred.capacitance_overrides),
            ("CONTACT_ZONE", self.deferred.contact_zones),
            ("CONDUCTOR", self.deferred.user_conductors),
        )
        for kind, records in kinds:
            for record in reversed(records):
                if record.name == name:
                    return ConditionRecord(
                        name=name,
                        kind=kind,
                        function=record.function.upper(),
                        arguments=record.arguments,
                        origin="geometry",
                        source=record.source,
                        line=record.line,
                    )
        return None

    def property_table(self, name: str) -> PropertySpec | None:
        """The table of the property *name*, from a case file or from the geometry.

        None when neither defines it, or the geometry's has no rows of two numbers.
        """
        found = self.properties.get(name)
        if found is not None or self.deferred is None:
            return found
        record = next((r for r in reversed(self.deferred.property_tables) if r.name == name), None)
        if record is None:
            return None
        data = record.arguments.get("data")
        values = tuple(
            float(item)
            for item in (data if isinstance(data, tuple) else ())
            if isinstance(item, int | float)
        )
        if not values or len(values) % 2:
            return None
        period = record.arguments.get("period")
        return PropertySpec(
            name=name,
            dependence=str(record.arguments.get("dependence", "")).upper(),
            data=Matrix((len(values) // 2, 2), values),
            interpolation=str(record.arguments.get("interpolation", "linear")).lower(),
            period=float(period) if isinstance(period, int | float) else None,
            source=record.source,
            line=record.line,
        )

    def select_property_environment(self, prop_env: str) -> tuple[str, ...]:
        """Give every optical the row of *prop_env*, or its default row; no second read.

        The materials are the ones the geometry's faces hold, changed in place,
        as a radiative case's ``prop_env`` selects them.  Returns the opticals
        that have a row of *prop_env*.
        """
        key = prop_env.strip().lower() or "default"
        found = []
        for name, rows in self.optical_rows.items():
            row = rows.get(key)
            if row is not None and key != "default":
                found.append(name)
            chosen = row if row is not None else rows.get("default")
            material = self.opticals.get(name)
            if chosen is not None and material is not None:
                material.th_optical_properties = list(chosen)
        return tuple(found)

    def radiative_case(self, name: str) -> RadiativeCaseSpec:
        """The radiative case *name*, frozen; raises :class:`KeyError` when there is none."""
        return self.radiative_cases[name].spec()

    def analysis_case(self, name: str) -> AnalysisCaseSpec:
        """The analysis case *name*, frozen; raises :class:`KeyError` when there is none."""
        return self.analysis_cases[name].spec()

    def kind_of(self, name: str) -> str | None:
        """The kind *name* was declared as; None when nothing declared it."""
        return self.symbols.get(name)

    @classmethod
    def from_symbols(
        cls,
        *,
        model_name: str,
        markers: tuple[str, ...],
        declared: Mapping[str, str],
        variables: Mapping[str, Value],
        shapes: Mapping[str, tuple[int, ...]],
        geometry: object | None = None,
        deferred: Deferred | None = None,
        source: str = "",
        optical_rows: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
        opticals: Mapping[str, pcc.gmm.OpticalMaterial] | None = None,
    ) -> WorkbenchSession:
        """A session holding the symbols one read declared (the geometry reader's)."""
        session = cls(model_name=model_name, markers=markers, geometry=geometry, deferred=deferred)
        session.symbols.update({name: kind.upper() for name, kind in declared.items()})
        for name, kind in session.symbols.items():
            if kind not in VALUE_KINDS:
                continue
            shape = shapes.get(name, ())
            session.values.declare(kind, name, shape)
            if name in variables:
                why = session.values.assign(name, variables[name])
                if why and shape:
                    # Kept whole, as the reader held it, when it does not fill
                    # the shape element by element.
                    session.values.variables[name] = variables[name]
        if source:
            session.files.append(source)
        for name, rows in (optical_rows or {}).items():
            session.optical_rows[name] = {key: tuple(row) for key, row in rows.items()}
        session.opticals.update(opticals or {})
        return session


def _type_mismatch(kind: str, value: Value, *, element: bool = False) -> str:
    """Why a scalar (or, with *element*, an element) of *kind* cannot hold *value*."""
    if kind in _COMPOUND_SIZES:
        size = _COMPOUND_SIZES[kind]
        fits = isinstance(value, tuple) and len(value) == size
        return "" if fits else f"a {kind} holds {size} numbers"
    if isinstance(value, tuple):
        return f"a{'n element of a' if element else ''} {kind} holds one value"
    number = isinstance(value, int | float) and not isinstance(value, bool)
    problems = {
        "REAL": (not number, "a REAL holds a number"),
        "INTEGER": (
            not number or (isinstance(value, float) and not value.is_integer()),
            "an INTEGER cannot hold a REAL",
        ),
        "LOGICAL": (not isinstance(value, bool), "a LOGICAL holds TRUE or FALSE"),
        "STRING": (not isinstance(value, str), "a STRING holds text"),
    }
    wrong, why = problems.get(kind, (False, ""))
    if not wrong and kind == "REAL" and isinstance(value, int) and not element:
        return "a REAL cannot hold an INTEGER (no mixed arithmetic)"
    return why if wrong else ""


def _shaped(kind: str, shape: tuple[int, ...], value: Value) -> Value:
    """*value* as the elements of a vector or matrix of *shape*, row by row."""
    if kind == "REAL" and len(shape) == 2:
        return matrix_from(value, shape).values
    if not isinstance(value, tuple) or len(value) != _size(shape):
        msg = f"it does not hold {_size(shape)} elements"
        raise EvaluationError(msg)
    for item in value:
        why = _type_mismatch(kind, item, element=True)
        if why:
            raise EvaluationError(why)
    return tuple(_as_element(kind, item) for item in value)


def _size(shape: Sequence[int]) -> int:
    size = 1
    for extent in shape:
        size *= extent
    return size


def _place(name: str, shape: Sequence[int], indices: Sequence[int]) -> int:
    """The place among the elements, row by row, of *indices* counted from one."""
    place = 0
    for extent, index in zip(shape, indices, strict=True):
        if not 1 <= index <= extent:
            bounds = ", ".join(f"1..{size}" for size in shape)
            msg = f"'{name}' has no element [{', '.join(map(str, indices))}] (bounds {bounds})"
            raise EvaluationError(msg)
        place = place * extent + index - 1
    return place


@dataclass(frozen=True)
class CaseFileRead:
    """What reading one case file gives: the session, its diagnostics and its tally."""

    session: WorkbenchSession
    diagnostics: DiagnosticCollector
    tally: CoverageTally


def read_erg_session(
    path: str | Path,
    *,
    model: pcc.gmm.GeometryModel | None = None,
    strict: bool = False,
    on_diagnostic: Callable[[Diagnostic], None] | None = None,
    prop_env: str | None = None,
    relocate_includes: bool = False,
    number_automatically: bool = True,
) -> tuple[WorkbenchSession, DiagnosticCollector]:
    """Read ESATAN geometry, keeping what the file declared for the files read after it.

    The geometry goes into *model* (a new one with the name the file's header
    gives when None) as :func:`~pycanha.io.esatan.geometry.read_erg_into`
    reads it: the same parse, builder and options, run here so that the
    builder's symbols can be kept.  The session holds, besides that model,
    every symbol the file declared with its kind, its values with their kinds
    and shapes, and the records the read kept, which is what a radiative- or
    analysis-case file read afterwards may use.
    """
    # The geometry reader imports the compiled core: only on use.
    from pycanha.gmm.model import GeometryModel  # noqa: PLC0415

    from ..geometry import builder as geometry  # noqa: PLC0415

    collector = DiagnosticCollector(
        source=str(path),
        strict=strict,
        operation="Read ESATAN geometry",
        on_diagnostic=on_diagnostic,
    )

    def relocated(old: str, new: Path) -> None:
        collector.info("ERG_INCLUDE_RELOCATED", f"includes under '{old}' are read from '{new}'")

    resolver = IncludeResolver(
        path, relocate=relocate_includes, suffixes=INCLUDE_SUFFIXES, on_relocated=relocated
    )
    parsed = parse_file(path, collector=collector, resolver=resolver)
    if model is None:
        model = GeometryModel(parsed.name or Path(path).stem)
    if parsed.name and parsed.name != model.name:
        collector.info(
            "ERG_MODEL_NAME",
            f"the file declares model '{parsed.name}'; it was read into '{model.name}'",
        )
    builder = geometry._Builder(model, collector, prop_env=prop_env)
    builder.run(parsed, number_automatically=number_automatically)
    collector._deferred = builder.deferred
    collector.report()
    session = WorkbenchSession.from_symbols(
        model_name=parsed.name,
        markers=parsed.markers,
        declared=builder.declared,
        variables=builder.variables,
        shapes=_shapes(parsed.statements, builder.declared, builder.variables),
        geometry=model,
        deferred=builder.deferred,
        source=str(path),
        optical_rows=builder._optical_rows,
        opticals=builder.opticals,
    )
    return session, collector


def _shapes(
    statements: Sequence[ast.Statement],
    declared: Mapping[str, str],
    variables: Mapping[str, Value],
) -> dict[str, tuple[int, ...]]:
    """The dimensions of every array the file declared, as the last declaration gave them."""
    shapes: dict[str, tuple[int, ...]] = {}
    for statement in _declarations(statements):
        if statement.kind.upper() not in VALUE_KINDS or statement.name not in declared:
            continue
        try:
            sizes = [evaluate(size, variables) for size in statement.dims]
        except EvaluationError:
            shapes.pop(statement.name, None)
            continue
        whole = tuple(
            size for size in sizes if isinstance(size, int) and not isinstance(size, bool)
        )
        if statement.dims and len(whole) == len(sizes):
            shapes[statement.name] = whole
        else:
            shapes.pop(statement.name, None)
    return shapes


def _declarations(statements: Sequence[ast.Statement]) -> Iterator[ast.Declaration]:
    for statement in statements:
        if isinstance(statement, ast.Declaration):
            yield statement
        elif isinstance(statement, ast.IfBlock):
            yield from _declarations(statement.body)
            yield from _declarations(statement.orelse)
        elif isinstance(statement, ast.ForBlock | ast.WhileBlock | ast.RepeatBlock):
            yield from _declarations(statement.body)
        elif isinstance(statement, ast.SwitchBlock):
            for case in statement.cases:
                yield from _declarations(case.body)
