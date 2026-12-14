"""The arguments of the Workbench procedures, bound by type.

Every procedure of the language takes named arguments, each of a declared
type: a REAL or an INTEGER expression, a LOGICAL, a STRING from a set of
option values, a vector, a REAL matrix of a given width, the name of a symbol
of a given kind (a radiative case, a cavity), a REAL or a PROPERTY, or an
INTEGER variable the procedure writes its status into.  A :class:`Signature`
lists them, and :func:`bind` matches a call against it: each argument is
evaluated as its type says, a deprecated spelling is taken under its current
name, and every argument that is unknown, missing or of the wrong type is
named in a diagnostic, at the line of the argument.  The language is strongly
typed and a bad argument is a syntax error to it, so such a call is refused
whole (:attr:`Binding.complete` is False): nothing of it is applied.  That
covers an unknown argument, a value of the wrong type, a name not declared,
an INTEGER where a REAL is due, inside a vector or a list too, and INTEGER and
REAL mixed in one arithmetic expression.  A STRING outside a parameter's option
values is checked later by the source tool: only that argument is dropped and
the rest of the call applies.  What the reader then does
with the bound values is its own business.

Matrices keep their shape here (:class:`Matrix`), which plain evaluation does
not: a REAL declared ``m[3, 7]`` holds 21 numbers filled row by row, the first
index counting from one, and a procedure that wants a table of 7 columns checks
it.

Diagnostic codes take the reader's prefix (``ERK_UNKNOWN_ARGUMENT``); the
suffixes are listed in :data:`CODES`, so a reader's coverage table can name
them all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from . import ast
from .evaluate import EvaluationError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from .diagnostics import DiagnosticCollector
    from .evaluate import Value

__all__ = [
    "CODES",
    "ArgType",
    "Binding",
    "BindingScope",
    "Bound",
    "BoundArgument",
    "Matrix",
    "Param",
    "Reference",
    "Signature",
    "bind",
    "expression_type",
    "matrix_from",
    "mixed_arithmetic",
    "shape_from_dims",
]

#: Suffixes of the codes :func:`bind` reports, after the reader's prefix.
CODES = (
    "UNKNOWN_ARGUMENT",
    "MISSING_ARGUMENT",
    "REPEATED_ARGUMENT",
    "POSITIONAL_ARGUMENT",
    "ARGUMENT_TYPE",
    "OPTION_VALUE",
    "UNKNOWN_SYMBOL",
    "DEPRECATED_ARGUMENT",
    "DEPRECATED_OPTION",
    "INTEGER_FOR_REAL",
    "UNEVALUATED_ARGUMENT",
)

#: Elements of a vector argument.
_VECTOR_SIZE = 3


class ArgType(StrEnum):
    """The type of one argument, as the language declares it."""

    REAL = "REAL"
    INTEGER = "INTEGER"
    LOGICAL = "LOGICAL"
    STRING = "STRING"
    STRING_LIST = "STRING list"
    """One string holding a comma-separated list of option values."""
    VECTOR = "REAL vector"
    """Three REALs: a literal, or a POINT."""
    REALS = "REAL list"
    """REALs of any number: a literal, or a REAL vector."""
    MATRIX = "REAL matrix"
    """The name of a REAL declared with two dimensions."""
    SYMBOL = "symbol"
    """The name of a symbol of one of the parameter's kinds."""
    SYMBOL_LIST = "symbol list"
    """``{a, b}``: names of symbols of the parameter's kinds."""
    NAMES = "name list"
    """``{"a", "b:face2"}``: references to geometry, as strings or names."""
    INTEGER_LIST = "INTEGER list"
    """``{1, 3, 1}``: INTEGERs of any number."""
    LOGICAL_LIST = "LOGICAL list"
    """``{TRUE, FALSE}``: LOGICALs of any number."""
    REAL_OR_PROPERTY = "REAL or PROPERTY"
    OUT_INTEGER = "INTEGER variable"
    """An INTEGER variable the procedure writes into."""


@dataclass(frozen=True, kw_only=True)
class Param:
    """One named argument of a procedure."""

    name: str
    type: ArgType
    required: bool = False
    aliases: tuple[str, ...] = ()
    """Deprecated spellings of the name, read as this parameter."""
    choices: tuple[str, ...] = ()
    """The option values of a STRING, in their canonical spelling."""
    synonyms: Mapping[str, str] = field(default_factory=dict)
    """Deprecated option values and the canonical one each stands for."""
    kinds: tuple[str, ...] = ()
    """The declaration kinds a SYMBOL argument may name."""
    columns: int | None = None
    """The width a MATRIX must have, when it has to have one."""
    deprecated: bool = False
    """The parameter itself is deprecated (still read)."""


@dataclass(frozen=True)
class Signature:
    """A procedure's parameters."""

    name: str
    params: tuple[Param, ...]

    def lookup(self, spelled: str) -> tuple[Param, bool] | None:
        """The parameter *spelled* names, and whether it was a deprecated alias."""
        key = spelled.lower()
        for param in self.params:
            if param.name == key:
                return param, False
            if key in param.aliases:
                return param, True
        return None


@dataclass(frozen=True)
class Matrix:
    """A REAL matrix with its shape; values row by row."""

    shape: tuple[int, int]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        rows, columns = self.shape
        if rows < 1 or columns < 1 or rows * columns != len(self.values):
            msg = f"a {rows} x {columns} matrix cannot hold {len(self.values)} values"
            raise ValueError(msg)

    @classmethod
    def zeros(cls, shape: tuple[int, int]) -> Matrix:
        """A matrix of zeros, as a declaration without a value leaves it."""
        return cls(shape, (0.0,) * (shape[0] * shape[1]))

    def rows(self) -> tuple[tuple[float, ...], ...]:
        """The rows, first to last."""
        width = self.shape[1]
        return tuple(self.values[i : i + width] for i in range(0, len(self.values), width))

    def position(self, row: int, column: int) -> int:
        """The place in :attr:`values` of element ``[row, column]``, counted from one."""
        rows, columns = self.shape
        if not (1 <= row <= rows and 1 <= column <= columns):
            msg = f"[{row}, {column}] is outside a {rows} x {columns} matrix"
            raise EvaluationError(msg)
        return (row - 1) * columns + column - 1

    def with_element(self, row: int, column: int, value: float) -> Matrix:
        """A copy with element ``[row, column]`` set to *value*."""
        values = list(self.values)
        values[self.position(row, column)] = value
        return Matrix(self.shape, tuple(values))


@dataclass(frozen=True)
class Reference:
    """A symbol named as an argument, with its declaration kind."""

    kind: str
    name: str


type Bound = Value | Matrix | Reference | tuple[Reference, ...]


@dataclass(frozen=True)
class BoundArgument:
    """One argument as bound: its value, the expression and the spelling written."""

    param: Param
    value: Bound
    expr: ast.Expr
    spelled: str


@dataclass
class Binding:
    """The arguments of one call, bound against a signature."""

    signature: Signature
    arguments: dict[str, BoundArgument] = field(default_factory=dict)
    """By parameter name; only the arguments that bound."""
    outputs: dict[str, str] = field(default_factory=dict)
    """Parameter name -> the variable the procedure writes into."""
    refused: dict[str, str] = field(default_factory=dict)
    """Argument as written -> why it did not bind."""
    missing: tuple[str, ...] = ()
    """Mandatory parameters the call does not give."""
    rejected: tuple[str, ...] = ()
    """Arguments in error: any one refuses the whole call, as the language does."""

    def __contains__(self, name: object) -> bool:
        return name in self.arguments

    def get(self, name: str) -> Bound | None:
        """The bound value of *name*, or None when the call does not give it."""
        found = self.arguments.get(name)
        return None if found is None else found.value

    @property
    def complete(self) -> bool:
        """Every mandatory parameter is given and bound, and nothing refuses the call."""
        return (
            not self.missing
            and not self.rejected
            and not any(
                param.required and param.name not in self.arguments
                for param in self.signature.params
            )
        )


class BindingScope(Protocol):
    """What :func:`bind` asks of the reader."""

    def value(self, expr: ast.Expr, line: int) -> Value | None:
        """Evaluate *expr*; None -- reported by the reader -- when it cannot."""

    def kind_of(self, name: str) -> str | None:
        """The declaration kind of *name*, upper case; None when it is not declared."""

    def matrix(self, name: str) -> Matrix | None:
        """The REAL matrix *name* holds; None when it holds none."""


def bind(
    signature: Signature,
    call: ast.Call | ast.CallStmt,
    scope: BindingScope,
    diagnostics: DiagnosticCollector,
    *,
    prefix: str,
) -> Binding:
    """Bind *call*'s arguments to *signature*, naming every one that does not bind."""
    binder = _Binder(signature, call, scope, diagnostics, prefix)
    return binder.run()


class _Binder:
    def __init__(
        self,
        signature: Signature,
        call: ast.Call | ast.CallStmt,
        scope: BindingScope,
        diagnostics: DiagnosticCollector,
        prefix: str,
    ) -> None:
        self.signature = signature
        self.call = call
        self.scope = scope
        self.diagnostics = diagnostics
        self.prefix = prefix
        self.binding = Binding(signature)
        self._line = call.line
        """The line of the argument being bound, which the diagnostics name."""

    def run(self) -> Binding:
        call = self.call
        if call.positional:
            self._refuse(
                "POSITIONAL_ARGUMENT",
                "(positional)",
                f"{self.signature.name} takes named arguments only; "
                f"{len(call.positional)} unnamed argument(s); the call is not applied",
            )
        for spelled, expr in call.args.items():
            self._line = expr.line or call.line
            found = self.signature.lookup(spelled)
            if found is None:
                self._refuse(
                    "UNKNOWN_ARGUMENT",
                    spelled,
                    f"{self.signature.name} has no argument '{spelled}'; the call is not applied",
                )
                continue
            param, via_alias = found
            if param.name in self.binding.arguments or param.name in self.binding.refused:
                self._refuse(
                    "REPEATED_ARGUMENT",
                    spelled,
                    f"{self.signature.name}: '{spelled}' gives '{param.name}' a second time; "
                    "the call is not applied",
                )
                continue
            if via_alias or param.deprecated:
                self._info(
                    "DEPRECATED_ARGUMENT",
                    f"{self.signature.name}: '{spelled}' is a deprecated spelling"
                    + (f", read as '{param.name}'" if via_alias else "; it is still read"),
                )
            self._bind_one(param, spelled, expr)
        self._line = call.line
        missing = tuple(
            param.name
            for param in self.signature.params
            if param.required and param.name not in _call_names(self.signature, call.args)
        )
        if missing:
            self.binding.missing = missing
            self.diagnostics.error(
                f"{self.prefix}_MISSING_ARGUMENT",
                f"{self.signature.name} needs {', '.join(missing)}; the call was not applied",
                line=call.line,
            )
        return self.binding

    # -- one argument -----------------------------------------------------

    def _bind_one(self, param: Param, spelled: str, expr: ast.Expr) -> None:
        try:
            value = self._bound(param, spelled, expr)
        except _MistypedError as exc:
            self._refuse(
                "ARGUMENT_TYPE",
                spelled,
                f"{self.signature.name}: '{spelled}' takes a {param.type.value}, and {exc}; "
                "the call is not applied",
            )
            return
        if value is None:
            return
        if param.type is ArgType.OUT_INTEGER and isinstance(value, Reference):
            self.binding.outputs[param.name] = value.name
        self.binding.arguments[param.name] = BoundArgument(param, value, expr, spelled)

    def _bound(self, param: Param, spelled: str, expr: ast.Expr) -> Bound | None:
        """The value of one argument; None when it is refused (reported here)."""
        if param.type in (ArgType.SYMBOL, ArgType.OUT_INTEGER, ArgType.MATRIX):
            return self._named(param, spelled, expr)
        if param.type is ArgType.SYMBOL_LIST:
            items = expr.items if isinstance(expr, ast.Array | ast.Vector) else (expr,)
            found = [self._named(param, spelled, item) for item in items]
            references = tuple(item for item in found if isinstance(item, Reference))
            return references if len(references) == len(found) else None
        if param.type is ArgType.REAL_OR_PROPERTY and (prop := self._property(expr)):
            return prop
        value = self._evaluated(param, spelled, expr)
        if value is None:
            return None
        if param.type in (ArgType.STRING, ArgType.STRING_LIST):
            return self._text(param, spelled, value)
        return _CHECKS[param.type](self, spelled, value)

    def _evaluated(self, param: Param, spelled: str, expr: ast.Expr) -> Value | None:
        """*expr*'s value; None, with the call refused, when it has none or mixes types."""
        if param.type in _REAL_TYPES and mixed_arithmetic(expr, self.scope.kind_of):
            self._refuse(
                "INTEGER_FOR_REAL",
                spelled,
                f"{self.signature.name}: '{spelled}' mixes INTEGER and REAL in its arithmetic, "
                "which the language does not allow; the call is not applied",
            )
            return None
        value = self.scope.value(expr, self._line)
        if value is None:
            self._refuse(
                "UNEVALUATED_ARGUMENT",
                spelled,
                f"{self.signature.name}: '{spelled}' cannot be evaluated (the diagnostic before "
                "says why); the call is not applied",
            )
        return value

    def _named(self, param: Param, spelled: str, expr: ast.Expr) -> Bound | None:
        """A SYMBOL, a MATRIX or an INTEGER variable: the argument must be a bare name."""
        if not (isinstance(expr, ast.Ref) and len(expr.path) == 1):
            raise _MistypedError("it must be the name of a symbol")
        name = expr.name
        kind = self.scope.kind_of(name)
        if kind is None:
            self._refuse(
                "UNKNOWN_SYMBOL",
                spelled,
                f"{self.signature.name}: '{spelled}' names '{name}', which is not declared; "
                "the call is not applied",
            )
            return None
        if param.type is ArgType.MATRIX:
            matrix = self.scope.matrix(name)
            if matrix is None or kind != "REAL":
                raise _MistypedError(f"'{name}' is not a REAL matrix")
            if param.columns is not None and matrix.shape[1] != param.columns:
                raise _MistypedError(
                    f"'{name}' has {matrix.shape[1]} columns, where {param.columns} are needed"
                )
            return matrix
        wanted = ("INTEGER",) if param.type is ArgType.OUT_INTEGER else param.kinds
        if kind not in wanted:
            raise _MistypedError(f"'{name}' is a {kind}")
        return Reference(kind, name)

    def _text(self, param: Param, spelled: str, value: Value) -> Bound | None:
        if not isinstance(value, str):
            raise _MistypedError(f"{value!r} is not a STRING")
        if param.type is ArgType.STRING_LIST:
            options = [self._option(param, spelled, part.strip()) for part in value.split(",")]
            if any(option is None for option in options):
                return None
            return ", ".join(option for option in options if option is not None)
        return self._option(param, spelled, value) if param.choices else value

    def _real(self, spelled: str, value: Value) -> Bound | None:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise _MistypedError(f"{value!r} is not a REAL")
        if isinstance(value, int):
            # The language has no mixed arithmetic: an INTEGER where a REAL is
            # due is a syntax error, and the source tool refuses the whole call.
            self._refuse(
                "INTEGER_FOR_REAL",
                spelled,
                f"{self.signature.name}: '{spelled}' is given the INTEGER {value} where a REAL is "
                f"due (write {value}.0); the source tool refuses the whole call, and so it is "
                "not applied",
            )
            return None
        return float(value)

    def _integer(self, spelled: str, value: Value) -> Bound:
        del spelled
        if isinstance(value, bool) or not isinstance(value, int):
            raise _MistypedError(f"{value!r} is not an INTEGER")
        return value

    def _logical(self, spelled: str, value: Value) -> Bound:
        del spelled
        if not isinstance(value, bool):
            raise _MistypedError(f"{value!r} is not TRUE or FALSE")
        return value

    def _vector(self, spelled: str, value: Value) -> Bound | None:
        if (
            not isinstance(value, tuple)
            or len(value) != _VECTOR_SIZE
            or any(isinstance(v, bool) or not isinstance(v, int | float) for v in value)
        ):
            raise _MistypedError(f"{value!r} is not three REALs")
        return self._reals_of(spelled, value)

    def _reals_of(self, spelled: str, items: tuple[Value, ...]) -> Bound | None:
        """REALs as given; an INTEGER among them refuses the call, as a scalar one does."""
        whole = [v for v in items if isinstance(v, int) and not isinstance(v, bool)]
        if whole:
            self._refuse(
                "INTEGER_FOR_REAL",
                spelled,
                f"{self.signature.name}: '{spelled}' holds the INTEGER {whole[0]} among REALs; "
                "the source tool refuses the whole call, and so it is not applied",
            )
            return None
        return tuple(float(v) for v in items if isinstance(v, float))

    def _reals(self, spelled: str, value: Value) -> Bound | None:
        items = value if isinstance(value, tuple) else (value,)
        if not items or any(isinstance(v, bool) or not isinstance(v, int | float) for v in items):
            raise _MistypedError(f"{value!r} is not a list of REALs")
        return self._reals_of(spelled, items)

    def _names(self, spelled: str, value: Value) -> Bound:
        del spelled
        items = value if isinstance(value, tuple) else (value,)
        if not all(isinstance(item, str) for item in items):
            raise _MistypedError("it must list references as strings")
        return tuple(item for item in items if isinstance(item, str))

    def _integers(self, spelled: str, value: Value) -> Bound:
        del spelled
        items = value if isinstance(value, tuple) else (value,)
        if any(isinstance(item, bool) or not isinstance(item, int) for item in items):
            raise _MistypedError(f"{value!r} is not a list of INTEGERs")
        return tuple(item for item in items if isinstance(item, int))

    def _logicals(self, spelled: str, value: Value) -> Bound:
        del spelled
        items = value if isinstance(value, tuple) else (value,)
        if not all(isinstance(item, bool) for item in items):
            raise _MistypedError(f"{value!r} is not a list of TRUE / FALSE")
        return tuple(item for item in items if isinstance(item, bool))

    def _option(self, param: Param, spelled: str, value: str) -> str | None:
        key = value.strip().upper()
        for choice in param.choices:
            if choice.upper() == key:
                return choice
        for old, new in param.synonyms.items():
            if old.upper() == key:
                self._info(
                    "DEPRECATED_OPTION",
                    f'{self.signature.name}: {spelled} = "{value}" is deprecated; read as "{new}"',
                )
                return new
        self._refuse(
            "OPTION_VALUE",
            spelled,
            f'{self.signature.name}: {spelled} = "{value}" is not one of '
            + ", ".join(f'"{choice}"' for choice in param.choices)
            + "; the argument is not read, the rest of the call applies",
            whole=False,
        )
        return None

    # -- helpers ----------------------------------------------------------

    def _property(self, expr: ast.Expr) -> Reference | None:
        """*expr* as a PROPERTY it names; None when it names none."""
        if (
            isinstance(expr, ast.Ref)
            and len(expr.path) == 1
            and self.scope.kind_of(expr.name) == "PROPERTY"
        ):
            return Reference("PROPERTY", expr.name)
        return None

    def _refuse(self, code: str, spelled: str, message: str, *, whole: bool = True) -> None:
        """Name an argument in error; with *whole* the call is refused with it."""
        self.binding.refused[spelled] = message
        if whole and spelled not in self.binding.rejected:
            self.binding.rejected = (*self.binding.rejected, spelled)
        self.diagnostics.error(f"{self.prefix}_{code}", message, line=self._line)

    def _info(self, code: str, message: str) -> None:
        self.diagnostics.info(f"{self.prefix}_{code}", message, line=self._line)


class _MistypedError(Exception):
    """An argument's value is not of its parameter's type; the text says why."""


#: The check of each evaluated type that is not a STRING.
#: The types whose values are REALs, which INTEGER arithmetic may not give.
_REAL_TYPES = frozenset({ArgType.REAL, ArgType.REAL_OR_PROPERTY, ArgType.VECTOR, ArgType.REALS})

#: Operators of arithmetic, whose two sides must be of one type.
_ARITHMETIC = frozenset({"+", "-", "*", "/"})

#: Predefined functions whose result is a REAL whatever they are given, and those of INTEGER.
_REAL_FUNCTIONS = frozenset(
    {
        "ABS",
        "ACOS",
        "ALOG10",
        "ASIN",
        "ATAN",
        "ATAN2",
        "COS",
        "DEG",
        "EXP",
        "LOG",
        "LOG10",
        "RAD",
        "REAL",
        "SIN",
        "SQRT",
        "TAN",
    }
)
_INTEGER_FUNCTIONS = frozenset({"INT", "LEN"})


def expression_type(expr: ast.Expr, kind_of: Callable[[str], str | None]) -> str | None:
    """``"INTEGER"`` or ``"REAL"`` when *expr*'s type is known from its literals and names."""
    found: str | None = None
    if isinstance(expr, ast.Num):
        found = "INTEGER" if isinstance(expr.value, int) else "REAL"
    elif isinstance(expr, ast.Ref | ast.Index):
        target = expr if isinstance(expr, ast.Ref) else expr.target
        kind = kind_of(target.name) if len(target.path) == 1 else None
        found = kind if kind in ("INTEGER", "REAL") else None
    elif isinstance(expr, ast.UnaryOp) and expr.op in "+-":
        found = expression_type(expr.operand, kind_of)
    elif isinstance(expr, ast.BinOp) and expr.op in _ARITHMETIC | {"**"}:
        left = expression_type(expr.left, kind_of)
        found = left if left == expression_type(expr.right, kind_of) else None
    elif isinstance(expr, ast.Call) and not expr.args:
        name = expr.name.upper()
        if name in _REAL_FUNCTIONS:
            found = "REAL"
        elif name in _INTEGER_FUNCTIONS:
            found = "INTEGER"
        elif name == "EVAL" and len(expr.positional) == 1:
            found = expression_type(expr.positional[0], kind_of)
    return found


def mixed_arithmetic(expr: ast.Expr, kind_of: Callable[[str], str | None]) -> bool:
    """*expr* adds, subtracts, multiplies or divides an INTEGER with a REAL somewhere.

    Only types known from literals and declared names count; a power is left out
    (whether the language takes ``x ** 2`` with a REAL ``x`` is not established).
    """
    pending: list[ast.Expr] = [expr]
    while pending:
        current = pending.pop()
        if isinstance(current, ast.BinOp):
            if current.op in _ARITHMETIC and {
                expression_type(current.left, kind_of),
                expression_type(current.right, kind_of),
            } == {"INTEGER", "REAL"}:
                return True
            pending.extend((current.left, current.right))
        elif isinstance(current, ast.UnaryOp):
            pending.append(current.operand)
        elif isinstance(current, ast.Vector | ast.Array):
            pending.extend(current.items)
        elif isinstance(current, ast.Call):
            pending.extend((*current.args.values(), *current.positional))
        elif isinstance(current, ast.Index):
            pending.extend(current.indices)
    return False


_CHECKS: dict[ArgType, Callable[[_Binder, str, Value], Bound | None]] = {
    ArgType.REAL: _Binder._real,
    ArgType.REAL_OR_PROPERTY: _Binder._real,
    ArgType.INTEGER: _Binder._integer,
    ArgType.LOGICAL: _Binder._logical,
    ArgType.VECTOR: _Binder._vector,
    ArgType.NAMES: _Binder._names,
    ArgType.REALS: _Binder._reals,
    ArgType.INTEGER_LIST: _Binder._integers,
    ArgType.LOGICAL_LIST: _Binder._logicals,
}


def _call_names(signature: Signature, args: Mapping[str, ast.Expr]) -> set[str]:
    """The parameter names a call's arguments give, aliases resolved."""
    names = set()
    for spelled in args:
        found = signature.lookup(spelled)
        if found is not None:
            names.add(found[0].name)
    return names


def shape_from_dims(dims: Iterable[Value]) -> tuple[int, ...]:
    """The shape of a declaration's dimensions, each a positive INTEGER."""
    shape = []
    for size in dims:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            msg = f"a dimension must be a positive INTEGER, not {size!r}"
            raise EvaluationError(msg)
        shape.append(size)
    return tuple(shape)


def matrix_from(value: Value, shape: Sequence[int]) -> Matrix:
    """The matrix *value* fills, row by row, as the language fills a matrix.

    *value* is the flat list of every element -- the language's form -- or a
    list of rows.
    """
    if len(shape) != 2:
        msg = f"a matrix has two dimensions, not {len(shape)}"
        raise EvaluationError(msg)
    rows, columns = shape
    if not isinstance(value, tuple):
        msg = f"a {rows} x {columns} matrix cannot take {value!r}"
        raise EvaluationError(msg)
    flat: list[Value] = []
    for item in value:
        flat.extend(item if isinstance(item, tuple) else (item,))
    if len(flat) != rows * columns or any(
        isinstance(item, bool) or not isinstance(item, int | float) for item in flat
    ):
        msg = f"a {rows} x {columns} matrix cannot take these {len(flat)} values"
        raise EvaluationError(msg)
    return Matrix(
        (rows, columns), tuple(float(item) for item in flat if isinstance(item, int | float))
    )
