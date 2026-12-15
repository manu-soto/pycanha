"""``$ARRAYS`` of an ESATAN analysis file.

An array definition is ``[type*] NAME[(dim, ...)] [/SIZE = n/] = v1, v2, ...;``.
Its type comes from the definition, else from the ``$REAL`` / ``$INTEGER`` /
``$CHARACTER`` section it is in, else from its first value.  The values fill
the array in Fortran order -- the first index varies fastest -- and ``m@v``
stands for ``m`` copies of ``v``; a line end stands for a comma.  The array
holds as many elements as its dimensions, its ``SIZE`` or its values call for,
whichever is most; the elements no value reaches are undefined.

A ``$TABLE`` array tabulates one value against one, two or three independent
variables, which ESATAN-TMS reads only through its interpolation routines.
:func:`parse_table` reads the forms with one and two variables into the list
of points they define.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Final

import numpy as np

from .preprocessor import esatan_float

__all__ = ["ArrayDefinitionError", "DeckArray", "DeckTable", "parse_definition", "parse_table"]

_DEFINITION_RE = re.compile(
    r"^(?:(?P<type>REAL|INTEGER|CHARACTER)\s*\*\s*)?"
    r"(?P<name>[A-Za-z_]\w*)\s*"
    r"(?:\((?P<dims>[^()]*)\)\s*)?"
    r"(?P<units>\[[^\]]*\]\s*)?"
    r"(?:/(?P<slashed>[^/]*)/\s*)?"
    r"(?:=\s*(?P<values>.*))?$",
    re.DOTALL | re.IGNORECASE,
)
_SIZE_RE = re.compile(r"^\s*SIZE\s*=\s*(\d+)\s*$", re.IGNORECASE)
_TOKEN_RE = re.compile(r"'(?:[^']|'')*'|[^,\s]+")
_INTEGER_RE = re.compile(r"^[+-]?\d+$")
#: The most independent variables of a ``$TABLE`` this module reads.
_MAX_TABLE_VARIABLES: Final[int] = 2
_ASSIGNMENT_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*$", re.DOTALL)
_TABLE_HEAD_RE = re.compile(
    r"^\s*(?:TABLE\s*\*\s*)?([A-Za-z_]\w*)\s*\(([^()]*)\)\s*(/\s*DEFERRED\s*/)?\s*(.*)$",
    re.DOTALL | re.IGNORECASE,
)


class ArrayDefinitionError(ValueError):
    """An array definition that cannot be read."""


@dataclass(frozen=True)
class DeckArray:
    """One array of ``$ARRAYS``, as written.

    ``values`` are the given values in Fortran order; ``length`` is the number
    of elements the array holds, the given ones first.
    """

    name: str
    type: str
    dims: tuple[int, ...]
    length: int
    values: tuple[float | int | str, ...]

    def element(self, indices: tuple[int, ...]) -> float | int | str | None:
        """The element at 1-based ``indices``, or ``None`` when it is undefined.

        A single index addresses the array as one-dimensional storage, as
        Fortran does with a whole array; otherwise there must be one index per
        dimension, each within it.
        """
        if len(indices) == 1:
            flat = indices[0] - 1
            if not 0 <= flat < self.length:
                msg = f"{self.name}({indices[0]}) is outside the array (1..{self.length})"
                raise ArrayDefinitionError(msg)
        else:
            if len(indices) != len(self.dims):
                msg = f"{self.name}: {len(indices)} indices for {len(self.dims)} dimensions"
                raise ArrayDefinitionError(msg)
            flat = 0
            stride = 1
            for index, dim in zip(indices, self.dims, strict=True):
                if not 1 <= index <= dim:
                    msg = f"{self.name}{indices}: index {index} is outside 1..{dim}"
                    raise ArrayDefinitionError(msg)
                flat += (index - 1) * stride
                stride *= dim
        return self.values[flat] if flat < len(self.values) else None

    def as_array(self) -> np.ndarray:
        """The array as numpy: shape ``reversed(dims)``, so ``a[j-1, i-1]`` is ``NAME(i, j)``.

        Undefined elements are NaN (REAL), 0 (INTEGER) or ``''`` (CHARACTER).
        A one-dimensional array has shape ``(length,)``; values given beyond
        the dimensions of a larger one are left out of its shape.
        """
        if self.type == "CHARACTER":
            flat: np.ndarray = np.full(self.length, "", dtype=object)
        elif self.type == "INTEGER":
            flat = np.zeros(self.length, dtype=np.int64)
        else:
            flat = np.full(self.length, np.nan, dtype=np.float64)
        flat[: len(self.values)] = self.values
        if self.type == "CHARACTER":
            flat = flat.astype(str)
        if len(self.dims) <= 1:
            return flat
        return flat[: math.prod(self.dims)].reshape(tuple(reversed(self.dims)))


@dataclass(frozen=True)
class DeckTable:
    """A ``$TABLE`` array: the value tabulated at each point of its variables.

    ``points`` has one row per tabulated value: the independent variables in
    the order of ``variables``, then the value.
    """

    name: str
    variables: tuple[str, ...]
    points: np.ndarray


def parse_table(definition: str) -> DeckTable | str:
    """Read one ``$TABLE`` definition; a ``/DEFERRED/`` table returns its name.

    One independent variable: ``V(X) x1, v1, x2, v2, ...``.  Two: a list of
    values of one variable (``P = p1, p2, ...``) and, for each value of the
    other, as many values as the list has (``T = t1, v1, v2, ...``); a new
    list of the first variable may be given at any point.  A row whose
    length does not match the list, and three variables, raise
    :class:`ArrayDefinitionError`.
    """
    head = _TABLE_HEAD_RE.match(definition)
    if head is None:
        msg = f"cannot read {definition.strip()[:60]!r} as a $TABLE definition"
        raise ArrayDefinitionError(msg)
    name = head.group(1)
    if head.group(3):
        return name
    variables = tuple(v.strip() for v in head.group(2).split(",") if v.strip())
    items = [item.strip() for item in head.group(4).replace("\n", " ").split(",") if item.strip()]
    if len(variables) > _MAX_TABLE_VARIABLES:
        msg = f"{name}: $TABLE arrays of {len(variables)} independent variables are not read"
        raise ArrayDefinitionError(msg)
    if len(variables) == 1:
        points = _one_variable(name, items)
    else:
        points = _two_variables(name, variables, items)
    return DeckTable(name, variables, np.asarray(points, dtype=np.float64))


def parse_definition(definition: str, section_type: str | None) -> DeckArray | str:
    """Read one array definition; a ``/DEFERRED/`` array returns its name.

    ``section_type`` is the type of the section the definition is in, or
    ``None`` outside any.  Raises :class:`ArrayDefinitionError` when the
    definition cannot be read.
    """
    match = _DEFINITION_RE.match(definition.strip())
    if match is None:
        msg = f"cannot read {definition.strip()[:60]!r} as an array definition"
        raise ArrayDefinitionError(msg)
    name = match.group("name")
    if match.group("units"):
        msg = f"{name}: unit designators {match.group('units').strip()} could not be converted"
        raise ArrayDefinitionError(msg)
    slashed = (match.group("slashed") or "").strip()
    if slashed.upper() == "DEFERRED":
        return name
    size = 0
    if slashed:
        size_match = _SIZE_RE.match(slashed)
        if size_match is None:
            msg = f"{name}: cannot read /{slashed}/"
            raise ArrayDefinitionError(msg)
        size = int(size_match.group(1))
    if match.group("values") is None:
        msg = f"{name}: no values given"
        raise ArrayDefinitionError(msg)
    dims = _dims(name, match.group("dims"))
    tokens = _tokens(match.group("values"))
    array_type = (match.group("type") or section_type or _implied_type(tokens)).upper()
    values = tuple(_value(name, array_type, token) for token in tokens)
    length = max(math.prod(dims) if dims else 0, size, len(values))
    return DeckArray(name, array_type, dims, length, values)


def _dims(name: str, text: str | None) -> tuple[int, ...]:
    if text is None or not text.strip():
        return ()
    try:
        dims = tuple(int(part) for part in text.split(","))
    except ValueError as exc:
        msg = f"{name}: dimensions ({text}) are not integers"
        raise ArrayDefinitionError(msg) from exc
    if any(dim < 1 for dim in dims):
        msg = f"{name}: dimensions ({text}) must be positive"
        raise ArrayDefinitionError(msg)
    return dims


def _tokens(text: str) -> list[str]:
    """The values of a definition; ``m@v`` expanded, a line end taken as a comma."""
    out: list[str] = []
    for token in _TOKEN_RE.findall(re.sub(r"\s*@\s*", "@", text)):
        count, at, value = token.partition("@")
        if at and _INTEGER_RE.match(count):
            out.extend([value] * int(count))
        else:
            out.append(token)
    return out


def _implied_type(tokens: list[str]) -> str:
    if not tokens:
        return "REAL"
    first = tokens[0]
    if first.startswith("'"):
        return "CHARACTER"
    return "INTEGER" if _INTEGER_RE.match(first) else "REAL"


def _value(name: str, array_type: str, token: str) -> float | int | str:
    if array_type == "CHARACTER":
        if len(token) >= 2 and token[0] == token[-1] == "'":
            return token[1:-1].replace("''", "'")
        msg = f"{name}: {token!r} is not a character literal"
        raise ArrayDefinitionError(msg)
    try:
        number = esatan_float(token)
    except ValueError as exc:
        msg = f"{name}: {token!r} is not a number"
        raise ArrayDefinitionError(msg) from exc
    if array_type == "INTEGER":
        if not number.is_integer():
            msg = f"{name}: {token!r} in an INTEGER array"
            raise ArrayDefinitionError(msg)
        return int(number)
    return number


def _number(name: str, text: str) -> float:
    try:
        return esatan_float(text)
    except ValueError as exc:
        msg = f"{name}: {text!r} is not a number"
        raise ArrayDefinitionError(msg) from exc


def _one_variable(name: str, items: list[str]) -> list[tuple[float, ...]]:
    if any("=" in item for item in items) or len(items) % 2:
        msg = f"{name}: a table of one variable is a list of x, v pairs"
        raise ArrayDefinitionError(msg)
    numbers = [_number(name, item) for item in items]
    return [(numbers[i], numbers[i + 1]) for i in range(0, len(numbers), 2)]


def _two_variables(
    name: str, variables: tuple[str, ...], items: list[str]
) -> list[tuple[float, ...]]:
    """Points of a table of two variables: a list of one, then rows of the other.

    The variable of the first list is the list variable throughout: another
    list of it replaces the current one, and every group of the other
    variable is a row with one value per listed one.
    """
    groups: list[tuple[str, list[float]]] = []
    for item in items:
        assignment = _ASSIGNMENT_RE.match(item)
        if assignment is not None:
            variable = assignment.group(1)
            if variable not in variables:
                msg = f"{name}: {variable} is not one of its variables {variables}"
                raise ArrayDefinitionError(msg)
            groups.append((variable, [_number(name, assignment.group(2))]))
        elif groups:
            groups[-1][1].append(_number(name, item))
        else:
            msg = f"{name}: values before the first variable"
            raise ArrayDefinitionError(msg)
    points: list[tuple[float, ...]] = []
    list_variable = groups[0][0] if groups else ""
    listed: list[float] = []
    for variable, numbers in groups:
        if variable == list_variable:
            listed = numbers
            continue
        if len(numbers) != len(listed) + 1:
            msg = (
                f"{name}: the row {variable} = {numbers[0]!r} has {len(numbers) - 1} values for "
                f"a list of {len(listed)}"
            )
            raise ArrayDefinitionError(msg)
        fixed = numbers[0]
        for listed_value, value in zip(listed, numbers[1:], strict=True):
            at = {variable: fixed, list_variable: listed_value}
            points.append((at[variables[0]], at[variables[1]], value))
    if not points:
        msg = f"{name}: no tabulated values"
        raise ArrayDefinitionError(msg)
    return points
