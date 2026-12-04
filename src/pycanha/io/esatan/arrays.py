"""``$ARRAYS`` of an ESATAN analysis file.

An array definition is ``[type*] NAME[(dim, ...)] [/SIZE = n/] = v1, v2, ...;``.
Its type comes from the definition, else from the ``$REAL`` / ``$INTEGER`` /
``$CHARACTER`` section it is in, else from its first value.  The values fill
the array in Fortran order -- the first index varies fastest -- and ``m@v``
stands for ``m`` copies of ``v``; a line end stands for a comma.  The array
holds as many elements as its dimensions, its ``SIZE`` or its values call for,
whichever is most; the elements no value reaches are undefined.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .preprocessor import esatan_float

__all__ = ["ArrayDefinitionError", "DeckArray", "parse_definition"]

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
