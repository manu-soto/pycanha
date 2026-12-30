"""Places a statement can read and write: variables, array elements, entities.

Fortran passes arguments by reference, and an assignment's target can be a
local variable, an array element, a substring or a model entity.  All of them
are a :class:`Ref`: something with a Fortran type that can be read and, unless
it is an expression's value, assigned.  Assigning converts the value to the
place's type with the Fortran rules (:func:`.ftypes.convert`).

:class:`FArray` is an array in Fortran's column-major order with its declared
bounds; whole arrays are passed to library routines as they are.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType, Value, convert

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = [
    "ArrayElement",
    "CName",
    "Constant",
    "FArray",
    "Ref",
    "Substring",
    "Table",
    "Variable",
]


#: A character of a text that no statement has given yet.
_NOT_GIVEN = "\0"


class Ref:
    """A readable and, unless read-only, assignable place of a known type."""

    ftype: FType
    length: int | None = None
    """CHARACTER length, ``None`` for other types (and for a free length)."""

    def describe(self) -> str:
        """How messages name this place."""
        raise NotImplementedError

    def get(self) -> Value:
        """The current value."""
        raise NotImplementedError

    def held(self) -> Value | None:
        """The value, ``None`` before any; a text may lack some of its characters."""
        return self.get()

    def set(self, value: Value) -> None:
        """Assign ``value``, converted to this place's type."""
        self._store(convert(value, self.ftype, self.length))

    def _store(self, value: Value) -> None:
        del value
        msg = f"{self.describe()} cannot be assigned"
        raise OpsRuntimeError(msg, code="OPS_READ_ONLY")


def _given(value: Value | None, place: Ref) -> Value:
    """``value``, which ``place`` holds, if a statement has given it, and all of it."""
    if value is None:
        msg = f"{place.describe()} is used before it is given a value"
        raise OpsRuntimeError(msg, code="OPS_UNDEFINED")
    if isinstance(value, str) and _NOT_GIVEN in value:
        msg = f"{place.describe()} is used before all its characters are given"
        raise OpsRuntimeError(msg, code="OPS_UNDEFINED")
    return value


class Variable(Ref):
    """A local scalar; reading it before any assignment is an error."""

    def __init__(self, name: str, ftype: FType, length: int | None = None) -> None:
        self.name = name
        self.ftype = ftype
        self.length = length
        self.value: Value | None = None

    def describe(self) -> str:
        return f"variable {self.name}"

    def get(self) -> Value:
        return _given(self.value, self)

    def held(self) -> Value | None:
        return self.value

    def _store(self, value: Value) -> None:
        self.value = value


class Constant(Ref):
    """The value of an expression passed as an argument: read-only."""

    def __init__(self, value: Value, ftype: FType) -> None:
        self.value = value
        self.ftype = ftype

    def describe(self) -> str:
        return "an expression"

    def get(self) -> Value:
        return self.value


@dataclass(frozen=True, slots=True)
class CName:
    """A submodel designator passed to a library routine (``CURRENT``, ``ONLY``)."""

    name: str


class FArray:
    """An array with Fortran bounds, stored in column-major order.

    ``bounds`` holds ``(lower, upper)`` per dimension.  ``values`` defaults to
    every element undefined, as a local array starts.  An element is set through
    :meth:`element` or :meth:`store`, which keep :meth:`derived` right.  With
    ``linear``, as the model's arrays are in ESATAN, one subscript of an array
    of more dimensions counts its elements in storage order.
    """

    def __init__(
        self,
        name: str,
        ftype: FType,
        bounds: Sequence[tuple[int, int]],
        values: Sequence[Value] | None = None,
        *,
        length: int | None = None,
        linear: bool = False,
    ) -> None:
        self.name = name
        self.ftype = ftype
        self.length = length
        self.linear = linear
        self.bounds = tuple(bounds)
        if any(upper < lower for lower, upper in self.bounds) or not self.bounds:
            msg = f"array {name} has empty or reversed bounds {self.bounds}"
            raise OpsRuntimeError(msg, code="OPS_ARRAY_BOUNDS")
        self.size = math.prod(upper - lower + 1 for lower, upper in self.bounds)
        if values is None:
            self.values: list[Value | None] = [None] * self.size
        else:
            if len(values) != self.size:
                msg = f"array {name} needs {self.size} values, got {len(values)}"
                raise OpsRuntimeError(msg, code="OPS_ARRAY_BOUNDS")
            self.values = [convert(v, ftype, length) for v in values]
        self._derived: dict[Callable[[FArray], Any], Any] = {}

    @property
    def shape(self) -> tuple[int, ...]:
        """Extent of each dimension."""
        return tuple(upper - lower + 1 for lower, upper in self.bounds)

    def offset(self, indices: Sequence[int]) -> int:
        """Position of an element in storage order; an index out of bounds is an error."""
        if self.linear and len(indices) == 1:
            if not 1 <= indices[0] <= self.size:
                msg = f"index {indices[0]} of {self.name} is outside 1:{self.size}"
                raise OpsRuntimeError(msg, code="OPS_ARRAY_BOUNDS")
            return indices[0] - 1
        if len(indices) != len(self.bounds):
            msg = f"array {self.name} has {len(self.bounds)} dimensions, got {len(indices)} indices"
            raise OpsRuntimeError(msg, code="OPS_ARRAY_BOUNDS")
        offset = 0
        stride = 1
        for index, (lower, upper) in zip(indices, self.bounds, strict=True):
            if not lower <= index <= upper:
                msg = f"index {index} of {self.name} is outside {lower}:{upper}"
                raise OpsRuntimeError(msg, code="OPS_ARRAY_BOUNDS")
            offset += (index - lower) * stride
            stride *= upper - lower + 1
        return offset

    def element(self, indices: Sequence[int]) -> Ref:
        """The element at ``indices`` (Fortran subscripts)."""
        return ArrayElement(self, self.offset(indices), tuple(indices))

    def store(self, offset: int, value: Value) -> None:
        """Set the element at a position in storage order to a value of the array's type."""
        self.values[offset] = value
        self._derived.clear()

    def derived[T](self, make: Callable[[FArray], T]) -> T:
        """``make(self)``, kept until an element is set.

        For what a routine reads from a whole array at every call, such as the
        points of an interpolation table.  ``make`` is the same function at
        every call; its result is shared, so nobody changes it.
        """
        if make not in self._derived:
            self._derived[make] = make(self)
        kept: T = self._derived[make]
        return kept

    def defined_values(self) -> list[Value]:
        """Every element in storage order; an undefined one is an error."""
        out: list[Value] = []
        for i, value in enumerate(self.values):
            if value is None:
                msg = f"element {i + 1} of array {self.name} has no value"
                raise OpsRuntimeError(msg, code="OPS_UNDEFINED")
            out.append(value)
        return out


class SingleValue(FArray):
    """A place that is no array, passed to a routine's array: its only element."""

    def __init__(self, place: Ref) -> None:
        super().__init__(place.describe(), place.ftype, [(1, 1)], length=place.length)
        self.place = place


class Table(FArray):
    """A ``$TABLE`` of one variable: its x, y pairs, for the routines that interpolate in them.

    A block can pass it to them, and to no other routine: how ESATAN stores a
    table is not known, so none of its elements can be named.
    """

    def __init__(self, name: str, pairs: Sequence[float]) -> None:
        super().__init__(name, FType.DOUBLE, [(1, 2), (1, len(pairs) // 2)], pairs)

    def offset(self, indices: Sequence[int]) -> int:
        """There is none to give."""
        raise OpsUnsupportedError(
            "an element of a $TABLE",
            f"{self.name}{tuple(indices)}: {self.name} is a $TABLE, whose elements are not read",
        )


class ArraySection(FArray):
    """``base`` from one of its elements on, as an array of its own with other bounds.

    What a routine's dummy array is of the element it is passed, or of the
    whole array: the same storage, counted from there.  Its bounds may go past
    the end of ``base``, as in Fortran; an element there is an error.
    """

    def __init__(
        self, name: str, base: FArray, start: int, bounds: Sequence[tuple[int, int]]
    ) -> None:
        if isinstance(base, Table):
            raise OpsUnsupportedError(
                "a $TABLE passed to a routine that does not interpolate in it",
                f"{name} is the $TABLE {base.name}",
            )
        super().__init__(name, base.ftype, bounds, length=base.length)
        self.base = base
        self.start = start
        self.values = []  # They are those of the base.

    def element(self, indices: Sequence[int]) -> Ref:
        offset = self.start + self.offset(indices)
        if offset >= self.base.size:
            text = f"{self.name}({', '.join(map(str, indices))})"
            what = "" if isinstance(self.base, SingleValue) else "the array "
            msg = f"{text} is past the end of {what}{self.base.name}, which it is passed"
            raise OpsRuntimeError(msg, code="OPS_ARRAY_BOUNDS")
        if isinstance(self.base, SingleValue):
            return self.base.place
        return ArrayElement(self.base, offset, tuple(indices), self.name)


class ArrayElement(Ref):
    """One element of an :class:`FArray`."""

    def __init__(
        self, array: FArray, offset: int, indices: tuple[int, ...], name: str = ""
    ) -> None:
        self.name = name or array.name
        self.array = array
        self.offset = offset
        self.indices = indices
        self.ftype = array.ftype
        self.length = array.length

    def describe(self) -> str:
        return f"{self.name}({', '.join(map(str, self.indices))})"

    def get(self) -> Value:
        return _given(self.array.values[self.offset], self)

    def held(self) -> Value | None:
        return self.array.values[self.offset]

    def _store(self, value: Value) -> None:
        self.array.store(self.offset, value)


class Substring(Ref):
    """``text(lower:upper)`` of a CHARACTER place."""

    def __init__(self, base: Ref, lower: int | None, upper: int | None) -> None:
        if base.ftype is not FType.CHARACTER:
            msg = f"{base.describe()} is not CHARACTER and has no substrings"
            raise OpsRuntimeError(msg, code="OPS_TYPE")
        self.base = base
        self.ftype = FType.CHARACTER
        size = base.length if base.length is not None else len(str(base.get()))
        self.lower = 1 if lower is None else lower
        self.upper = size if upper is None else upper
        if not 1 <= self.lower <= self.upper <= size:
            msg = f"substring ({self.lower}:{self.upper}) is outside 1:{size} of {base.describe()}"
            raise OpsRuntimeError(msg, code="OPS_ARRAY_BOUNDS")
        self.length = self.upper - self.lower + 1

    def describe(self) -> str:
        return f"{self.base.describe()}({self.lower}:{self.upper})"

    def get(self) -> Value:
        return _given(self.held(), self)

    def held(self) -> Value | None:
        text = self.base.held()
        return None if text is None else str(text)[self.lower - 1 : self.upper]

    def _store(self, value: Value) -> None:
        text = self.base.held()
        text = _NOT_GIVEN * (self.base.length or self.upper) if text is None else str(text)
        self.base.set(text[: self.lower - 1] + str(value) + text[self.upper :])
