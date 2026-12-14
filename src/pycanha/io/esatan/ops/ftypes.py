"""Fortran 77 types and arithmetic, as ESATAN's compiled blocks compute them.

ESATAN translates the operations blocks to Fortran and compiles them with
gfortran, without promoting REAL to double precision.  So:

* a literal with a decimal point or an ``E`` exponent is REAL (single
  precision): ``0.1`` is 0.100000001490116..., also when it is assigned to a
  DOUBLE PRECISION variable or entity; ``0.1D0`` is double;
* an operation takes the type of its "highest" operand (INTEGER < REAL <
  DOUBLE PRECISION) and is rounded to that type: REAL * REAL is a single
  precision result;
* INTEGER / INTEGER truncates towards zero: ``1/2*10.0`` is ``0.0``;
* names not declared take their type from their first letter: I to N are
  INTEGER, every other letter DOUBLE PRECISION (ESATAN's rule; plain Fortran
  would make them REAL).

Values are Python objects whose class is the Fortran type: ``int`` (INTEGER),
:class:`numpy.float32` (REAL), ``float`` (DOUBLE PRECISION), ``bool``
(LOGICAL) and ``str`` (CHARACTER).  REAL results are computed in double and
rounded once to single precision, which is the correctly rounded single result
for ``+ - * /`` and square root.  An integer power is expanded into products,
as gfortran does.  Floating-point division by zero gives the IEEE infinity or
NaN, as the compiled code does; INTEGER division by zero and INTEGER overflow
are errors.
"""

from __future__ import annotations

import math
from enum import Enum
from fractions import Fraction

import numpy as np

from .errors import OpsRuntimeError

__all__ = [
    "FType",
    "Value",
    "arithmetic",
    "compare",
    "concatenate",
    "convert",
    "implicit_type",
    "integer",
    "logical",
    "negate",
    "real_literal",
    "type_of",
]

Value = int | float | np.float32 | bool | str

_INT_MIN = -(2**31)
_INT_MAX = 2**31 - 1


class FType(Enum):
    """The Fortran types of the operations blocks."""

    INTEGER = "INTEGER"
    REAL = "REAL"
    DOUBLE = "DOUBLE PRECISION"
    LOGICAL = "LOGICAL"
    CHARACTER = "CHARACTER"

    @property
    def numeric(self) -> bool:
        """True for INTEGER, REAL and DOUBLE PRECISION."""
        return self in _RANK


_RANK = {FType.INTEGER: 0, FType.REAL: 1, FType.DOUBLE: 2}


def implicit_type(name: str) -> FType:
    """The type of an undeclared name: I-N INTEGER, otherwise DOUBLE PRECISION."""
    return FType.INTEGER if "I" <= name[:1].upper() <= "N" else FType.DOUBLE


def type_of(value: Value) -> FType:
    """The Fortran type a value holds."""
    if isinstance(value, bool):
        return FType.LOGICAL
    if isinstance(value, int):
        return FType.INTEGER
    if isinstance(value, np.floating) and value.itemsize == 4:
        return FType.REAL
    if isinstance(value, float):
        return FType.DOUBLE
    return FType.CHARACTER


def _error(message: str, code: str = "OPS_TYPE") -> OpsRuntimeError:
    return OpsRuntimeError(message, code=code)


def integer(value: int) -> int:
    """``value`` if it fits a default INTEGER, else an overflow error."""
    if not _INT_MIN <= value <= _INT_MAX:
        msg = f"INTEGER overflow: {value} does not fit 32 bits"
        raise _error(msg, "OPS_INTEGER_OVERFLOW")
    return value


def real_literal(text: str) -> np.float32:
    """The REAL nearest to a decimal literal (round to nearest, ties to even).

    Rounding the literal through double first can differ from the compiler in
    the last bit when the decimal lies almost half-way between two REALs, so
    the decimal value itself decides.
    """
    exact = Fraction(text.upper().replace("D", "E"))
    guess = np.float32(float(exact))
    if not np.isfinite(guess):
        return guess
    below = np.nextafter(guess, np.float32(-np.inf))
    above = np.nextafter(guess, np.float32(np.inf))
    best = guess
    for candidate in (below, above):
        if not np.isfinite(candidate):
            continue
        gap = abs(Fraction(float(candidate)) - exact)
        best_gap = abs(Fraction(float(best)) - exact)
        if gap < best_gap or (gap == best_gap and _even(candidate) and not _even(best)):
            best = candidate
    return best


def _even(value: np.float32) -> bool:
    return int(np.array(value, dtype=np.float32).view(np.uint32)) % 2 == 0


def convert(value: Value, target: FType, length: int | None = None) -> Value:
    """``value`` assigned to a ``target`` variable (Fortran assignment rules).

    Numbers convert among themselves (REAL to INTEGER truncates towards zero);
    CHARACTER is padded with blanks or truncated to ``length``; any other
    mix is an error.
    """
    source = type_of(value)
    if target is FType.CHARACTER:
        if source is not FType.CHARACTER:
            raise _error(f"cannot assign a {source.value} value to a CHARACTER variable")
        text = str(value)
        return text if length is None else text[:length].ljust(length)
    if target is FType.LOGICAL:
        if source is not FType.LOGICAL:
            raise _error(f"cannot assign a {source.value} value to a LOGICAL variable")
        return value
    if not source.numeric:
        raise _error(f"cannot assign a {source.value} value to a {target.value} variable")
    number = value
    if target is FType.INTEGER:
        if isinstance(number, int):
            return number
        as_float = float(number)
        if not math.isfinite(as_float):
            raise _error(f"cannot convert {as_float} to INTEGER", "OPS_INTEGER_OVERFLOW")
        return integer(math.trunc(as_float))
    if target is FType.REAL:
        return np.float32(float(number))
    return float(number)


def _promote(left: Value, right: Value, what: str) -> FType:
    lt, rt = type_of(left), type_of(right)
    if not (lt.numeric and rt.numeric):
        raise _error(f"{what} needs numbers, not {lt.value} and {rt.value}")
    return lt if _RANK[lt] >= _RANK[rt] else rt


def arithmetic(op: str, left: Value, right: Value) -> Value:
    """``left op right`` for ``+ - * / **``, in the type of the result."""
    if op == "**":
        return _power(left, right)
    kind = _promote(left, right, f"'{op}'")
    if kind is FType.INTEGER:
        a, b = int(left), int(right)
        if op == "/":
            if b == 0:
                raise _error("INTEGER division by zero", "OPS_DIVIDE_BY_ZERO")
            quotient = abs(a) // abs(b)
            return quotient if (a >= 0) == (b >= 0) else -quotient
        return integer(a + b if op == "+" else a - b if op == "-" else a * b)
    x, y = float(left), float(right)  # a REAL widens to double exactly
    if op == "+":
        result = x + y
    elif op == "-":
        result = x - y
    elif op == "*":
        result = x * y
    else:
        result = _divide(x, y)
    return np.float32(result) if kind is FType.REAL else result


def _divide(x: float, y: float) -> float:
    if y != 0.0:
        return x / y
    if x == 0.0 or math.isnan(x):
        return math.nan
    return math.copysign(math.inf, x) * math.copysign(1.0, y)


def _power(base: Value, exponent: Value) -> Value:
    kind = _promote(base, exponent, "'**'")
    if type_of(exponent) is FType.INTEGER:
        return _integer_power(base, int(exponent), type_of(base))
    x, y = float(base), float(exponent)
    with np.errstate(all="ignore"):
        result = float(np.power(np.float64(x), np.float64(y)))
    return np.float32(result) if kind is FType.REAL else result


def _integer_power(base: Value, n: int, kind: FType) -> Value:
    if kind is FType.INTEGER:
        a = int(base)
        if n >= 0:
            return integer(a**n)
        if a == 0:
            raise _error("0 ** negative INTEGER", "OPS_DIVIDE_BY_ZERO")
        if abs(a) == 1:
            return a if n % 2 else 1
        return 0
    # Repeated squaring with the reciprocal taken last, each product rounded
    # to the type: the expansion gfortran uses for a real ** integer.
    rounding = np.float32 if kind is FType.REAL else float
    x = float(base)
    m = abs(n)
    y = x if m % 2 else 1.0
    m //= 2
    while m:
        x = float(rounding(x * x))
        if m % 2:
            y = float(rounding(y * x))
        m //= 2
    if n < 0:
        y = _divide(1.0, y)
    return rounding(y)


def negate(value: Value) -> Value:
    """``-value``."""
    kind = type_of(value)
    if not kind.numeric:
        raise _error(f"cannot negate a {kind.value} value")
    if kind is FType.INTEGER:
        return integer(-int(value))
    if kind is FType.REAL:
        return np.float32(-float(value))
    return -float(value)


def compare(op: str, left: Value, right: Value) -> bool:
    """A relational operator (dotted spelling) on two numbers or two strings."""
    lt, rt = type_of(left), type_of(right)
    if lt is FType.CHARACTER and rt is FType.CHARACTER:
        a, b = str(left), str(right)
        width = max(len(a), len(b))
        return bool(_ORDER[op](a.ljust(width), b.ljust(width)))
    if lt.numeric and rt.numeric:
        kind = _promote(left, right, op)
        if kind is FType.INTEGER:
            return bool(_ORDER[op](int(left), int(right)))
        return bool(_ORDER[op](float(left), float(right)))
    raise _error(f"{op} cannot compare {lt.value} with {rt.value}")


_ORDER = {
    ".EQ.": lambda a, b: a == b,
    ".NE.": lambda a, b: a != b,
    ".LT.": lambda a, b: a < b,
    ".LE.": lambda a, b: a <= b,
    ".GT.": lambda a, b: a > b,
    ".GE.": lambda a, b: a >= b,
}


def logical(op: str, left: Value, right: Value) -> bool:
    """``.AND.``, ``.OR.``, ``.EQV.`` or ``.NEQV.`` of two LOGICAL values."""
    if not (isinstance(left, bool) and isinstance(right, bool)):
        msg = f"{op} needs LOGICAL operands, not {type_of(left).value} and {type_of(right).value}"
        raise _error(msg)
    if op == ".AND.":
        return left and right
    if op == ".OR.":
        return left or right
    if op == ".EQV.":
        return left == right
    return left != right


def concatenate(left: Value, right: Value) -> str:
    """``left // right`` of two CHARACTER values."""
    if not (isinstance(left, str) and isinstance(right, str)):
        msg = f"// needs CHARACTER operands, not {type_of(left).value} and {type_of(right).value}"
        raise _error(msg)
    return left + right
