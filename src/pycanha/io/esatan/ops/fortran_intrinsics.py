"""The Fortran 77 intrinsic functions, generic and specific names.

A generic name (``SQRT``, ``ABS``, ``MAX``...) returns the type of its
arguments, which must all have one type; a specific name (``DSQRT``,
``IABS``, ``AMAX1``...) accepts only its own argument type.  Mathematical
functions of a REAL argument are computed in double precision and rounded to
REAL; an argument outside a function's domain gives the IEEE result (NaN,
infinity) as the compiled code does.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from .errors import OpsRuntimeError
from .ftypes import FType, Value, arithmetic, convert, integer, type_of

__all__ = ["INTRINSICS", "UNSUPPORTED_INTRINSICS", "call_intrinsic"]

Intrinsic = Callable[[Sequence[Value]], Value]

_I, _R, _D, _C = FType.INTEGER, FType.REAL, FType.DOUBLE, FType.CHARACTER
_FLOATS = frozenset({_R, _D})
_NUMBERS = frozenset({_I, _R, _D})


def _error(message: str) -> OpsRuntimeError:
    return OpsRuntimeError(message, code="OPS_INTRINSIC")


def _check(name: str, args: Sequence[Value], allowed: frozenset[FType], count: int | None) -> FType:
    """The one type of ``args``, checked against ``allowed`` and the count."""
    if count is not None and len(args) != count:
        raise _error(f"{name} takes {count} argument(s), got {len(args)}")
    if count is None and len(args) < 2:
        raise _error(f"{name} takes at least 2 arguments, got {len(args)}")
    types = {type_of(arg) for arg in args}
    if len(types) != 1:
        names = ", ".join(sorted(t.value for t in types))
        raise _error(f"the arguments of {name} must have one type, not {names}")
    (kind,) = types
    if kind not in allowed:
        raise _error(f"{name} does not take a {kind.value} argument")
    return kind


def _rounded(kind: FType, value: float) -> Value:
    return np.float32(value) if kind is _R else value


def _math(
    function: Callable[[np.float64], np.float64],
) -> Callable[[str, FType | None], Intrinsic]:
    def make(name: str, allowed: FType | None) -> Intrinsic:
        def run(args: Sequence[Value]) -> Value:
            kind = _check(name, args, _FLOATS if allowed is None else frozenset({allowed}), 1)
            with np.errstate(all="ignore"):
                return _rounded(kind, float(function(np.float64(float(args[0])))))

        return run

    return make


def _atan2(name: str, allowed: FType | None) -> Intrinsic:
    def run(args: Sequence[Value]) -> Value:
        kind = _check(name, args, _FLOATS if allowed is None else frozenset({allowed}), 2)
        return _rounded(kind, math.atan2(float(args[0]), float(args[1])))

    return run


def _abs(args: Sequence[Value]) -> Value:
    value = args[0]
    if isinstance(value, int):
        return integer(abs(value))
    return _rounded(type_of(value), abs(float(value)))


def _mod(args: Sequence[Value]) -> Value:
    a, b = args
    if isinstance(a, int) and isinstance(b, int):
        quotient = arithmetic("/", a, b)  # truncates; division by zero is an error
        return integer(a - int(quotient) * b)
    x, y = float(a), float(b)
    return _rounded(type_of(a), math.fmod(x, y) if y != 0.0 else math.nan)


def _sign(args: Sequence[Value]) -> Value:
    a, b = args
    negative = (b < 0) if isinstance(b, int) else math.copysign(1.0, float(b)) < 0
    if isinstance(a, int):
        return integer(-abs(a) if negative else abs(a))
    magnitude = abs(float(a))
    return _rounded(type_of(a), -magnitude if negative else magnitude)


def _dim(args: Sequence[Value]) -> Value:
    a, b = args
    if isinstance(a, int) and isinstance(b, int):
        return integer(max(a - b, 0))
    return _rounded(type_of(a), max(float(a) - float(b), 0.0))


def _extreme(pick: Callable[..., Value]) -> Intrinsic:
    def run(args: Sequence[Value]) -> Value:
        return pick(args, key=float)

    return run


def _extreme_as(pick: Callable[..., Value], result: FType) -> Intrinsic:
    extreme = _extreme(pick)

    def run(args: Sequence[Value]) -> Value:
        return convert(extreme(args), result)

    return run


def _nint(value: Value) -> int:
    x = float(value)
    if not math.isfinite(x):
        raise OpsRuntimeError(f"cannot round {x} to INTEGER", code="OPS_INTEGER_OVERFLOW")
    return integer(math.floor(abs(x) + 0.5) * (1 if x >= 0 else -1))


def _anint(value: Value) -> Value:
    x = float(value)
    rounded = math.floor(abs(x) + 0.5) * (1.0 if x >= 0 else -1.0)
    return _rounded(type_of(value), rounded)


def _aint(value: Value) -> Value:
    return _rounded(type_of(value), float(math.trunc(float(value))))


def _index(args: Sequence[Value]) -> Value:
    return str(args[0]).find(str(args[1])) + 1


def _typed(
    name: str,
    allowed: frozenset[FType],
    count: int | None,
    run: Callable[[Sequence[Value]], Value],
) -> Intrinsic:
    def checked(args: Sequence[Value]) -> Value:
        _check(name, args, allowed, count)
        return run(args)

    return checked


def _table() -> dict[str, Intrinsic]:
    table: dict[str, Intrinsic] = {}
    functions: dict[str, Callable[[np.float64], np.float64]] = {
        "SQRT": np.sqrt,
        "EXP": np.exp,
        "LOG": np.log,
        "LOG10": np.log10,
        "SIN": np.sin,
        "COS": np.cos,
        "TAN": np.tan,
        "ASIN": np.arcsin,
        "ACOS": np.arccos,
        "ATAN": np.arctan,
        "SINH": np.sinh,
        "COSH": np.cosh,
        "TANH": np.tanh,
    }
    for generic, function in functions.items():
        make = _math(function)
        table[generic] = make(generic, None)
        table["D" + generic] = make("D" + generic, _D)
    table["ALOG"] = _math(np.log)("ALOG", _R)
    table["ALOG10"] = _math(np.log10)("ALOG10", _R)
    table["ATAN2"] = _atan2("ATAN2", None)
    table["DATAN2"] = _atan2("DATAN2", _D)

    one = frozenset
    for generic, run, count, specifics in (
        ("ABS", _abs, 1, {"IABS": _I, "DABS": _D}),
        ("MOD", _mod, 2, {"AMOD": _R, "DMOD": _D}),
        ("SIGN", _sign, 2, {"ISIGN": _I, "DSIGN": _D}),
        ("DIM", _dim, 2, {"IDIM": _I, "DDIM": _D}),
        ("MAX", _extreme(max), None, {"MAX0": _I, "AMAX1": _R, "DMAX1": _D}),
        ("MIN", _extreme(min), None, {"MIN0": _I, "AMIN1": _R, "DMIN1": _D}),
    ):
        table[generic] = _typed(generic, _NUMBERS, count, run)
        for specific, kind in specifics.items():
            table[specific] = _typed(specific, one({kind}), count, run)
    # The specific names whose result type differs from their arguments'.
    for name, pick, argument, result in (
        ("MAX1", max, _R, _I),
        ("AMAX0", max, _I, _R),
        ("MIN1", min, _R, _I),
        ("AMIN0", min, _I, _R),
    ):
        table[name] = _typed(name, one({argument}), None, _extreme_as(pick, result))

    def converted(
        target: FType, run: Callable[[Value], Value] | None = None
    ) -> Callable[..., Intrinsic]:
        def make(name: str, allowed: frozenset[FType]) -> Intrinsic:
            def go(args: Sequence[Value]) -> Value:
                _check(name, args, allowed, 1)
                value = args[0] if run is None else run(args[0])
                return convert(value, target)

            return go

        return make

    for name, target, allowed, run_one in (
        ("INT", _I, _NUMBERS, None),
        ("IFIX", _I, one({_R}), None),
        ("IDINT", _I, one({_D}), None),
        ("NINT", _I, _FLOATS, _nint),
        ("IDNINT", _I, one({_D}), _nint),
        ("REAL", _R, _NUMBERS, None),
        ("FLOAT", _R, one({_I}), None),
        ("SNGL", _R, one({_D}), None),
        ("DBLE", _D, _NUMBERS, None),
        ("DFLOAT", _D, one({_I}), None),
    ):
        table[name] = converted(target, run_one)(name, allowed)
    table["AINT"] = _typed("AINT", _FLOATS, 1, lambda a: _aint(a[0]))
    table["DINT"] = _typed("DINT", one({_D}), 1, lambda a: _aint(a[0]))
    table["ANINT"] = _typed("ANINT", _FLOATS, 1, lambda a: _anint(a[0]))
    table["DNINT"] = _typed("DNINT", one({_D}), 1, lambda a: _anint(a[0]))
    table["DPROD"] = _typed("DPROD", one({_R}), 2, lambda a: float(a[0]) * float(a[1]))
    table["LEN"] = _typed("LEN", one({_C}), 1, lambda a: len(str(a[0])))
    table["INDEX"] = _typed("INDEX", one({_C}), 2, _index)
    table["ICHAR"] = _typed("ICHAR", one({_C}), 1, lambda a: ord(str(a[0])[:1] or " "))
    table["CHAR"] = _typed("CHAR", one({_I}), 1, lambda a: chr(int(a[0])))
    for name, test in (
        ("LGE", lambda x, y: x >= y),
        ("LGT", lambda x, y: x > y),
        ("LLE", lambda x, y: x <= y),
        ("LLT", lambda x, y: x < y),
    ):
        table[name] = _typed(name, one({_C}), 2, _lexical(test))
    return table


def _lexical(test: Callable[[str, str], bool]) -> Intrinsic:
    def run(args: Sequence[Value]) -> Value:
        a, b = str(args[0]), str(args[1])
        width = max(len(a), len(b))
        return test(a.ljust(width), b.ljust(width))

    return run


#: Every intrinsic, by upper-case name.
INTRINSICS: dict[str, Intrinsic] = _table()

#: Intrinsics gfortran knows that this package does not evaluate: complex
#: arithmetic and the later standards' functions.  A reference to one is
#: refused by name, not taken for an unknown function.
UNSUPPORTED_INTRINSICS = frozenset(
    {
        *("AIMAG", "CABS", "CCOS", "CEXP", "CLOG", "CMPLX", "CONJG", "CSIN", "CSQRT"),
        *("ADJUSTL", "ADJUSTR", "LEN_TRIM", "TRIM", "SCAN", "VERIFY", "ACHAR", "IACHAR"),
        *("CEILING", "FLOOR", "MODULO", "MERGE", "HUGE", "TINY", "EPSILON", "SIZE"),
        *("SUM", "MAXVAL", "MINVAL", "IAND", "IOR", "IEOR", "ISHFT", "BTEST", "NOT"),
    }
)


def call_intrinsic(name: str, args: Sequence[Value]) -> Value:
    """Run the intrinsic ``name`` (any case) on argument values."""
    function = INTRINSICS.get(name.upper())
    if function is None:
        raise _error(f"{name} is not a Fortran intrinsic function")
    return function(args)
