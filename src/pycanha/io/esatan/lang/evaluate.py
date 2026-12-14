"""Constant-folding evaluation of ESATAN expressions.

Geometry attributes in practice hold literals, vectors and symbol references,
but the language allows arithmetic anywhere, and hand-authored models use it.
Expressions are therefore evaluated eagerly against the variables declared so
far, which is faithful as long as a variable is not redefined after geometry has
been built from it -- ESATAN binds variables *dynamically*, so a later
redefinition retroactively changes that geometry.  That case is detected by the
caller and reported rather than silently mismodelled.

Some things about the arithmetic and the function library are easy to get
wrong and are handled here: **trigonometry works in degrees** (``SIN``/``COS``/
``TAN`` take degrees, ``ASIN``/``ACOS``/``ATAN``/``ATAN2`` return them);
**INTEGER arithmetic stays integer** (``7 / 2`` is 3); ``INT`` rounds down
(``INT(-2.7)`` is -3) and ``ALOG10`` is the base-10 *antilogarithm*
(``ALOG10(2.0)`` is 100.0), as ESATAN-TMS evaluates them, not as Fortran
names them; and ``EVAL`` freezes a value rather than computing anything --
under eager evaluation it is the identity.

Two things only a reader can answer are asked of it through optional hooks:
the value of an **attribute** (``case.NUM_ORBIT_POSITIONS``, a dotted read of an
object the reader holds) and the value of a **procedure-like function** that
takes named arguments (``IN_ECLIPSE(radiative_case = c, pos_index = 3)``).
Without the hooks both stay refused, which is what a geometry read wants.
"""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING, NamedTuple

from . import ast

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

__all__ = [
    "AttributeHook",
    "EvaluationError",
    "FunctionHook",
    "Value",
    "as_float",
    "as_int",
    "as_sequence",
    "as_vector",
    "evaluate",
]

#: ``ATAN2`` is the only predefined function taking two arguments.
_ATAN2_ARITY = 2

type Value = float | int | str | bool | tuple[Value, ...]

#: Answers a dotted read, ``case.ORBIT.ORBIT_PERIOD``; raises
#: :class:`EvaluationError` for an attribute it does not know.
type AttributeHook = Callable[[ast.Ref], Value]

#: Answers a call the predefined functions do not cover -- one with named
#: arguments, or a name they do not have; raises :class:`EvaluationError` when
#: it cannot.
type FunctionHook = Callable[[ast.Call], Value]


class EvaluationError(Exception):
    """An expression could not be reduced to a constant."""


class _Scope(NamedTuple):
    """What an expression is evaluated against."""

    variables: Mapping[str, Value]
    attributes: AttributeHook | None
    functions: FunctionHook | None


def _to_number(value: Value) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"expected a number, got {value!r}"
        raise EvaluationError(msg)
    return float(value)


def _degrees_in(func: Callable[[float], float]) -> Callable[[float], float]:
    return lambda value: func(math.radians(value))


def _degrees_out(func: Callable[[float], float]) -> Callable[[float], float]:
    return lambda value: math.degrees(func(value))


def _length(value: Value) -> int:
    if isinstance(value, str | tuple):
        return len(value)
    msg = f"LEN expects a string or a vector, got {value!r}"
    raise EvaluationError(msg)


#: Single-argument predefined functions (Workbench "functions", positional).
_UNARY_FUNCTIONS: dict[str, Callable[[Value], Value]] = {
    "ABS": lambda v: abs(_to_number(v)),
    "ACOS": lambda v: _degrees_out(math.acos)(_to_number(v)),
    "ALOG10": lambda v: 10.0 ** _to_number(v),
    "ASIN": lambda v: _degrees_out(math.asin)(_to_number(v)),
    "ATAN": lambda v: _degrees_out(math.atan)(_to_number(v)),
    "COS": lambda v: _degrees_in(math.cos)(_to_number(v)),
    "DEG": lambda v: math.degrees(_to_number(v)),
    "EVAL": lambda v: v,
    "EXP": lambda v: math.exp(_to_number(v)),
    "INT": lambda v: math.floor(_to_number(v)),
    "LEN": _length,
    "LOG": lambda v: math.log(_to_number(v)),
    "LOG10": lambda v: math.log10(_to_number(v)),
    "RAD": lambda v: math.radians(_to_number(v)),
    "REAL": _to_number,
    "SIN": lambda v: _degrees_in(math.sin)(_to_number(v)),
    "SQRT": lambda v: math.sqrt(_to_number(v)),
    "TAN": lambda v: _degrees_in(math.tan)(_to_number(v)),
}

_BINARY_OPERATORS: dict[str, Callable[[float, float], float]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "**": operator.pow,
}

_COMPARISONS: dict[str, Callable[[Value, Value], bool]] = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": lambda a, b: _to_number(a) > _to_number(b),
    ">=": lambda a, b: _to_number(a) >= _to_number(b),
    "<": lambda a, b: _to_number(a) < _to_number(b),
    "<=": lambda a, b: _to_number(a) <= _to_number(b),
}


def evaluate(
    expr: ast.Expr,
    variables: Mapping[str, Value] | None = None,
    *,
    attributes: AttributeHook | None = None,
    functions: FunctionHook | None = None,
) -> Value:
    """Reduce *expr* to a constant, resolving names through *variables*.

    A dotted read goes to *attributes* and a call the predefined functions do
    not cover to *functions*; without them, and for anything else that cannot
    be reduced -- an unknown symbol, an unsupported function -- this raises
    :class:`EvaluationError`.
    """
    known: Mapping[str, Value] = {} if variables is None else variables
    return _evaluate(expr, _Scope(known, attributes, functions))


def _evaluate(expr: ast.Expr, scope: _Scope) -> Value:
    if isinstance(expr, ast.Num | ast.Str | ast.Bool):
        return expr.value
    if isinstance(expr, ast.Vector | ast.Array):
        return tuple(_evaluate(item, scope) for item in expr.items)
    if isinstance(expr, ast.Ref | ast.Index):
        return _evaluate_reference(expr, scope)
    if isinstance(expr, ast.UnaryOp):
        return _evaluate_unary(expr, scope)
    if isinstance(expr, ast.BinOp):
        return _evaluate_binary(expr, scope)
    return _evaluate_call(expr, scope)


def _evaluate_reference(expr: ast.Ref | ast.Index, scope: _Scope) -> Value:
    """Resolve a name, or one element of the array a name holds."""
    if isinstance(expr, ast.Index):
        return _evaluate_index(expr, scope)
    return _evaluate_ref(expr, scope)


def _evaluate_ref(expr: ast.Ref, scope: _Scope) -> Value:
    if len(expr.path) > 1:
        if scope.attributes is not None:
            return scope.attributes(expr)
        msg = f"attribute access is not supported in expressions: {'.'.join(expr.path)}"
        raise EvaluationError(msg)
    try:
        return scope.variables[expr.name]
    except KeyError:
        msg = f"unknown symbol: {expr.name}"
        raise EvaluationError(msg) from None


def _evaluate_index(expr: ast.Index, scope: _Scope) -> Value:
    """Read one element of an array, counting from one as the language does."""
    container = _evaluate_ref(expr.target, scope)
    if not isinstance(container, tuple):
        msg = f"{expr.name} is not an array and cannot be indexed"
        raise EvaluationError(msg)
    if len(expr.indices) != 1:
        msg = (
            f"{expr.name} is indexed with {len(expr.indices)} subscripts; "
            "only one-dimensional arrays are supported"
        )
        raise EvaluationError(msg)

    position = as_int(_evaluate(expr.indices[0], scope))
    if not 1 <= position <= len(container):
        msg = f"index {position} is outside {expr.name}[1..{len(container)}]"
        raise EvaluationError(msg)
    return container[position - 1]


def _evaluate_unary(expr: ast.UnaryOp, scope: _Scope) -> Value:
    operand = _evaluate(expr.operand, scope)
    if expr.op == "!":
        return not operand
    if isinstance(operand, int) and not isinstance(operand, bool):
        return -operand if expr.op == "-" else operand
    if expr.op == "-":
        return -_to_number(operand)
    return _to_number(operand)


def _evaluate_binary(expr: ast.BinOp, scope: _Scope) -> Value:
    left = _evaluate(expr.left, scope)
    if expr.op == "&&":
        return bool(left) and bool(_evaluate(expr.right, scope))
    if expr.op == "||":
        return bool(left) or bool(_evaluate(expr.right, scope))
    right = _evaluate(expr.right, scope)
    if expr.op in _COMPARISONS:
        return _COMPARISONS[expr.op](left, right)
    if expr.op == "+" and isinstance(left, str) and isinstance(right, str):
        return left + right
    operation = _BINARY_OPERATORS.get(expr.op)
    if operation is None:
        msg = f"unsupported operator: {expr.op}"
        raise EvaluationError(msg)
    if (
        isinstance(left, int)
        and isinstance(right, int)
        and not isinstance(left, bool)
        and not isinstance(right, bool)
    ):
        return _integer_operation(expr.op, left, right)
    return operation(_to_number(left), _to_number(right))


def _integer_operation(op: str, left: int, right: int) -> int | float:
    """INTEGER arithmetic: whole numbers stay whole, and division truncates (7 / 2 is 3)."""
    if op == "/":
        if right == 0:
            msg = "integer division by zero"
            raise EvaluationError(msg)
        quotient = abs(left) // abs(right)
        return quotient if (left >= 0) == (right >= 0) else -quotient
    if op == "**" and right < 0:
        return float(left) ** right
    return int(_BINARY_OPERATORS[op](left, right))


def _evaluate_call(expr: ast.Call, scope: _Scope) -> Value:
    name = expr.name.upper()
    predefined = name == "ATAN2" or name in _UNARY_FUNCTIONS
    if scope.functions is not None and (expr.args or not predefined):
        # Named arguments are never a predefined function's: the reader's call.
        return scope.functions(expr)
    arguments = [_evaluate(argument, scope) for argument in expr.positional]
    if name == "ATAN2" and len(arguments) == _ATAN2_ARITY:
        return math.degrees(math.atan2(_to_number(arguments[0]), _to_number(arguments[1])))
    function = _UNARY_FUNCTIONS.get(name)
    if function is None or len(arguments) != 1:
        msg = f"unsupported function call: {expr.name}"
        raise EvaluationError(msg)
    return function(arguments[0])


def as_float(value: Value) -> float:
    """Coerce an evaluated value to a float, or raise :class:`EvaluationError`."""
    return _to_number(value)


def as_int(value: Value) -> int:
    """Coerce an evaluated value to an int, rejecting a non-integral float."""
    number = _to_number(value)
    if number != int(number):
        msg = f"expected an integer, got {value!r}"
        raise EvaluationError(msg)
    return int(number)


def as_vector(value: Value, size: int = 3) -> tuple[float, ...]:
    """Coerce an evaluated value to a fixed-length tuple of floats."""
    if not isinstance(value, tuple) or len(value) != size:
        msg = f"expected a {size}-element vector, got {value!r}"
        raise EvaluationError(msg)
    return tuple(_to_number(item) for item in value)


def as_sequence(value: Value) -> Sequence[float]:
    """Coerce an evaluated value to a sequence of floats of any length."""
    if not isinstance(value, tuple):
        msg = f"expected a list of numbers, got {value!r}"
        raise EvaluationError(msg)
    return [_to_number(item) for item in value]
