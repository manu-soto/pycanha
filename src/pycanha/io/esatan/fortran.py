"""Fortran 77 arithmetic of the expressions of an ESATAN analysis file.

ESATAN-TMS evaluates the expressions of a ``.d`` file with Fortran 77's rules:
the code it generates for a data-block definition that reads a constant, and
the operations blocks, are compiled as Fortran.  What changes values:

* an integer literal, an INTEGER constant and an INTEGER array element are
  integers, and the division of two integers truncates towards zero:
  ``NI / 2 * 1.0`` is 2.0 when NI is the INTEGER 5;
* an operation between an integer and a real is real;
* in the operations blocks a real literal without a ``D`` exponent is single
  precision (REAL*4), and an operation between two single-precision operands
  is single precision.

A data-block expression of literals only is folded by the preprocessor in real
arithmetic instead (``1 / 2 * 10.0`` is 5.0).  These rules were checked against
ESATAN-TMS runs.  Whether an integer division of literals beside a name
(``K + 1 / 2``) is compiled as written, and truncates, has not been: this
module takes it as compiled, and :func:`truncating_literal_division` lets a
caller say so.

:func:`evaluate` computes an expression under the Fortran rules;
:func:`fold_integers` rewrites one for an evaluator that computes in doubles
(the formulas of pycanha-core) by folding every integer part into its value.
Names and calls reach the module only through the callbacks its caller passes,
so the same arithmetic can serve the reader of analysis files and an
interpreter of the geometry language.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from . import functions

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

__all__ = [
    "INTEGER_MAX",
    "FortranError",
    "Value",
    "evaluate",
    "fold_integers",
    "has_names",
    "truncating_literal_division",
    "untyped_kind",
]

#: The largest INTEGER (four bytes) of the solution program.
INTEGER_MAX: Final[int] = 2**31 - 1

_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:(?P<real>\d+\.\d*|\.\d+)(?P<rexp>[EeDd][+-]?\d+)?"
    r"|(?P<int>\d+)(?P<iexp>[EeDd][+-]?\d+)?)(?![A-Za-z0-9_.])"
)
_PLACEHOLDER_RE = re.compile(r"_L(\d+)_")
_NAME_RE = re.compile(r"(?<![A-Za-z0-9_.])[A-Za-z][A-Za-z0-9_]*")
_OPERATORS: Final[dict[type[ast.operator], Callable[[Any, Any], Any]]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


class FortranError(ValueError):
    """An expression this module cannot evaluate."""


@dataclass(frozen=True)
class Value:
    """A Fortran value: ``kind`` is ``"I"`` (INTEGER), ``"R4"`` or ``"R8"``."""

    kind: str
    value: float | int

    def __float__(self) -> float:
        return float(self.value)


def has_names(expr: str) -> bool:
    """Whether ``expr`` reads a name, not only literals (a ``D`` or ``E`` exponent is no name)."""
    return _NAME_RE.search(_LITERAL_RE.sub("0", expr)) is not None


def names(expr: str) -> list[str]:
    """The names ``expr`` reads, those of functions and arrays too."""
    return [match.group(0) for match in _NAME_RE.finditer(_LITERAL_RE.sub("0", expr))]


def untyped_kind(expr: str) -> str:
    """The type ESATAN-TMS gives a constant whose definition has none: ``REAL`` or ``INTEGER``.

    An expression of literals is REAL when one of them is.  One that reads
    names is REAL when a real literal is written before the first of them,
    and INTEGER otherwise, whatever the type of the names and of the function
    it calls: ``2.0 * N`` is REAL; ``N * 2.0`` and ``R / 2`` are INTEGER, even
    with ``R`` a REAL constant.
    """
    first = _NAME_RE.search(_LITERAL_RE.sub(lambda match: "0" * len(match.group(0)), expr))
    before = expr if first is None else expr[: first.start()]
    kinds = {_literal(match, single_precision=False).kind for match in _LITERAL_RE.finditer(before)}
    return "INTEGER" if kinds <= {"I"} else "REAL"


def evaluate(
    expr: str,
    names: Callable[[str], Value] | None = None,
    calls: Callable[[str, tuple[Value, ...]], Value] | None = None,
    *,
    single_precision: bool = False,
) -> Value:
    """Evaluate ``expr`` with Fortran 77's arithmetic.

    ``names`` gives the value of an identifier, ``calls`` the value of
    ``NAME(arg, ...)`` (an array element, a conductor ``GL(1, 2)``); each
    raises :class:`FortranError` for what it does not know, and a missing one
    knows nothing.  With ``calls``, the functions of Fortran 77 are known too
    (see :mod:`pycanha.io.esatan.functions`).  ``single_precision`` types the
    real literals without a ``D`` exponent as REAL*4, as in an operations block.
    """
    tree, literals = _parse(expr, single_precision=single_precision)

    def value_of(node: ast.AST) -> Value:
        if isinstance(node, ast.Name):
            placeholder = _PLACEHOLDER_RE.fullmatch(node.id)
            if placeholder is not None:
                return literals[int(placeholder.group(1))][0]
            if names is None:
                msg = f"{expr!r}: {node.id} is not known"
                raise FortranError(msg)
            return names(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = value_of(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else Value(operand.kind, -operand.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _binary(type(node.op), value_of(node.left), value_of(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if calls is None:
                msg = f"{expr!r}: {node.func.id}(...) is not known"
                raise FortranError(msg)
            args = tuple(value_of(arg) for arg in node.args)
            if node.func.id in functions.NAMES:
                return _function(node.func.id, args)
            return calls(node.func.id, args)
        msg = f"{expr!r}: {ast.unparse(node)!r} is not arithmetic"
        raise FortranError(msg)

    return value_of(tree.body)


def fold_integers(
    expr: str,
    integer: Callable[[str], int | None],
    integer_call: Callable[[str, tuple[int, ...]], int | None] | None = None,
    kept: Collection[str] = (),
) -> tuple[str, set[str]]:
    """``expr`` with every integer part folded into its value, and the names it folded.

    A part is integer when it is made of integer literals and of the names
    ``integer`` gives a value for (INTEGER constants); ``integer_call`` does
    the same for ``NAME(i, ...)`` (INTEGER array elements), and the functions
    of integers such as ``MOD(N, 4)`` are known.  Folding the
    integer parts with Fortran's arithmetic leaves an expression whose
    remaining operations mix in a real, so an evaluator in doubles computes
    it as compiled Fortran does: ``K + 1 / 2`` becomes ``K + 0``.  It is meant
    for an expression that reads a name, which ESATAN-TMS compiles; one of
    literals only its preprocessor computes in real arithmetic instead.  An
    expression this module cannot parse is returned as it is.

    The evaluator can read the names of ``kept`` as doubles.  A sum, a
    difference or a product of integers is the same in doubles, so they stay
    in those and are folded only inside a quotient, a power or a call:
    ``K * 3.0`` stays, and ``K / 2 * 3.0`` is folded.
    """
    try:
        tree, literals = _parse(expr, single_precision=False)
    except FortranError:
        return expr, set()
    folded_names: set[str] = set()
    folded_any = False
    integer_value = _integer_parts(literals, integer, integer_call)

    def same_in_doubles(node: ast.AST) -> bool:
        exact = isinstance(node, ast.Name | ast.UnaryOp) or (
            isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub | ast.Mult)
        )
        return exact and any(isinstance(n, ast.Name) and n.id in kept for n in ast.walk(node))

    class _Folder(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            nonlocal folded_any
            if isinstance(node, (ast.BinOp, ast.Name, ast.Call, ast.UnaryOp)):
                value = None if _is_literal(node) else integer_value(node)
                if value is not None and not same_in_doubles(node):
                    folded_any = True
                    folded_names.update(_names_read(node))
                    return ast.Constant(value)
            return super().generic_visit(node)

    try:
        new_tree = _Folder().visit(tree)
    except FortranError:
        return expr, set()
    if not folded_any:
        return expr, set()
    text = ast.unparse(new_tree)
    return _PLACEHOLDER_RE.sub(lambda m: literals[int(m.group(1))][1], text), folded_names


def truncating_literal_division(expr: str) -> bool:
    """Whether ``expr`` divides two integers of literals only with a remainder (``1 / 2``).

    Compiled Fortran truncates such a division; real arithmetic does not.
    """
    try:
        tree, literals = _parse(expr, single_precision=False)
    except FortranError:
        return False
    integer_value = _integer_parts(literals, lambda _name: None)
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            try:
                left, right = integer_value(node.left), integer_value(node.right)
            except FortranError:
                continue
            if left is not None and right is not None and right != 0 and left % right:
                return True
    return False


def _integer_parts(
    literals: list[tuple[Value, str]],
    integer: Callable[[str], int | None],
    integer_call: Callable[[str, tuple[int, ...]], int | None] | None = None,
) -> Callable[[ast.AST], int | None]:
    """A function giving a node's value when the whole node is integer, else None."""

    def integer_value(node: ast.AST) -> int | None:
        value: int | None = None
        if isinstance(node, ast.Name):
            placeholder = _PLACEHOLDER_RE.fullmatch(node.id)
            if placeholder is None:
                value = integer(node.id)
            else:
                literal = literals[int(placeholder.group(1))][0]
                value = int(literal.value) if literal.kind == "I" else None
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = integer_value(node.operand)
            if operand is not None:
                value = operand if isinstance(node.op, ast.UAdd) else -operand
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = integer_value(node.left), integer_value(node.right)
            if left is not None and right is not None:
                value = _integer(type(node.op), left, right)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            args = [integer_value(arg) for arg in node.args]
            known = tuple(arg for arg in args if arg is not None)
            if len(known) < len(args):
                return None
            if node.func.id in functions.NAMES:
                value = _integer_function(node.func.id, known)
            elif integer_call is not None:
                value = integer_call(node.func.id, known)
        return value

    return integer_value


def _integer_function(name: str, args: tuple[int, ...]) -> int | None:
    """The value of a function of integers that gives an integer, or None."""
    try:
        value = functions.value(name, args)
    except ValueError:
        return None
    return value if isinstance(value, int) else None


def _function(name: str, args: tuple[Value, ...]) -> Value:
    """The value of a function of Fortran 77 (see :mod:`pycanha.io.esatan.functions`)."""
    given = [np.float32(arg.value) if arg.kind == "R4" else arg.value for arg in args]
    try:
        value = functions.value(name, given)
    except ValueError as exc:
        raise FortranError(str(exc)) from exc
    if isinstance(value, int):
        return Value("I", value)
    kind = "R4" if isinstance(value, np.float32) else "R8"
    number = float(value)  # type: ignore[arg-type]
    if not np.isfinite(number):
        msg = f"{name} has no value for {', '.join(str(arg.value) for arg in args)}"
        raise FortranError(msg)
    return Value(kind, number)


def _names_read(tree: ast.AST) -> set[str]:
    """The names of ``tree`` that are no function of Fortran 77 called there."""
    called = {
        id(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in functions.NAMES
    }
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and not _is_placeholder(node) and id(node) not in called
    }


def _is_placeholder(node: ast.Name) -> bool:
    return _PLACEHOLDER_RE.fullmatch(node.id) is not None


def _is_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and _is_placeholder(node)


def _parse(expr: str, *, single_precision: bool) -> tuple[ast.Expression, list[tuple[Value, str]]]:
    """The expression's tree, its numeric literals replaced by placeholders."""
    if "'" in expr or '"' in expr or re.search(r"\.[A-Za-z]+\.", expr):
        msg = f"{expr!r}: only arithmetic is evaluated"
        raise FortranError(msg)
    literals: list[tuple[Value, str]] = []

    def placeholder(match: re.Match[str]) -> str:
        literals.append((_literal(match, single_precision=single_precision), match.group(0)))
        return f"_L{len(literals) - 1}_"

    try:
        # An expression of a file may take several lines, which Python's may not.
        text = _LITERAL_RE.sub(placeholder, " ".join(expr.split()))
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        msg = f"cannot read {expr!r} as arithmetic"
        raise FortranError(msg) from exc
    return tree, literals


def _literal(match: re.Match[str], *, single_precision: bool) -> Value:
    if match.group("int") is not None and match.group("iexp") is None:
        return Value("I", int(match.group("int")))
    mantissa = match.group("real") or match.group("int")
    exponent = match.group("rexp") or match.group("iexp") or ""
    text = mantissa + ("e" + exponent[1:] if exponent else "")
    if not single_precision or exponent[:1] in ("D", "d"):
        return Value("R8", float(text))
    return Value("R4", float(np.float32(text)))


def _binary(op: type[ast.operator], left: Value, right: Value) -> Value:
    if left.kind == "I" and right.kind == "I":
        return Value("I", _integer(op, int(left.value), int(right.value)))
    if op is ast.Pow and right.kind == "I":
        return Value(left.kind, float(_as(left.kind, left) ** int(right.value)))
    kind = "R8" if "R8" in (left.kind, right.kind) else "R4"
    if op is ast.Div and float(right.value) == 0.0:
        msg = "division by zero"
        raise FortranError(msg)
    return Value(kind, float(_OPERATORS[op](_as(kind, left), _as(kind, right))))


def _integer(op: type[ast.operator], a: int, b: int) -> int:
    if op is ast.Div:
        if b == 0:
            msg = "integer division by zero"
            raise FortranError(msg)
        quotient = abs(a) // abs(b)
        return quotient if (a >= 0) == (b >= 0) else -quotient
    if op is ast.Pow and b < 0:
        if abs(a) != 1:
            return 0
        return 1 if a == 1 or b % 2 == 0 else -1
    if op is ast.Pow and abs(a) > 1 and b > INTEGER_MAX.bit_length():
        msg = f"{a}**{b} overflows an INTEGER"
        raise FortranError(msg)
    result = int(_OPERATORS[op](a, b))
    if abs(result) > INTEGER_MAX:
        msg = f"{result} overflows an INTEGER"
        raise FortranError(msg)
    return result


def _as(kind: str, value: Value) -> float | np.float32:
    return np.float32(value.value) if kind == "R4" else float(value.value)
