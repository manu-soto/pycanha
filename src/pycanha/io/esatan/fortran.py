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
    from collections.abc import Callable, Collection, Iterable

__all__ = [
    "INTEGER_MAX",
    "FortranError",
    "Value",
    "evaluate",
    "fold_integers",
    "has_names",
    "in_reals",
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

    def name_value(name: str) -> Value:
        placeholder = _PLACEHOLDER_RE.fullmatch(name)
        if placeholder is not None:
            return literals[int(placeholder.group(1))][0]
        if names is None:
            msg = f"{expr!r}: {name} is not known"
            raise FortranError(msg)
        return names(name)

    def call_value(name: str, args: tuple[Value, ...]) -> Value:
        if calls is None:
            msg = f"{expr!r}: {name}(...) is not known"
            raise FortranError(msg)
        return _function(name, args) if name in functions.NAMES else calls(name, args)

    def value_of(node: ast.AST) -> Value:
        if isinstance(node, ast.Name):
            return name_value(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = value_of(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else Value(operand.kind, -operand.value)
        if isinstance(node, _Chain):
            value = value_of(node.operands[0])
            for op, operand in zip(node.operators, node.operands[1:], strict=True):
                value = _binary(op, value, value_of(operand))
            return value
        if isinstance(node, ast.BinOp):
            return _binary(type(node.op), value_of(node.left), value_of(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return call_value(node.func.id, tuple(value_of(arg) for arg in node.args))
        raise AssertionError(node)  # _flat() left no other.

    return value_of(tree)


def in_reals(expr: str, names: Callable[[str], float]) -> float:
    """``expr`` in real numbers, the integers too: ``7 / 2`` is 3.5.

    So ESATAN-TMS's preprocessor computes an expression of literals.  A
    function is refused with a :class:`FortranError`.
    """
    tree, literals = _parse(expr, single_precision=False)

    def value_of(node: ast.AST) -> float:
        if isinstance(node, ast.Name):
            placeholder = _PLACEHOLDER_RE.fullmatch(node.id)
            if placeholder is None:
                return names(node.id)
            return float(literals[int(placeholder.group(1))][0].value)
        if isinstance(node, _Chain):
            value = value_of(node.operands[0])
            for op, operand in zip(node.operators, node.operands[1:], strict=True):
                value = _OPERATORS[op](value, value_of(operand))
            return value
        if isinstance(node, ast.BinOp):
            power: float = value_of(node.left) ** value_of(node.right)
            return power
        if isinstance(node, ast.UnaryOp):
            operand = value_of(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        msg = f"{expr!r}: a function is not known here"
        raise FortranError(msg)

    return value_of(tree)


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

    def stays(node: ast.AST) -> bool:
        return any(isinstance(n, ast.Name) and n.id in kept for n in ast.walk(node))

    class _Folder(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            if isinstance(node, _Chain):
                node = self._folded_start(node)
            elif not _is_literal(node):
                value = integer_value(node)
                in_doubles = isinstance(node, ast.Name | ast.UnaryOp) and stays(node)
                if value is not None and not in_doubles:
                    return self._folded(value, [node])
            return super().generic_visit(node)

        def _folded_start(self, chain: _Chain) -> ast.expr:
            """``chain`` with the integer operations it starts with folded."""
            starts = _integer_starts(chain, integer_value)
            staying = next((i for i, one in enumerate(chain.operands) if stays(one)), len(starts))
            for count in range(len(starts), 1, -1):
                # The result of the last operation, unless it is the same in doubles.
                if count <= staying or chain.operators[count - 2] is ast.Div:
                    start = self._folded(starts[count - 1], chain.operands[:count])
                    rest = chain.operands[count:]
                    return _Chain([start, *rest], chain.operators[count - 1 :]) if rest else start
            return chain

        def _folded(self, value: int, nodes: Iterable[ast.AST]) -> ast.expr:
            nonlocal folded_any
            folded_any = True
            for node in nodes:
                folded_names.update(_names_read(node))
            return ast.Constant(value)

    try:
        new_tree = _Folder().visit(tree)
    except FortranError:
        return expr, set()
    if not folded_any:
        return expr, set()
    text = _text(new_tree)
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
        if not isinstance(node, _Chain):
            continue
        try:
            value = integer_value(node.operands[0])
            for op, operand in zip(node.operators, node.operands[1:], strict=True):
                other = integer_value(operand)
                if value is None or other is None:
                    break
                if op is ast.Div and other != 0 and value % other:
                    return True
                value = _integer(op, value, other)
        except FortranError:
            continue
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
        elif isinstance(node, _Chain):
            starts = _integer_starts(node, integer_value)
            value = starts[-1] if len(starts) == len(node.operands) else None
        elif isinstance(node, ast.BinOp):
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


def _integer_starts(chain: _Chain, integer_value: Callable[[ast.AST], int | None]) -> list[int]:
    """What the first operand gives, the first two..., as far as they are integers."""
    starts: list[int] = []
    for index, operand in enumerate(chain.operands):
        value = integer_value(operand)
        if value is None:
            break
        starts.append(_integer(chain.operators[index - 1], starts[-1], value) if starts else value)
    return starts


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


class _Chain(ast.expr):
    """``a + b - c`` or ``a * b / c``: operands, and the operators between them from the left.

    As binary operations a long sum is a tree as deep as it has terms, which
    neither Python's parser nor a function that calls itself can follow.
    """

    _fields = ("operands",)

    def __init__(self, operands: list[ast.expr], operators: list[type[ast.operator]]) -> None:
        super().__init__()
        self.operands = operands
        self.operators = operators


_SUM: Final = (ast.Add, ast.Sub)
_PRODUCT: Final = (ast.Mult, ast.Div)
_SYMBOLS: Final[dict[type[ast.operator], str]] = {
    ast.Add: " + ",
    ast.Sub: " - ",
    ast.Mult: " * ",
    ast.Div: " / ",
}
#: The terms of a sum from which it is cut before Python parses it.
_LONG_SUM: Final = 200


def _flat(node: ast.expr, expr: str) -> ast.expr:
    """``node`` with its sums and products as chains; an error for what is not arithmetic."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (*_SUM, *_PRODUCT)):
        level = _SUM if isinstance(node.op, _SUM) else _PRODUCT
        operands: list[ast.expr] = []
        operators: list[type[ast.operator]] = []
        first: ast.expr = node
        while isinstance(first, ast.BinOp) and isinstance(first.op, level):
            operands.append(_flat(first.right, expr))
            operators.append(type(first.op))
            first = first.left
        operands.append(_flat(first, expr))
        return _Chain(operands[::-1], operators[::-1])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return ast.BinOp(_flat(node.left, expr), node.op, _flat(node.right, expr))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return ast.UnaryOp(node.op, _flat(node.operand, expr))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        return ast.Call(node.func, [_flat(arg, expr) for arg in node.args], [])
    if isinstance(node, ast.Name):
        return node
    msg = f"{expr!r}: {ast.unparse(node)!r} is not arithmetic"
    raise FortranError(msg)


def _text(node: ast.AST) -> str:
    """The expression of a tree of :func:`_flat`, spaced as ``ast.unparse`` does."""
    if isinstance(node, _Chain):
        product = node.operators[0] in _PRODUCT
        parts: list[str] = []
        for index, operand in enumerate(node.operands):
            if index:
                parts.append(_SYMBOLS[node.operators[index - 1]])
            # A product needs no parentheses in a sum; a sum does everywhere.
            inside = isinstance(operand, _Chain) and (product or operand.operators[0] in _SUM)
            parts.append(f"({_text(operand)})" if inside else _text(operand))
        return "".join(parts)
    if isinstance(node, ast.BinOp):
        base, exponent = _text(node.left), _text(node.right)
        if isinstance(node.left, (_Chain, ast.BinOp, ast.UnaryOp)) or base.startswith("-"):
            base = f"({base})"
        return (
            f"{base} ** ({exponent})" if isinstance(node.right, _Chain) else f"{base} ** {exponent}"
        )
    if isinstance(node, ast.UnaryOp):
        operand = _text(node.operand)
        sign = "-" if isinstance(node.op, ast.USub) else "+"
        return f"{sign}({operand})" if isinstance(node.operand, _Chain) else f"{sign}{operand}"
    if isinstance(node, ast.Call):
        return f"{_text(node.func)}({', '.join(_text(arg) for arg in node.args)})"
    return ast.unparse(node)


_CUT_RE: Final = re.compile(r"[(),]|(?<=[\w)]) ?(?P<sign>[+-])")
_GROUP_RE: Final = re.compile(r"_G(\d+)_")


def _cut(text: str) -> tuple[list[str], list[type[ast.operator]], list[str]]:
    """The terms of the sum ``text`` is, the signs between them and what its parentheses hold.

    Each argument of a call is a part of its own.  In the terms ``_G0_``,
    ``_G1_``... stand for those parts.
    """
    terms: list[str] = []
    signs: list[type[ast.operator]] = []
    groups: list[str] = []
    term = ""
    depth = start = 0
    for match in _CUT_RE.finditer(text):
        piece = match.group(0)
        if piece == ")":
            depth -= 1
        if (depth == 0 and piece != "(") or (depth == 1 and piece == ","):
            if piece in "),":
                if text[start : match.start()].strip():
                    term += f"_G{len(groups)}_"
                    groups.append(text[start : match.start()])
                term += piece
            else:
                terms.append(term + text[start : match.start()])
                signs.append(ast.Add if match.group("sign") == "+" else ast.Sub)
                term = ""
            start = match.end()
        elif piece == "(":
            depth += 1
            if depth == 1:
                term += text[start : match.end()]
                start = match.end()
    return [*terms, term + text[start:]], signs, groups


def _parsed(text: str, expr: str) -> ast.expr:
    """The tree Python's parser gives ``text``, a part of ``expr``."""
    try:
        return _flat(ast.parse(text.strip(), mode="eval").body, expr)
    except SyntaxError as exc:
        msg = f"cannot read {expr!r} as arithmetic"
        raise FortranError(msg) from exc
    except (RecursionError, MemoryError) as exc:
        msg = f"{expr[:60]!r}...: a term has more factors than can be read"
        raise FortranError(msg) from exc


def _tree(text: str, expr: str) -> ast.expr:
    """The tree of ``text``, a part of ``expr`` with the literals replaced."""
    if text.count("+") + text.count("-") <= _LONG_SUM:
        return _parsed(text, expr)
    terms, signs, groups = _cut(text)
    parts = [_tree(group, expr) for group in groups]

    class _Parts(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            group = _GROUP_RE.fullmatch(node.id)
            return node if group is None else parts[int(group.group(1))]

    trees = [_Parts().visit(_parsed(term, expr)) for term in terms]
    return _Chain(trees, signs) if signs else trees[0]


def _parse(expr: str, *, single_precision: bool) -> tuple[ast.expr, list[tuple[Value, str]]]:
    """The expression's tree, its numeric literals replaced by placeholders."""
    if "'" in expr or '"' in expr or re.search(r"\.[A-Za-z]+\.", expr):
        msg = f"{expr!r}: only arithmetic is evaluated"
        raise FortranError(msg)
    literals: list[tuple[Value, str]] = []

    def placeholder(match: re.Match[str]) -> str:
        literals.append((_literal(match, single_precision=single_precision), match.group(0)))
        return f"_L{len(literals) - 1}_"

    # In this order: the literals are found as their text is replaced.
    text = _LITERAL_RE.sub(placeholder, " ".join(expr.split()))
    return _tree(text, expr), literals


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
