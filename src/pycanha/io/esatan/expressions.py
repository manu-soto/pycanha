"""Safe arithmetic evaluator for ESATAN ``$CONSTANTS`` expressions.

The declarative blocks (``$NODES``, ``$CONDUCTORS``) no longer classify
expressions here: non-numeric expressions are handed straight to the
pycanha-core formula engine (``ExpressionFormula``), which parses them and
attaches the right formula (or rejects intrinsic / entity-referencing
expressions).  See :mod:`pycanha.io.esatan_reader`.

What remains is a small, ``eval``-free arithmetic evaluator used only to
fold ``$CONSTANTS`` definitions such as ``X = k * 2.0`` into a Python
``float`` for parameter registration.  It takes ``+ - * / **``, unary minus /
plus, parentheses, numeric literals and named parameter substitutions.
"""

from __future__ import annotations

from .fortran import FortranError, in_reals

__all__ = ["SafeEvalError", "safe_arithmetic"]


class SafeEvalError(Exception):
    """Raised when :func:`safe_arithmetic` cannot evaluate an expression."""


def safe_arithmetic(
    text: str,
    *,
    parameters: dict[str, float] | None = None,
) -> float:
    """Evaluate arithmetic over numbers and named parameter values, in real numbers.

    ``parameters`` maps name -> float value.  Any name not present raises
    :class:`SafeEvalError`.  Function calls, attribute access and other
    non-arithmetic syntax are rejected.
    """
    params = parameters or {}

    def value(name: str) -> float:
        if name not in params:
            msg = f"undefined name {name!r}"
            raise SafeEvalError(msg)
        return float(params[name])

    try:
        return in_reals(text, value)
    except FortranError as exc:
        msg = f"could not evaluate {text!r}: {exc}"
        raise SafeEvalError(msg) from exc
