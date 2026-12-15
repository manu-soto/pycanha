"""Helpers to write and run small operations blocks in tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import ir, parse_block
from pycanha.io.esatan.ops.ftypes import type_of
from pycanha.io.esatan.ops.interpreter import Interpreter
from pycanha.io.esatan.ops.storage import Variable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pycanha.io.esatan.ops.ftypes import Value
    from pycanha.io.esatan.ops.model import ModelView
    from pycanha.io.esatan.ops.storage import FArray, Ref


def fixed_form(*lines: str) -> str:
    """Statements written from column 7; a leading ``NN|`` puts label NN in columns 1-5."""
    text = []
    for line in lines:
        label, bar, statement = line.partition("|")
        text.append(f"{label:>5} {statement}" if bar else f"      {line}")
    return "\n".join(text)


def parse(*lines: str) -> tuple[ir.Stmt, ...]:
    """The statements of a block written with :func:`fixed_form`."""
    return parse_block(fixed_form(*lines)).body


class Constants:
    """A model of named scalars only, so what a block leaves behind is visible."""

    def __init__(self, **values: Value) -> None:
        self.refs: dict[str, Variable] = {}
        for name, value in values.items():
            var = Variable(name, type_of(value), len(value) if isinstance(value, str) else None)
            var.set(value)
            self.refs[name.upper()] = var

    def lookup(self, name: str) -> Ref | FArray | None:
        return self.refs.get(name.upper())

    def lookup_applied(self, name: str, args: Sequence[Value]) -> Ref | None:
        del name, args
        return None

    def __getitem__(self, name: str) -> Value:
        return self.refs[name].get()


def run_block(model: ModelView | None, *lines: str, **options: Any) -> Interpreter:
    """Run the statements as a ``$VARIABLES1`` block; return the interpreter.

    Unless ``diagnostics`` is given, the collector is strict, so a refused
    construct raises :class:`~pycanha.io.esatan.ops.OpsUnsupportedError`.
    """
    options.setdefault("diagnostics", DiagnosticCollector(strict=True))
    interpreter = Interpreter(model, **options)
    interpreter.run(parse_block(fixed_form(*lines), name="$VARIABLES1"))
    return interpreter
