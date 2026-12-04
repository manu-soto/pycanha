"""Helpers to write small operations blocks in tests."""

from __future__ import annotations

from pycanha.io.esatan.ops import ir, parse_block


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
