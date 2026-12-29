"""Files written and read by operations blocks: ``PRNCSV``, ``SAVET``, ``FETCHT``.

The files live in the :class:`~.output.Output` directory, as ESATAN writes
them beside its run; a call without an output directory is refused by name.

``PRNCSV(ZLABEL, ZENTS, CNAME, ORDER, FILE)`` writes the entities of the
nodes of a group as one comma-separated row, the first column the solution
time ``TIMEN``.  The first call to a file of a run writes its heading: a line
naming the program, model, date and time, a blank line and the column names
(``T10``, ``QI20``; ``GL:(10;20)`` for a conductor, once for each of its
nodes in the group); later calls add a row.  ``ORDER = 'ENTITY'`` puts the
columns entity by entity, ``'NODE'`` node by node (conductors in node order
are refused by name).  The time is written ``1PE22.15``, the values with the
same digits and no leading blank, and every line ends with a comma and
CR-LF, as ESATAN-TMS writes them.

``SAVET(CNAME)`` writes the temperatures of every node, in the deck's units
and in internal node order, to ``<model name>.UNF`` as a Fortran unformatted
file (a record holding their count, then a record holding them, little-endian
with four-byte record markers), the file ESATAN-TMS writes; ``FETCHT(CNAME)``
reads them back into the nodes.  A missing file or one written for another
number of nodes is reported (a warning) and changes nothing, as ESATAN goes
on after such a failure.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

import numpy as np

from pycanha.tmm import keys as node_keys

from . import utilities
from .errors import OpsRuntimeError, OpsUnsupportedError
from .fluxes import control_value
from .ftypes import FType
from .groups import group_nodes
from .library import Param, Routine
from .model import Network
from .network import conductors_between
from .nodes import node_entity, node_name, node_table, node_values, values_together
from .output import fortran_number
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from .library import CallContext
    from .model import ModelView
    from .output import Output
    from .storage import CName, FArray

__all__ = ["ROUTINES", "read_temperatures", "write_temperatures"]

_CONDUCTORS = frozenset({"GL", "GR"})
_MONTHS = (
    *("January", "February", "March", "April", "May", "June", "July"),
    *("August", "September", "October", "November", "December"),
)


def _text(arg: Ref | FArray | CName) -> str:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a CHARACTER argument")
    return str(arg.get())


def _output(context: CallContext) -> Output:
    if context.output is None:
        raise OpsUnsupportedError(
            "file output without an Output",
            f"{context.name} writes a file: give the interpreter an Output with a directory",
        )
    return context.output


def _model(context: CallContext) -> ModelView:
    node_table(context)
    if context.model is None:  # pragma: no cover - node_table() refuses a call without a model
        raise OpsRuntimeError(f"{context.name} needs a model")
    return context.model


def _name(model: ModelView, entity: str, number: int) -> str:
    """The name of an entity of a node: ``T12``, or ``T:panel:12`` in a submodel."""
    if node_keys.submodel(number) == node_keys.ROOT:
        return f"{entity}{number}"
    return node_entity(model, entity, number).describe()


# -- PRNCSV ------------------------------------------------------------------


def _columns(
    model: ModelView,
    everyone: Sequence[int],
    numbers: Sequence[int],
    entities: Sequence[str],
    order: str,
) -> tuple[list[float], Callable[[], list[str]]]:
    """The values of a PRNCSV row for the nodes ``numbers`` of the model's nodes
    ``everyone``, and what gives the names of its columns, which only the heading has."""
    if order == "NODE":
        if any(e in _CONDUCTORS for e in entities):
            raise OpsUnsupportedError("PRNCSV of conductors by node", "use ORDER = 'ENTITY'")
        together = [values_together(model, e, numbers) for e in entities]
        by_entity = [of_entity for of_entity in together if of_entity is not None]
        by_node = (
            [value for of_node in zip(*by_entity, strict=True) for value in of_node]
            if len(by_entity) == len(entities)
            else [float(node_entity(model, e, n).get()) for n in numbers for e in entities]
        )
        return by_node, lambda: [_name(model, e, n) for n in numbers for e in entities]
    values: list[float] = []
    ends: dict[str, list[tuple[int, int]]] = {}
    for entity in entities:
        if entity not in _CONDUCTORS:
            values += node_values(model, entity, numbers)
            continue
        if not isinstance(model, Network):
            raise OpsUnsupportedError("conductors without a network", "PRNCSV of conductors")
        attached = conductors_between(model, entity, numbers, everyone)
        rows = sorted(zip(*(array.tolist() for array in attached), strict=True))
        ends[entity] = [(here, there) for here, there, _ in rows]
        values += [g for _, _, g in rows]

    def names() -> list[str]:
        return [
            name
            for entity in entities
            for name in (
                [f"{entity}:({node_name(model, a)};{node_name(model, b)})" for a, b in ends[entity]]
                if entity in _CONDUCTORS
                else [_name(model, entity, n) for n in numbers]
            )
        ]

    return values, names


def _fields(values: list[float]) -> str:
    """The values of a PRNCSV row as ``ES22.15`` without blanks, each with its comma."""
    size = np.abs(values)
    if ((size == 0) | ((size > 1e-99) & (size < 9e99))).all():
        # With two digits of exponent a number always fits: the row is written at once.
        return "%.15E," * len(values) % tuple(values)
    return "".join(f"{fortran_number(v, 'ES', 22, 15).lstrip()}," for v in values)


def _prncsv(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    output = _output(context)
    model = _model(context)
    zlabel, zents = _text(args[0]), _text(args[1])
    order = _text(args[3]).strip().upper()
    if order not in ("NODE", "ENTITY"):
        raise OpsRuntimeError(f"PRNCSV: ORDER must be 'NODE' or 'ENTITY', not {order!r}")
    path = output.file(_text(args[4]).strip(), context.name)
    numbers = group_nodes(node_table(context), zlabel)
    entities = [e.strip().upper() for e in zents.split(",") if e.strip()]
    everyone = node_table(context).node_numbers()
    values, names = _columns(model, everyone, numbers, entities, order)
    time = fortran_number(control_value(model, "TIMEN", 0.0), "ES", 22, 15)
    lines = []
    if path not in output.started:
        output.started.add(path)
        now = utilities.now()
        name = str(getattr(model, "name", "") or "")
        stamp = f"{now.day:2d} {_MONTHS[now.month - 1]:<9} {now.year}  {now.strftime('%H:%M:%S')}"
        lines += [
            f"pycanha;  MODEL {name};  TIME {stamp}",
            " ",
            "TIME," + "".join(f"{name}," for name in names()),
        ]
        mode = "w"
    else:
        mode = "a"
    lines.append(f"{time},{_fields(values)}")
    with path.open(mode, encoding="latin-1", newline="\r\n") as handle:
        handle.write("\n".join(lines) + "\n")


# -- SAVET / FETCHT ----------------------------------------------------------


def write_temperatures(path: Path, temperatures: Sequence[float]) -> None:
    """``temperatures`` as ESATAN's ``.UNF`` file: two Fortran unformatted records."""
    count = struct.pack("<i", len(temperatures))
    data = struct.pack(f"<{len(temperatures)}d", *temperatures)
    record = struct.pack("<i", len(count)) + count + struct.pack("<i", len(count))
    record += struct.pack("<i", len(data)) + data + struct.pack("<i", len(data))
    path.write_bytes(record)


def read_temperatures(path: Path) -> list[float]:
    """The temperatures of a ``.UNF`` file :func:`write_temperatures` writes."""
    raw = path.read_bytes()
    (marker,) = struct.unpack_from("<i", raw, 0)
    (count,) = struct.unpack_from("<i", raw, 4)
    start = 4 + marker + 4
    (size,) = struct.unpack_from("<i", raw, start)
    if marker != 4 or size != 8 * count or len(raw) < start + 8 + size:
        msg = f"{path.name} is not a file of {count} temperatures"
        raise OpsRuntimeError(msg, code="OPS_BAD_FILE")
    return list(struct.unpack_from(f"<{count}d", raw, start + 4))


def _unf(context: CallContext) -> tuple[str, ModelView, list[int]]:
    model = _model(context)
    name = str(getattr(model, "name", "") or "")
    return f"{name}.UNF", model, list(node_table(context).node_numbers())


def _savet(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    del args
    output = _output(context)
    name, model, numbers = _unf(context)
    path = output.file(name, context.name)
    write_temperatures(path, node_values(model, "T", numbers))


def _fetcht(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    del args
    output = _output(context)
    name, model, numbers = _unf(context)
    path = output.existing(name, context.name)
    if path is None:
        context.warn("OPS_NO_FILE", f"{name} does not exist: temperatures unchanged")
        return
    try:
        values = read_temperatures(path)
    except (OpsRuntimeError, struct.error) as error:
        context.warn(
            "OPS_BAD_FILE", f"{path.name} cannot be read ({error}): temperatures unchanged"
        )
        return
    if len(values) != len(numbers):
        msg = f"{path.name} holds {len(values)} temperatures, the model {len(numbers)} nodes"
        context.warn("OPS_BAD_FILE", msg + ": temperatures unchanged")
        return
    for number, value in zip(numbers, values, strict=True):
        found = model.lookup(f"T{number}")
        if isinstance(found, Ref):
            found.set(value)


_C, _N = FType.CHARACTER, Param.CNAME

#: The file routines, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("PRNCSV", (_C, _C, _N, _C, _C), _prncsv, doc="Entities to a CSV file"),
    Routine("SAVET", (_N,), _savet, doc="Save temperatures"),
    Routine("FETCHT", (_N,), _fetcht, doc="Restore temperatures"),
)
