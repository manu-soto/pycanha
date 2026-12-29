"""Reports to the listing: ``PRNDTB``, ``PRTNSM`` and ``PRQNOD``.

Each call writes one page of the :class:`~.output.Output` listing in the
layout of ESATAN-TMS's listing (a run of ESATAN-TMS 2026 writes the same
report bodies for the same data; the page header is described in
:mod:`.output`).  Without an output the call is refused by name.

``PRNDTB(ZLABEL, ZENTS, CNAME)`` tabulates node entities for the nodes of a
group (:mod:`.groups`): one row per node, numbers with ``F10.2`` (``I10``
for an INTEGER user entity), the label ``L`` and CHARACTER user entities in
24 columns.  Columns go into tables of at most 80 characters, and at most
seven entities are printed (ESATAN prints no more, silently).  ``-INC`` or
``-DEC`` after an entity sorts the rows by it in increasing or decreasing
order and does not print it (``'T-INC,T,C'`` prints ``T`` and ``C``).  The
formats ``TFORM``, ``TFORMF`` and ``THEAD`` are refused by name when set.

``PRTNSM(ZLABEL, ZENTS, CNAME)`` prints the sum of each entity over the
group; a conductor kind (``GL``, ``GR``) sums the conductors with either node
in the group, each once.  ``PRQNOD(ZLABEL, CNAME)`` prints the heat flowing
into each node of the group along each of its conductors, linear then
radiative, by node and then by the other node; a conductor between two nodes
of the group appears twice.  Both write numbers with the control constant
``FORMAT`` (:func:`~.output.number_format`), by default ``F12.2`` for
``PRTNSM`` and ``F10.2`` for ``PRQNOD``.  A pair of parallel conductors
(:class:`~.entities.ThermalModelView` ``parallel``) is printed as one line
of their sum, with a note, where ESATAN prints one line per conductor.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from . import utilities
from .errors import OpsRuntimeError, OpsUnsupportedError
from .fluxes import DEFAULT_STEFAN, DEFAULT_TABS, control_value
from .ftypes import FType
from .groups import group_nodes
from .library import Param, Routine
from .model import Network
from .network import conductors_between
from .nodes import node_name, node_table
from .output import LINE_WIDTH, fortran_number, number_format
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .library import CallContext
    from .model import ModelView
    from .output import Output
    from .storage import CName, FArray

__all__ = ["ROUTINES"]

#: Most entities PRNDTB prints in one call.
MOST_ENTITIES = 7
_STANDARD = frozenset({"T", "C", "QI", "QS", "QA", "QE", "QR", "A", "EPS", "ALP", "FX", "FY", "FZ"})
_CONDUCTORS = frozenset({"GL", "GR"})


def _text(arg: Ref | FArray | CName) -> str:
    if not isinstance(arg, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("expected a CHARACTER argument")
    return str(arg.get())


def _output(context: CallContext) -> Output:
    if context.output is None:
        raise OpsUnsupportedError(
            "listing output without an Output",
            f"{context.name} prints to the listing: give the interpreter an Output",
        )
    return context.output


def _quoted(text: str) -> str:
    return text.rstrip() or " "


def _banner(context: CallContext) -> str:
    return "+" + str(getattr(context.model, "name", "") or "").ljust(LINE_WIDTH)


def _value(model: ModelView, entity: str, number: int) -> Ref:
    found = model.lookup(f"{entity}{number}")
    if not isinstance(found, Ref):
        msg = f"{entity!r} is not a nodal entity of node {number}"
        raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NAME")
    return found


def _is_user(model: ModelView, entity: str) -> bool:
    user_entity = getattr(model, "user_entity", None)
    return user_entity is not None and user_entity(entity) is not None


# -- PRNDTB ------------------------------------------------------------------


def _columns(model: ModelView, entity: str, numbers: Sequence[int]) -> tuple[str, list[str]]:
    """The header field and the cells of one entity's column."""
    if entity == "L":
        cells = [f"    {str(_value(model, 'L', n).get())[:24]:<24}" for n in numbers]
        return "   LABEL" + " " * 20, cells
    refs = [_value(model, entity, n) for n in numbers]
    ftype = refs[0].ftype if refs else FType.DOUBLE
    if _is_user(model, entity):
        header = entity.rjust(13) if len(entity) <= 13 else "   " + entity
        header += " "
    else:
        header = " " * 10 + entity.ljust(4)
    if ftype is FType.CHARACTER:
        return header + " " * 14, [f"    {str(r.get())[:24]:<24}" for r in refs]
    if ftype is FType.INTEGER:
        return header, ["    " + fortran_number(float(r.get()), "I", 10) for r in refs]
    return header, ["    " + fortran_number(float(r.get()), "F", 10, 2) for r in refs]


def _refuse_table_formats(model: ModelView) -> None:
    for name in ("TFORM", "TFORMF", "THEAD"):
        found = model.lookup(name)
        try:
            text = str(found.get()).strip() if isinstance(found, Ref) else ""
        except OpsRuntimeError:
            text = ""
        if text and text != "*":
            raise OpsUnsupportedError(f"{name} format", f"PRNDTB with {name} = {text!r}")


def _entities(model: ModelView, zents: str) -> tuple[list[str], tuple[str, bool] | None]:
    """The entities to print, and the sort entity with ``True`` for decreasing."""
    printed: list[str] = []
    order: tuple[str, bool] | None = None
    for item in zents.replace(" ", "").split(","):
        name, _, sense = item.partition("-")
        name = name if _is_user(model, name) else name.upper()
        if sense.upper() in ("INC", "DEC"):
            order = order or (name, sense.upper() == "DEC")
        elif name:
            printed.append(name)
    return printed, order


def _prndtb(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    output = _output(context)
    table = node_table(context)
    model = context.model
    if model is None:  # pragma: no cover - node_table() refuses a call without a model
        raise OpsRuntimeError("PRNDTB needs a model")
    _refuse_table_formats(model)
    zlabel, zents = _text(args[0]), _text(args[1])
    numbers = group_nodes(table, zlabel)
    printed, order = _entities(model, zents)
    if order is not None:
        values = {n: float(_value(model, order[0], n).get()) for n in numbers}
        numbers = sorted(numbers, key=values.__getitem__, reverse=order[1])
    if len(printed) > MOST_ENTITIES:
        context.note("OPS_REPORT_CUT", f"only the first {MOST_ENTITIES} of {printed} are printed")
        printed = printed[:MOST_ENTITIES]
    lines = [
        f" TABLE OUTPUT WITH ZENTS = '{zents.replace(' ', '')}'",
        f" FOR NODES OF ZLABEL = '{_quoted(zlabel)}'",
        "",
        " " + "=" * LINE_WIDTH,
        "",
        "",
        _banner(context),
        "",
        "",
    ]
    tables: list[list[tuple[str, list[str]]]] = [[]]
    for entity in printed:
        column = _columns(model, entity, numbers)
        width = 13 + sum(len(cells[0]) if cells else 14 for _, cells in tables[-1])
        if tables[-1] and width + (len(column[1][0]) if column[1] else 14) > LINE_WIDTH:
            tables.append([])
        tables[-1].append(column)
    for index, columns in enumerate(tables):
        if not columns:
            continue
        if index:
            lines += ["", ""]
        lines += [("          NODE" + "".join(h for h, _ in columns)).ljust(LINE_WIDTH), ""]
        for row, number in enumerate(numbers):
            name = node_name(table, number)
            lines.append(f"{name:>13}" + "".join(cells[row] for _, cells in columns))
        lines.append("")
    output.report(lines, model, utilities.now())


# -- PRTNSM ------------------------------------------------------------------


def _prtnsm(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    output = _output(context)
    table = node_table(context)
    model = context.model
    if model is None:  # pragma: no cover - node_table() refuses a call without a model
        raise OpsRuntimeError("PRTNSM needs a model")
    zlabel, zents = _text(args[0]), _text(args[1])
    numbers = group_nodes(table, zlabel)
    kind, width, decimals = number_format(model, ("F", 12, 2))
    lines = [f"     SUMS OF ENTITIES FOR NODES OF ZLABEL = '{_quoted(zlabel)}'", "", "", "", ""]
    lines.append(_banner(context))
    for item in zents.split(","):
        entity = item.strip()
        if not entity:
            continue
        key = entity if _is_user(model, entity) else entity.upper()
        if key in _CONDUCTORS:
            if not isinstance(model, Network):
                raise OpsUnsupportedError("conductor sums without a network", "PRTNSM")
            here, there, g = conductors_between(model, key, numbers, table.node_numbers())
            # A conductor between two nodes of the group comes from both ends: count one.
            once = ~np.isin(there, numbers) | (here < there)
            total = math.fsum(g[once].tolist())
        else:
            total = sum(float(_value(model, key, n).get()) for n in numbers)
        lines += [
            "",
            f"     SUM OF ENTITY {key:<4}=  " + fortran_number(total, kind, width, decimals),
        ]
    output.report(lines, model, utilities.now())


# -- PRQNOD ------------------------------------------------------------------


def _flux_lines(items: list[tuple[str, float]], number: tuple[str, int, int]) -> list[str]:
    label_width = max(len(label) for label, _ in items)
    cells = [
        f"{label:<{label_width}} : " + fortran_number(value, *number) for label, value in items
    ]
    per_line = max(1, (LINE_WIDTH - 1 + 5) // (len(cells[0]) + 5))
    return [" " + "     ".join(cells[k : k + per_line]) for k in range(0, len(cells), per_line)]


def _prqnod(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    output = _output(context)
    table = node_table(context)
    model = context.model
    if model is None or not isinstance(model, Network):
        raise OpsUnsupportedError("heat flows without a network", "PRQNOD needs conductors")
    zlabel = _text(args[0])
    numbers = group_nodes(table, zlabel)
    kind, width, decimals = number_format(model, ("F", 10, 2))
    sigma = control_value(model, "STEFAN", DEFAULT_STEFAN)
    tabs = control_value(model, "TABS", DEFAULT_TABS)
    parallel = {(k, a, b) for k, a, b in getattr(model, "parallel", ())}
    lines = ["", f" HEAT FLUX IN CONDUCTORS ATTACHED TO NODES OF ZLABEL = '{_quoted(zlabel)}'"]
    lines += ["", "", "", "", _banner(context)]

    def t(number: int) -> float:
        return float(_value(model, "T", number).get())

    for kind_name, title in (("GL", "LINEAR    HEAT FLUX"), ("GR", "RADIATIVE HEAT FLUX")):
        attached = conductors_between(model, kind_name, numbers, table.node_numbers())
        items: list[tuple[str, float]] = []
        for here, there, g in sorted(zip(*(a.tolist() for a in attached), strict=True)):
            if (kind_name, min(here, there), max(here, there)) in parallel:
                context.note("OPS_PARALLEL_SUMMED", "parallel conductors are printed as their sum")
            if kind_name == "GL":
                flow = g * (t(there) - t(here))
            else:
                flow = g * sigma * ((t(there) + tabs) ** 4 - (t(here) + tabs) ** 4)
            items.append((f"({node_name(table, here)},{node_name(table, there)})", flow))
        if items:
            lines += ["", " " + title, *_flux_lines(items, (kind, width, decimals))]
    output.report(lines, model, utilities.now())


_C, _N = FType.CHARACTER, Param.CNAME

#: The listing reports, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("PRNDTB", (_C, _C, _N), _prndtb, doc="Table of node entities"),
    Routine("PRTNSM", (_C, _C, _N), _prtnsm, doc="Sums of entities"),
    Routine("PRQNOD", (_C, _N), _prqnod, doc="Heat flows into nodes"),
)
