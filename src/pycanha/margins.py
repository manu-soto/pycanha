"""Margins of the temperatures of a model against the limits of its equipment.

State the limits of each equipment, or read them from a CSV file, and compare the
temperatures of one or several cases with them::

    from pycanha import margins

    limits = margins.read_equipment("limits.csv")
    table = margins.evaluate({"hot": hot_run, "cold": cold_run}, limits)
    print(table)
    table.to_csv("margins.csv")

The margins follow the usual convention of a thermal analysis report: the
uncertainty widens the calculated range on both sides, and a margin is what is
left between the widened range and the limit, negative when the limit is passed::

    lower margin = (coldest temperature - uncertainty) - lower limit
    upper margin = upper limit - (hottest temperature + uncertainty)

Temperatures and limits are in kelvin, as everywhere in pycanha; the printed
table, the CSV written and, when its header says so, the CSV read are in Celsius.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pycanha_core as pcc

from pycanha.tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from numpy.typing import NDArray

__all__ = ["Equipment", "Extreme", "Margin", "MarginTable", "evaluate", "read_equipment"]

_ZERO_CELSIUS = 273.15
#: ``12``, ``100-110`` and the same of a submodel, ``panel:12``.
_NODES_RE = re.compile(r"(?:(?P<owner>.+):)?(?P<first>-?\d+)(?:-(?P<last>-?\d+))?")
#: Decimals of a margin [K]: a node at its limit is within it whatever the last bits say.
_DECIMALS = 6
_COLUMNS = (
    *("equipment", "nodes", "uncertainty_K", "lower_C", "coldest_C", "lower_margin_K"),
    *("coldest_node", "coldest_case", "coldest_time_s", "upper_C", "hottest_C"),
    *("upper_margin_K", "hottest_node", "hottest_case", "hottest_time_s", "within_limits"),
)
#: The heading of the printed table; the last cell of a row is a warning.
_HEADING = (
    *("Equipment", "Uncert.", "Lower", "Coldest", "Margin"),
    *("Upper", "Hottest", "Margin", ""),
)


@dataclass(frozen=True)
class Equipment:
    """An equipment: its nodes and the temperatures it has to stay between.

    Parameters
    ----------
    name
        How the table calls it.
    nodes
        Node numbers, or text: ``"100-110 200 panel:5"`` is every node of the
        model from 100 to 110, node 200, and node 5 of the submodel ``panel``.
    lower, upper
        The limits [K]; ``None`` for a side without one.
    uncertainty
        What the calculated range is widened by on each side [K].
    """

    name: str
    nodes: str | Sequence[int | str]
    lower: float | None = None
    upper: float | None = None
    uncertainty: float = 0.0

    def __post_init__(self) -> None:
        limits = [limit for limit in (self.lower, self.upper) if limit is not None]
        if not limits:
            msg = f"{self.name}: give a lower limit, an upper limit or both"
            raise ValueError(msg)
        if not all(math.isfinite(limit) and limit >= 0.0 for limit in limits):
            msg = f"{self.name}: the limits {limits} are not temperatures in kelvin"
            raise ValueError(msg)
        if limits != sorted(limits):
            msg = f"{self.name}: the lower limit is above the upper one"
            raise ValueError(msg)
        if not (math.isfinite(self.uncertainty) and self.uncertainty >= 0.0):
            msg = f"{self.name}: the uncertainty {self.uncertainty} must be zero or more"
            raise ValueError(msg)

    @property
    def node_text(self) -> str:
        """The nodes as text, as a CSV file gives them."""
        return " ".join(_tokens(self.nodes))


class Extreme(NamedTuple):
    """The coldest or the hottest temperature of an equipment and where it is found."""

    temperature: float
    node: str
    case: str
    #: ``None`` for the temperatures a model holds, which have no time.
    time: float | None


@dataclass(frozen=True)
class Margin:
    """The temperatures of an equipment against its limits."""

    equipment: Equipment
    coldest: Extreme
    hottest: Extreme

    @property
    def lower(self) -> float | None:
        """The margin to the lower limit [K]; ``None`` without one."""
        limit = self.equipment.lower
        if limit is None:
            return None
        return _margin(self.coldest.temperature - self.equipment.uncertainty - limit)

    @property
    def upper(self) -> float | None:
        """The margin to the upper limit [K]; ``None`` without one."""
        limit = self.equipment.upper
        if limit is None:
            return None
        return _margin(limit - self.hottest.temperature - self.equipment.uncertainty)

    @property
    def within_limits(self) -> bool:
        """Whether no margin is negative; False for a temperature that is not a number."""
        return all(margin >= 0.0 for margin in (self.lower, self.upper) if margin is not None)


@dataclass(frozen=True)
class MarginTable:
    """The margins of every equipment, in the order given; ``print`` shows it as a table."""

    rows: tuple[Margin, ...]

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[Margin]:
        return iter(self.rows)

    @property
    def failures(self) -> tuple[Margin, ...]:
        """The rows with a temperature outside its limits."""
        return tuple(row for row in self.rows if not row.within_limits)

    def to_csv(self, filepath: str | Path) -> None:
        """Write the table as CSV, a row per equipment, replacing the file.

        The limits and the temperatures are in Celsius, and the header says so.
        """
        with Path(filepath).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(_COLUMNS)
            writer.writerows(_record(row) for row in self.rows)

    def __str__(self) -> str:
        lines = [_HEADING, *(_line(row) for row in self.rows)]
        widths = [max(map(len, column)) for column in zip(*lines, strict=True)]
        text = [
            "  ".join(
                [line[0].ljust(widths[0])]
                + [cell.rjust(width) for cell, width in zip(line[1:-1], widths[1:-1], strict=True)]
                + [line[-1]]
            ).rstrip()
            for line in lines
        ]
        return "\n".join([*text, "Limits and temperatures in degC, uncertainty and margins in K."])


def evaluate(
    cases: Any,
    equipment: Iterable[Equipment],
    *,
    start: float | None = None,
) -> MarginTable:
    """The margins of each equipment over one case or several.

    Parameters
    ----------
    cases
        A model (:class:`~pycanha.ThermalModel` or its TMM), for the
        temperatures its nodes hold now, such as those a steady-state solver
        leaves; a :class:`~pycanha.tmm.DataModel`, for every stored time of a
        transient; or a mapping of case names to either, for the coldest and the
        hottest of them all.
    equipment
        The equipment with its limits. For limits that depend on the case
        (operating and non-operating), call this once for each set of cases.
    start
        Leave out the times of a transient before this one [s], such as those
        of the orbits before it is periodic.

    Raises
    ------
    ValueError
        If a node of an equipment is not in one of the cases, or a range has other
        nodes in one case than in another; if a case has no temperatures to look at,
        or has times without them, as a run that was interrupted leaves.
    """
    named = cases if isinstance(cases, Mapping) else {"": cases}
    if not named:
        msg = "no case to take the temperatures from"
        raise ValueError(msg)
    read = [_Case.read(str(name), source, start) for name, source in named.items()]
    rows = []
    for item in equipment:
        nodes = [case.nodes(item) for case in read]
        for case, one in zip(read, nodes, strict=True):
            if one != nodes[0]:
                other = ", ".join(sorted(one ^ nodes[0]))
                msg = f"{item.name}: only one of {read[0].text} and {case.text} has {other}"
                raise ValueError(msg)
        found = [case.extremes(item) for case in read]
        coldest, hottest = ([pair[side] for pair in found] for side in (0, 1))
        # argmin and argmax take the first NaN, so one is never hidden by the other cases.
        rows.append(
            Margin(
                item,
                coldest[int(np.argmin([one.temperature for one in coldest]))],
                hottest[int(np.argmax([one.temperature for one in hottest]))],
            )
        )
    return MarginTable(tuple(rows))


def read_equipment(filepath: str | Path) -> list[Equipment]:
    """Read equipment and limits from a CSV file.

    The columns, in any order and in upper or lower case, are ``equipment``, ``nodes`` (as
    :class:`Equipment` takes them in text), ``lower_C`` and ``upper_C``, or
    ``lower_K`` and ``upper_K``, and, if wanted, ``uncertainty_K``. Other columns
    are ignored. An empty limit is a side without one::

        equipment,nodes,lower_C,upper_C,uncertainty_K
        Battery,100-110,0,40,5
        Radiator,200 panel:5,-60,,5

    A file separated by semicolons, as a spreadsheet writes it where the comma
    is the decimal mark, is read too.

    Raises
    ------
    ValueError
        If a column is missing or repeated, a limit has another unit, a row has not
        as many cells as the heading or a value is not a number; the message has
        the line.
    """
    data = Path(filepath).read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")  # What a spreadsheet writes on Windows by default.
    semicolons = ";" in text.partition("\n")[0]
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=";" if semicolons else ",")
    columns = [name.strip().lower() for name in reader.fieldnames or ()]
    reader.fieldnames = columns
    # One of these with another unit, or none, or twice, would be a limit left out in silence.
    known = ("equipment", "nodes", "lower", "upper", "uncertainty")
    given = [name for name in columns if name.startswith(known)]
    unit = "k" if {"lower_k", "upper_k"} & set(given) else "c"
    limits = {f"lower_{unit}", f"upper_{unit}"}
    if (
        not {"equipment", "nodes"} <= set(given)
        or not limits & set(given)
        or not set(given) <= {"equipment", "nodes", *limits, "uncertainty_k"}
        or len(set(given)) < len(given)
    ):
        msg = (
            f"{filepath!s}: the columns must be equipment, nodes, lower_C and upper_C "
            f"(or lower_K and upper_K) and uncertainty_K; it has {columns}"
        )
        raise ValueError(msg)

    zero = _ZERO_CELSIUS if unit == "c" else 0.0
    found = []
    for row in reader:
        if not any(isinstance(cell, str) and cell.strip() for cell in row.values()):
            continue
        try:
            found.append(_read_row(row, unit, zero, decimal_comma=semicolons))
        except ValueError as error:
            msg = f"{filepath!s}, line {reader.line_num}: {error}"
            raise ValueError(msg) from error
    return found


def _read_row(row: Mapping[Any, Any], unit: str, zero: float, *, decimal_comma: bool) -> Equipment:
    """The equipment of one row of a CSV file; ``zero`` is 0 of its unit in kelvin."""
    # Where DictReader leaves the cells without a column, and the columns without a cell.
    if None in row or None in row.values():
        msg = "it does not have as many cells as the heading"
        raise ValueError(msg)
    lower, upper, uncertainty = (
        _read_number(row.get(column), decimal_comma=decimal_comma)
        for column in (f"lower_{unit}", f"upper_{unit}", "uncertainty_k")
    )
    item = Equipment(
        row["equipment"].strip(),
        row["nodes"].strip(),
        None if lower is None else lower + zero,
        None if upper is None else upper + zero,
        uncertainty or 0.0,
    )
    _parse(item)
    return item


def _read_number(cell: str | None, *, decimal_comma: bool) -> float | None:
    """The number of a cell; ``None`` for an empty one."""
    text = (cell or "").strip()
    if not text:
        return None
    return float(text.replace(",", ".") if decimal_comma else text)


# -- the temperatures of a case ------------------------------------------------


@dataclass(frozen=True)
class _Case:
    """The temperatures of one case, a row per time and a column per node."""

    name: str
    times: NDArray[np.float64] | None
    temperatures: NDArray[np.float64]
    #: The name of the submodel ("" for none) and the number of each column.
    owners: NDArray[np.str_]
    numbers: NDArray[np.int64]

    @classmethod
    def read(cls, name: str, source: Any, start: float | None) -> _Case:
        times: NDArray[np.float64] | None = None
        if isinstance(source, pcc.tmm.DataModel):
            labels = node_keys.column_labels(source)
            times = np.asarray(source.T.times, dtype=np.float64)
            temperatures = np.asarray(source.T.values, dtype=np.float64)
            # The solver makes room for every time before it starts.
            if temperatures.size and not np.all(np.any(temperatures != 0.0, axis=1)):
                msg = f"{_case_text(name)} has times at 0 K: was its run interrupted?"
                raise ValueError(msg)
            if start is not None:
                # Output times are sums of time steps: compare them with a tolerance.
                kept = times >= start - 1e-9 * max(1.0, abs(start))
                times, temperatures = times[kept], temperatures[kept]
        else:
            labels = [node_keys.label(source, key) for key in node_keys.keys(source)]
            tmm = source.tmm if hasattr(source, "tmm") else source
            values = tmm.nodes.get_values(pcc.tmm.NodeAttribute.T)
            temperatures = np.asarray(values, dtype=np.float64).reshape(1, -1)
        if temperatures.size == 0:
            after = "" if start is None else f" from {start:g} s on"
            msg = f"{_case_text(name)} has no temperatures{after}"
            raise ValueError(msg)
        owners, _, numbers = np.strings.rpartition(np.array(labels), ":")
        return cls(name, times, temperatures, owners, numbers.astype(np.int64))

    @property
    def text(self) -> str:
        return _case_text(self.name)

    def nodes(self, item: Equipment) -> set[str]:
        """The names of the nodes of an equipment that the case has."""
        return {self._node(column) for column in self._columns(item).tolist()}

    def extremes(self, item: Equipment) -> tuple[Extreme, Extreme]:
        """The coldest and the hottest of an equipment."""
        columns = self._columns(item)
        values = self.temperatures[:, columns]
        coldest, hottest = (
            divmod(int(place), len(columns)) for place in (np.argmin(values), np.argmax(values))
        )
        return self._at(columns, *coldest), self._at(columns, *hottest)

    def _at(self, columns: NDArray[np.intp], step: int, position: int) -> Extreme:
        column = int(columns[position])
        return Extreme(
            float(self.temperatures[step, column]),
            self._node(column),
            self.name,
            None if self.times is None else float(self.times[step]),
        )

    def _node(self, column: int) -> str:
        owner, number = str(self.owners[column]), int(self.numbers[column])
        return f"{owner}:{number}" if owner else str(number)

    def _columns(self, item: Equipment) -> NDArray[np.intp]:
        wanted = np.zeros(len(self.numbers), dtype=np.bool_)
        for text, owner, first, last in _parse(item):
            found = (self.owners == owner) & (self.numbers >= first) & (self.numbers <= last)
            if not found.any():
                msg = f"{item.name}: {self.text} has no node {text}"
                raise ValueError(msg)
            wanted |= found
        return np.flatnonzero(wanted)


def _case_text(name: str) -> str:
    return f"the case {name!r}" if name else "the case"


def _tokens(nodes: str | Sequence[int | str]) -> list[str]:
    return nodes.split() if isinstance(nodes, str) else [str(node).strip() for node in nodes]


def _margin(value: float) -> float:
    return round(value, _DECIMALS) + 0.0  # Not -0.0.


def _parse(item: Equipment) -> list[tuple[str, str, int, int]]:
    """The nodes of an equipment: each as written, its submodel and its first and last number."""
    found = []
    for text in _tokens(item.nodes):
        match = _NODES_RE.fullmatch(text)
        if match is None:
            msg = f"{item.name}: {text!r} is not a node, such as 12, 100-110 or panel:12"
            raise ValueError(msg)
        first = int(match["first"])
        # The names of the submodels do not tell upper from lower case, and are kept in lower.
        owner = (match["owner"] or "").lower()
        found.append((text, owner, first, int(match["last"] or first)))
    if not found:
        msg = f"{item.name}: it has no nodes"
        raise ValueError(msg)
    return found


# -- the table as text ---------------------------------------------------------


def _record(row: Margin) -> list[str]:
    """The cells of a row of the CSV file, in the order of ``_COLUMNS``."""
    item = row.equipment
    cells = [item.name, item.node_text, _number(item.uncertainty)]
    for limit, extreme, margin in (
        (item.lower, row.coldest, row.lower),
        (item.upper, row.hottest, row.upper),
    ):
        cells += [_celsius(limit), _celsius(extreme.temperature), _number(margin)]
        cells += [extreme.node, extreme.case, _number(extreme.time)]
    return [*cells, "yes" if row.within_limits else "no"]


def _line(row: Margin) -> tuple[str, ...]:
    """The cells of a row of the printed table."""

    def text(value: float | None, zero: float = 0.0) -> str:
        return "-" if value is None else f"{value - zero:.1f}"

    item = row.equipment
    return (
        item.name,
        text(item.uncertainty),
        text(item.lower, _ZERO_CELSIUS),
        text(row.coldest.temperature, _ZERO_CELSIUS),
        text(row.lower),
        text(item.upper, _ZERO_CELSIUS),
        text(row.hottest.temperature, _ZERO_CELSIUS),
        text(row.upper),
        "" if row.within_limits else "OUT OF LIMITS",
    )


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.10g}"


def _celsius(value: float | None) -> str:
    return "" if value is None else _number(value - _ZERO_CELSIUS)
