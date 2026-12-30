"""An analysis case's thermal model as the source tool generated it, checked against the case.

With ``products="esatan"`` the thermal model of a case is the analysis file the
source tool generated for it: the file at the case's working directory and
analysis file, read by the analysis-file reader (:mod:`pycanha.io.esatan_reader`),
with the analysis case definition file when the analysis file announces one.
That file is only as current as its last generation, so what the case's files
say is checked against it, and every difference is reported:

* the environment node, its temperature (in kelvin, through the template's and
  the file's ``TABS``) or the array of its time property, and the inactive node;
* the file's ``TABS`` against the template's, its model name against the title;
* whether an analysis case definition file is announced as ``acd_file`` asks;
* radiative conductors present when the results ask for them;
* the orbit period and positions, once the radiative case's mission is read.

The checks are diagnostics of the analysis-case reader's family (``ERE_DECK_*``);
the analysis file's own diagnostics join the report as its own file kind.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pycanha.io.coverage import CoverageRow, rows_from_status_table
from pycanha.io.errors import ModelReadError
from pycanha.tmm import keys as node_keys

from .analysis import EnvironmentTable
from .mission import MissionNotReadError
from .template import CELSIUS_TABS

if TYPE_CHECKING:
    from collections.abc import Callable

    from pycanha.io.diagnostics import Diagnostic

    from ..lang.diagnostics import DiagnosticCollector
    from .analysis import AnalysisCaseSpec
    from .specs import RadiativeCaseSpec

__all__ = ["CaseProductsError", "deck_rows", "esatan_products"]

#: Relative tolerance of a value compared with the analysis file's.
_TOLERANCE = 1e-9

#: The orbit times of the positions on the case's grid (s): written with six
#: decimals, and computed alike.
_TIME_TOLERANCE = 1e-4

#: The orbit times of the positions the source tool adds at eclipse events (s):
#: it places an event from an angle it finds only to a few ten-thousandths of a
#: degree, milliseconds in time.
_EVENT_TOLERANCE = 0.02

#: The period is written with seven significant digits.
_PERIOD_TOLERANCE = 1e-6


class CaseProductsError(ModelReadError):
    """The products asked for cannot be made for this case."""


def esatan_products(
    analysis: AnalysisCaseSpec,
    radiative: RadiativeCaseSpec | None,
    collector: DiagnosticCollector,
    *,
    relocate_includes: bool = False,
    on_diagnostic: Callable[[Diagnostic], None] | None = None,
) -> tuple[Any, list[Diagnostic]]:
    """Read the analysis file the source tool generated for *analysis*; check it.

    *radiative* is the case's one radiative case, whose mission the file's
    orbit times are checked against; None when it has not exactly one.
    Returns the thermal model and the analysis file's diagnostics; the checks
    against the case go to *collector*.  Raises :class:`CaseProductsError`
    when the case names no analysis file or the file does not exist.
    """
    deck = analysis.files.analysis
    if deck is None or deck.path is None:
        msg = f"analysis case {analysis.name} names no analysis file to read"
        raise CaseProductsError(msg)
    if not deck.exists:
        msg = (
            f"analysis case {analysis.name}: its analysis file {deck.path} does not exist; the "
            "source tool generates it (GENERATE_ANALYSIS_FILE) before it can be read"
        )
        raise CaseProductsError(msg)
    import pycanha as pc  # noqa: PLC0415 -- the compiled core, only for products

    from ...esatan_reader import ESATANReader  # noqa: PLC0415

    thermal_model = pc.ThermalModel(analysis.name)
    reader = ESATANReader(thermal_model, on_diagnostic=on_diagnostic)
    read = reader.parse_analysis_file(deck.path, relocate_includes=relocate_includes)
    _check(analysis, radiative, reader, thermal_model, Path(deck.path), collector)
    return thermal_model, list(read.items)


def _check(
    analysis: AnalysisCaseSpec,
    radiative: RadiativeCaseSpec | None,
    reader: Any,
    thermal_model: Any,
    path: Path,
    collector: DiagnosticCollector,
) -> None:
    """Compare what the case's files say with the analysis file read."""
    generation = analysis.generation
    if generation is None:
        collector.info(
            "ERE_DECK_NOT_CHECKED",
            f"{path.name}: the case's files never ask for it to be generated; it is read as "
            "it is, unchecked",
            line=analysis.line,
            source=analysis.source or None,
        )
        return
    line, source = generation.requests[-1].line, generation.requests[-1].source or None

    def differ(what: str, ours: object, theirs: object) -> None:
        collector.warning(
            "ERE_DECK_DIFFERS",
            f"{path.name}: {what} is {theirs} there and {ours} in the case's files; the thermal "
            "model is the file's, which is older or newer than the case",
            line=line,
            source=source,
        )

    def unchecked(why: str) -> None:
        collector.info("ERE_DECK_NOT_CHECKED", f"{path.name}: {why}", line=line, source=source)

    # By key: a node of ROOT (the environment node is one) by its number.
    nodes = set(node_keys.keys(thermal_model))
    labels = reader.node_labels
    environment = generation.environment_node
    if environment not in nodes or labels.get(environment, "").upper() != "ENVIRONMENT":
        differ("the environment node", environment, _labelled(labels, "ENVIRONMENT"))
    else:
        temperature = generation.environment_temperature
        if isinstance(temperature, float):
            stored = float(thermal_model.tmm.nodes.get_T(environment))
            kelvin = temperature - generation.tabs + reader.tabs
            if not _close(stored, kelvin):
                differ("the environment temperature (K)", kelvin, stored)
        elif isinstance(temperature, EnvironmentTable):
            _check_table(temperature, generation.tabs, reader, differ)
    inactive = generation.inactive_node
    if inactive not in reader.inactive_nodes:
        differ("the inactive node", inactive, sorted(reader.inactive_nodes) or "absent")
    # The template's TABS is that of its data blocks: so is the one compared here.
    tabs = float(reader.control_constants.get("TABS", CELSIUS_TABS))
    if not _close(tabs, generation.tabs):
        differ("TABS", generation.tabs, tabs)
    model, announced = _model_line(path)
    if model.upper() != generation.title.upper():
        differ("the model name ($MODEL, the generation's title)", generation.title, model)
    if announced != generation.acd_file:
        differ("the analysis case definition file (ACDFILE)", generation.acd_file, announced)
    conductors = reader.block_texts.get("$CONDUCTORS", "")
    wants = {"REF": "GR(", "TRANS_REF": "GR(", "VF": "GV("}
    for result in generation.results:
        marker = wants.get(result)
        if marker is not None and marker not in conductors.upper() and not announced:
            differ(f"{result} ({marker.rstrip('(')} conductors)", "asked for", "absent")
    _check_orbit(radiative, reader, thermal_model, differ, unchecked)


def _check_orbit(
    radiative: RadiativeCaseSpec | None,
    reader: Any,
    thermal_model: Any,
    differ: Callable[[str, object, object], None],
    unchecked: Callable[[str], None],
) -> None:
    """The file's orbit times and period against the radiative case's mission.

    The source tool writes the positions' times from zero at the first one
    (``ORBTIM``) and their span as the period (``PERIOD``).
    """
    found = next((v for k, v in reader.arrays.items() if k.upper() == "ORBTIM"), None)
    if found is None:
        return
    if radiative is None or radiative.mission is None:
        unchecked(
            "the orbit times are not checked: the case has no single radiative case with a mission"
        )
        return
    try:
        mission, positions = radiative.mission.to_mission("esatan")
        timeline = positions.timeline(mission)
    except (MissionNotReadError, ValueError, TypeError) as exc:
        unchecked(f"the orbit times are not checked: the mission is not built ({exc})")
        return
    ours = [float(t - timeline.time[0]) for t in timeline.time]
    theirs = [float(t) for t in found.ravel().tolist()]
    if len(ours) != len(theirs):
        differ("the number of orbit positions (ORBTIM)", len(ours), len(theirs))
        return
    near = _near_events(timeline, positions.eclipse_offset)
    for at_events, limit, where in (
        (False, _TIME_TOLERANCE, "grid"),
        (True, _EVENT_TOLERANCE, "event"),
    ):
        worst = max(
            (abs(a - b) for a, b, n in zip(ours, theirs, near, strict=True) if n is at_events),
            default=0.0,
        )
        if worst > limit:
            differ(
                f"the orbit times at {where} positions (ORBTIM, largest difference in s)",
                0.0,
                worst,
            )
    try:
        period = float(thermal_model.parameters.get_parameter("PERIOD"))
    except (KeyError, RuntimeError, AttributeError, ValueError):
        return
    span = ours[-1] if ours else 0.0
    if not math.isclose(period, span, rel_tol=_PERIOD_TOLERANCE):
        differ("the period (PERIOD, s)", span, period)


def _near_events(timeline: Any, offset: float | None) -> list[bool]:
    """Which positions sit at an eclipse event: within the eclipse offset of one (degrees).

    Without eclipse points (no offset) or without anomalies (an ephemeris) none do.
    """
    anomalies = [float(value) for value in timeline.anomaly]
    events = [float(event.anomaly) for event in timeline.events]
    if offset is None or not events:
        return [False] * len(anomalies)
    window = abs(offset) + 1e-6
    return [
        not math.isnan(value) and any(_degrees_apart(value, event) <= window for event in events)
        for value in anomalies
    ]


def _degrees_apart(first: float, second: float) -> float:
    gap = abs(first - second) % 360.0
    return min(gap, 360.0 - gap)


def _check_table(
    table: EnvironmentTable,
    tabs: float,
    reader: Any,
    differ: Callable[[str, object, object], None],
) -> None:
    """The environment's property array, as the file writes it, against the case's table."""
    name = f"Env_{table.property}"
    found = next((v for k, v in reader.arrays.items() if k.upper() == name.upper()), None)
    if found is None:
        differ(f"the environment property array {name}", "a table", "absent")
        return
    values = [float(item) for item in found.ravel().tolist()]
    written = [item for pair in zip(table.times, table.kelvin, strict=True) for item in pair]
    expected = [item if index % 2 == 0 else item - tabs for index, item in enumerate(written)]
    if len(values) != len(expected) or not all(
        _close(a, b) for a, b in zip(values, expected, strict=True)
    ):
        differ(f"the environment property array {name}", expected, values)


def _labelled(labels: dict[int | str, str], label: str) -> object:
    found = [number for number, text in labels.items() if text.upper() == label]
    return found[0] if found else "absent"


def _model_line(path: Path) -> tuple[str, bool]:
    """The model name the file's ``$MODEL`` line gives, and whether it announces an ACD file.

    The source tool names the model of an analysis file by the generation's title.
    """
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.upper().startswith("$MODEL"):
                parts = stripped[len("$MODEL") :].replace(",", " ").split()
                return (parts[0] if parts else ""), "ACDFILE" in (p.upper() for p in parts)
    return "", False


def _close(first: float, second: float) -> bool:
    return math.isclose(first, second, rel_tol=_TOLERANCE, abs_tol=1e-9)


@lru_cache(maxsize=1)
def deck_rows() -> tuple[CoverageRow, ...]:
    """The analysis-file reader's table in the shared schema."""
    from ..deck_coverage import rows  # noqa: PLC0415

    return tuple(rows_from_status_table(rows(), file_kind="d"))
