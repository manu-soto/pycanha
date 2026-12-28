"""products="esatan": the analysis file a case names, read and checked against the case."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import pytest

from pycanha.io.coverage import CaseCoverageError
from pycanha.io.esatan.cases import CaseSelectionError, load_case
from pycanha.io.esatan.cases.products import CaseProductsError

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import Diagnostic
    from pycanha.io.esatan.cases import Case

_RADIATIVE = "BEGIN_MODEL M\nRADIATIVE_CASE R;\nEND_MODEL\n"

_ANALYSIS = """BEGIN_MODEL M
ANALYSIS_CASE RUN;
DEFINE_ANALYSIS_CASE(analysis_case = RUN, radiative_case = R, working_directory = "{work}",
    analysis_file = "RUN.d", template_file = "{work}/RUN.tpl");
GENERATE_ANALYSIS_FILE(analysis_case = RUN, results = "GL, REF", environment = 900,
    environment_temperature = {env}, inactive = 901, acd_file = FALSE, title = "RUN");
END_MODEL
"""

_TEMPLATE = "$MODEL M\n  $CONSTANTS\n    $CONTROL\n{control}  $NODES\n$ENDMODEL M\n"

_DECK = """$MODEL {name}
  $NODES
    D1 = 'plate', T = 20.0, C = 10.0, A = 1.0, ALP = 0.5, EPS = 0.5;
    X{inactive} = 'INACTIVE_NODE', T = 0.0, A = 0.0, ALP = 0.0, EPS = 0.0;
    B900 = 'ENVIRONMENT', T = {deck_env},
     A = 1.0E+20, ALP = 1.0, EPS = 1.0;
  $CONDUCTORS
{conductors}  $CONSTANTS
    $CONTROL
{control}{constants}  $ARRAYS
{arrays}  $EVENTS
  $SUBROUTINES
  $INITIAL
  $EXECUTION
  $VARIABLES1
  $VARIABLES2
  $OUTPUTS
$ENDMODEL {name}
"""

_PROPERTY = (
    "REAL envd[2, 2] = {0.0, -270.0, 600.0, -200.0};\nPROPERTY envp;\n"
    'envp = DEFINE_PROPERTY(dependence = "TIME", data = envd);\n'
)

_ARRAY = "    $REAL\n      Env_envp(2, 2) =\n       0.0, -270.0,\n       600.0, {second};\n"


def quiet(_: object) -> None:
    return None


class Changes(TypedDict, total=False):
    """Keywords of :func:`load` that a test passes as one dict."""

    env: str
    deck_env: str
    name: str
    inactive: int
    conductors: str
    control: str
    arrays: str
    constants: str
    radiative: str


def load(
    tmp_path: Path,
    *,
    env: str = "-270.0",
    deck_env: str = "-270.0",
    name: str = "RUN",
    inactive: int = 901,
    conductors: str = "    GR(1, 900) = 0.5;\n",
    control: str = "",
    template_control: str = "",
    arrays: str = "",
    constants: str = "",
    radiative: str = _RADIATIVE,
    before: str = "",
    write_deck: bool = True,
    strict: bool = False,
) -> Case:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    (work / "RUN.tpl").write_text(_TEMPLATE.format(control=template_control), encoding="utf-8")
    if write_deck:
        (work / "RUN.d").write_text(
            _DECK.format(
                name=name,
                inactive=inactive,
                deck_env=deck_env,
                conductors=conductors,
                control=control,
                arrays=arrays,
                constants=constants,
            ),
            encoding="utf-8",
        )
    erk = tmp_path / "r.erk"
    erk.write_text(radiative, encoding="utf-8")
    ere = tmp_path / "a.ere"
    body = _ANALYSIS.format(work=work.as_posix(), env=env)
    ere.write_text(body.replace("BEGIN_MODEL M\n", f"BEGIN_MODEL M\n{before}"), encoding="utf-8")
    heard.clear()
    return load_case(erk, ere, products="esatan", strict=strict, on_diagnostic=heard.append)


#: The diagnostics of the last load, as they were given.
heard: list[Diagnostic] = []


def differences(case: Case) -> list[str]:
    """The messages of the differences the last load found; the report agrees on their count."""
    found = [d.message for d in heard if d.code == "ERE_DECK_DIFFERS"]
    counted = sum(e.count for e in case.report.entries if "ERE_DECK_DIFFERS" in e.codes)
    assert counted == len(found)
    return found


def test_the_thermal_model_is_the_analysis_file_and_agrees_with_the_case(tmp_path: Path) -> None:
    case = load(tmp_path)
    assert case.thermal_model is not None
    nodes = case.thermal_model.tmm.nodes
    assert set(nodes.node_numbers().tolist()) == {1, 900}
    assert nodes.get_T(900) == pytest.approx(3.15)
    assert differences(case) == []
    kinds = {entry.row.file_kind for entry in case.report.entries if entry.row is not None}
    assert "d" in kinds


@pytest.mark.parametrize(
    ("changes", "what"),
    [
        ({"deck_env": "-200.0"}, "environment temperature"),
        ({"inactive": 77}, "inactive node"),
        ({"name": "OTHER"}, "model name"),
        ({"conductors": "    GL(1, 900) = 0.5;\n"}, "REF"),
        ({"control": "      TABS = 0.0;\n"}, "TABS"),
    ],
)
def test_every_difference_from_the_case_is_reported(
    tmp_path: Path, changes: Changes, what: str
) -> None:
    case = load(tmp_path, **changes)
    (found,) = differences(case)
    assert what in found
    with pytest.raises(CaseCoverageError, match="analysis file differing from the case"):
        load(tmp_path, strict=True, **changes)


def test_a_kelvin_template_and_file_agree_on_the_unconverted_environment(tmp_path: Path) -> None:
    case = load(tmp_path, control="      TABS = 0.0;\n", template_control="      TABS = 0.0;\n")
    assert differences(case) == []
    assert case.thermal_model.tmm.nodes.get_T(900) == pytest.approx(-270.0)


def test_the_environment_property_is_checked_against_its_array(tmp_path: Path) -> None:
    matching = load(
        tmp_path,
        env="envp",
        deck_env="INTRP1(TIMEM, Env_envp, 1)",
        before=_PROPERTY,
        arrays=_ARRAY.format(second="-200.0"),
    )
    assert differences(matching) == []
    other = load(
        tmp_path,
        env="envp",
        deck_env="INTRP1(TIMEM, Env_envp, 1)",
        before=_PROPERTY,
        arrays=_ARRAY.format(second="-210.0"),
    )
    assert len(differences(other)) == 1


_ORBIT = (
    "BEGIN_MODEL M\nRADIATIVE_CASE R;\n"
    "DEFINE_MISSION(radiative_case = R, alt_p = 7.0e5, alt_a = 7.0e5, "
    'position_method = "ANGLE", angle_gap = 90.0);\nEND_MODEL\n'
)


_ECLIPSES = _ORBIT.replace(
    "angle_gap = 90.0);", "angle_gap = 30.0, eclipse_points = TRUE, eclipse_offset = 0.5);"
)


def _orbit_deck(times: list[float], period: float, radiative: str = _ORBIT) -> Changes:
    values = ", ".join(f"{time:.6f}" for time in times)
    return {
        "arrays": f"    $REAL\n      ORBTIM({len(times)}) = {values};\n",
        "constants": f"    $REAL\n      PERIOD = {period:.6E};\n",
        "radiative": radiative,
    }


def test_the_orbit_times_and_period_are_checked_against_the_mission(tmp_path: Path) -> None:
    probe = load(tmp_path, radiative=_ORBIT)
    timeline = probe.timeline()
    times = [float(t - timeline.time[0]) for t in timeline.time]
    span = times[-1]
    assert differences(load(tmp_path, **_orbit_deck(times, span))) == []
    shifted = [*times[:2], times[2] + 10.0, *times[3:]]
    (found,) = differences(load(tmp_path, **_orbit_deck(shifted, span)))
    assert "orbit times" in found
    (found,) = differences(load(tmp_path, **_orbit_deck(times, span * 1.01)))
    assert "period" in found
    (found,) = differences(load(tmp_path, **_orbit_deck(times[:-1], span)))
    assert "number of orbit positions" in found


def test_positions_at_eclipse_events_are_held_to_the_event_placement(tmp_path: Path) -> None:
    timeline = load(tmp_path, radiative=_ECLIPSES).timeline()
    times = [float(t - timeline.time[0]) for t in timeline.time]
    on_grid = [abs(a / 30.0 - round(a / 30.0)) < 1e-9 for a in timeline.anomaly]
    event = on_grid.index(False)
    grid = next(i for i, on in enumerate(on_grid) if on and i > 0)

    def moved(index: int, by: float) -> list[float]:
        return [t + by if i == index else t for i, t in enumerate(times)]

    assert (
        differences(load(tmp_path, **_orbit_deck(moved(event, 0.01), times[-1], _ECLIPSES))) == []
    )
    (found,) = differences(load(tmp_path, **_orbit_deck(moved(event, 0.05), times[-1], _ECLIPSES)))
    assert "event positions" in found
    (found,) = differences(load(tmp_path, **_orbit_deck(moved(grid, 0.001), times[-1], _ECLIPSES)))
    assert "grid positions" in found


def test_a_case_whose_file_was_never_generated_has_no_products(tmp_path: Path) -> None:
    with pytest.raises(CaseProductsError, match="does not exist"):
        load(tmp_path, write_deck=False)


def test_products_need_an_analysis_case(tmp_path: Path) -> None:
    erk = tmp_path / "r.erk"
    erk.write_text(_RADIATIVE, encoding="utf-8")
    with pytest.raises(CaseSelectionError, match="define none"):
        load_case(erk, products="esatan", on_diagnostic=quiet)


def test_the_environment_is_not_a_submodels_node_of_that_number(tmp_path: Path) -> None:
    # A submodel may have its own nodes 900 and 901, which are not the case's.
    panel = (
        "  $MODEL PANEL\n  $NODES\n"
        "    D900 = 'ENVIRONMENT', T = 50.0, C = 10.0;\n"
        "    D901 = 'plate', T = 60.0, C = 10.0;\n"
        "  $CONDUCTORS\n    GL(900, 901) = 0.5;\n  $ENDMODEL PANEL\n"
    )
    work = tmp_path / "work"
    load(tmp_path)
    deck = work / "RUN.d"
    text = deck.read_text(encoding="utf-8").replace("$MODEL RUN\n", "$MODEL RUN\n" + panel, 1)
    deck.write_text(text, encoding="utf-8")
    case = load(tmp_path, write_deck=False)
    assert differences(case) == []
    model = case.thermal_model
    assert model is not None
    submodel = model.tmm.submodel_id("panel")
    assert submodel is not None
    assert model.tmm.nodes.get_T(900, submodel=submodel) == pytest.approx(323.15)
    assert model.tmm.nodes.get_T(900) == pytest.approx(3.15)
