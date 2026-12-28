"""``pycanha.io.esatan.run``: from an analysis file to its results, in one call.

The deck of the first tests is a whole analysis of a made-up heated plate, whose
equations the test also solves by itself.
"""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

import h5py
import numpy as np
import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io import ESATANReader, load_results
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan import DeckNotSupportedError, run
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan.ops import OpsRuntimeError, OpsUnsupportedError
from pycanha.tmm import keys

from .ops.blocks import fixed_form

if TYPE_CHECKING:
    from pathlib import Path

TABS = 273.15

PLATE = """\
$MODEL HPLATE
  $NODES
    D1 = 'PANEL', T = 20.0, C = 900.0;
    D2 = 'PLATE', T = 20.0, C = 600.0;
    D3 = 'BOX', T = 20.0, C = 1500.0, QI = 4.0;
    B90 = 'BASE', T = 10.0;
    B99 = 'SPACE', T = -270.0;
  $CONDUCTORS
    GL(1, 2) = 1.2;
    GL(2, 3) = 0.6;
    GL(3, 90) = 0.35;
    GR(1, 99) = 0.12;
    GR(2, 99) = 0.05;
    GR(1, 3) = 0.02;
  $CONSTANTS
    $REAL
      PHEAT = 30.0;
      TLOW = -8.0;
      THIGH = -4.0;
    $CONTROL
      STEFAN = 5.670374419D-8;
      RELXCA = 1.0D-10;
      NLOOP = 20000;
  $ARRAYS
    $REAL
      ORBTIM(5) = 0.0, 1200.0, 3600.0, 4200.0, 6000.0;
      SUN(5) = 60.0, 90.0, 60.0, 0.0, 60.0;
  $EVENTS
  $SUBROUTINES
      SUBROUTINE HEATER
C The heater of the box follows the temperature of the plate.
      IF (T2 .LT. TLOW) QR3 = PHEAT
      IF (T2 .GT. THIGH) QR3 = 0.0D0
      RETURN
      END
  $INITIAL
      QS1 = 45.0D0
  $EXECUTION
      CALL SOLVFM
      TIMEND = 12000.0D0
      DTIMEI = 20.0D0
      OUTINT = 1000.0D0
      CALL SLCRNC
  $VARIABLES1
      IF (SOLVER(1:4) .EQ. 'TRTH') THEN
        QS1 = INTCYC(TIMEM, ORBTIM, SUN, 1, 6000.0D0, 0.0D0)
      END IF
  $VARIABLES2
      IF (SOLVER(1:4) .EQ. 'TRTH') CALL HEATER
  $OUTPUTS
      CALL PRNCSV(' ', 'T,QS,QR', CURRENT, 'NODE', 'PLATE.CSV')
$ENDMODEL HPLATE
"""
#: The same plate for :func:`_plate_by_hand`: nodes 1, 2, 3, the base and space.
STEFAN = 5.670374419e-8
LINEAR = {(0, 1): 1.2, (1, 2): 0.6, (2, 3): 0.35}
RADIATIVE = {(0, 4): 0.12, (1, 4): 0.05, (0, 2): 0.02}
CAPACITIES = np.array([900.0, 600.0, 1500.0])
SUN = ([0.0, 1200.0, 3600.0, 4200.0, 6000.0], [60.0, 90.0, 60.0, 0.0, 60.0])


def _symmetric(couplings: dict[tuple[int, int], float]) -> np.ndarray:
    matrix = np.zeros((5, 5))
    for (i, j), value in couplings.items():
        matrix[i, j] = matrix[j, i] = value
    return matrix


def _heat(t: np.ndarray, sun: float, heater: float) -> tuple[np.ndarray, np.ndarray]:
    """The heat into nodes 1 to 3 [W] at ``t`` [deg C], and its derivatives."""
    kelvin = np.array([*t, 10.0, -270.0]) + TABS
    linear, radiative = _symmetric(LINEAR), _symmetric(RADIATIVE) * STEFAN
    slope = linear + 4.0 * radiative * kelvin**3
    slope -= np.diag((linear + 4.0 * radiative * kelvin[:, None] ** 3).sum(axis=1))
    heat = linear * (kelvin - kelvin[:, None]) + radiative * (kelvin**4 - kelvin[:, None] ** 4)
    return heat.sum(axis=1)[:3] + np.array([sun, 0.0, 4.0 + heater]), slope[:3, :3]


def _plate_by_hand() -> np.ndarray:
    """Time [s], temperatures [deg C] and heater [W] of the plate each 1000 s, without pycanha.

    Its equations by Newton's method: the steady state with 45 W on node 1, and
    from it Crank-Nicolson steps of 20 s, the heater switched between two steps.
    """
    t, heater = np.zeros(3), 0.0
    for _ in range(30):
        heat, slope = _heat(t, 45.0, heater)
        t -= np.linalg.solve(slope, heat)
    rows = [[0.0, *t, heater]]
    storage = CAPACITIES / 20.0
    for step in range(600):
        suns = [float(np.interp(20.0 * (step + k) % 6000.0, *SUN)) for k in (0, 1)]
        start, before = t.copy(), _heat(t, suns[0], heater)[0]
        for _ in range(10):
            heat, slope = _heat(t, suns[1], heater)
            residual = storage * (t - start) - 0.5 * (before + heat)
            t = t - np.linalg.solve(np.diag(storage) - 0.5 * slope, residual)
        if (step + 1) % 50 == 0:
            rows.append([20.0 * (step + 1), *t, heater])
        if t[1] < -8.0:
            heater = 30.0
        elif t[1] > -4.0:
            heater = 0.0
    return np.array(rows)


STEADY_CALL = fixed_form("CALL SOLVFM")
TRANSIENT_CALL = fixed_form(
    "TIMEND = 600.0D0", "DTIMEI = 60.0D0", "OUTINT = 300.0D0", "CALL SLCRNC"
)


@pytest.fixture
def plate(tmp_path: Path) -> Path:
    return _written(tmp_path, PLATE)


def _written(folder: Path, text: str, name: str = "deck.d") -> Path:
    path = folder / name
    path.write_text(text, encoding="latin-1")
    return path


def _deck(folder: Path, execution: str = STEADY_CALL, **blocks: str) -> Path:
    """A two-node deck; ``blocks`` replaces or adds others by name (``variables1="..."``)."""
    texts = {
        "nodes": "D1 = 'HOT', T = 20.0, C = 100.0, QI = 5.0;\nB9 = 'SINK', T = 0.0;",
        "conductors": "GL(1, 9) = 0.5;",
        "control": "RELXCA = 1.0D-9; NLOOP = 500; STEFAN = 5.670374419D-8;",
        "execution": execution,
        **blocks,
    }
    texts["constants"] = "$CONTROL\n" + texts.pop("control")
    lines = [f"${name.upper()}\n{text}" for name, text in texts.items()]
    return _written(folder, "\n".join(["$MODEL SMALL", *lines, "$ENDMODEL SMALL", ""]))


def _table(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8", newline="") as handle:
        head, *rows = csv.reader(handle)
    return head, np.array(rows, dtype=float)


# -- a whole analysis ------------------------------------------------------------


def test_the_solutions_are_those_of_the_equations(plate: Path, tmp_path: Path) -> None:
    result = run(plate, tmp_path / "out")
    assert list(result.solutions) == ["steady", "transient"]
    steady, transient = result.solutions.values()
    assert keys.column_labels(steady) == ["1", "2", "3", "90", "99"]
    expected = _plate_by_hand()
    assert steady.T.values[:, :3] - TABS == pytest.approx(expected[:1, 1:4], abs=1e-6)
    assert transient.T.times == pytest.approx(expected[:, 0])
    assert transient.T.values[:, :3] - TABS == pytest.approx(expected[:, 1:4], abs=1e-6)
    heater = transient.QR.values[:, 2]
    assert heater == pytest.approx(expected[:, 4])
    assert set(heater) == {0.0, 30.0}
    assert len(result.diagnostics) == 0


def test_a_step_ends_with_the_properties_of_its_own_temperatures(tmp_path: Path) -> None:
    """ESATAN refreshes them in a step's first two iterations, or in all with METHOD = 2.

    Two of its iterations are two sweeps; two direct solves are most of the
    step, and the properties would stay those of a temperature far from it.
    """
    blocks = {
        "nodes": (
            "D1 = 'HOT', T = -150.0, C = INTRP1(T1, CP, 1);\n"
            "D2 = 'MID', T = -150.0, C = INTRP1(T2, CP, 1);\nB9 = 'SINK', T = 50.0;"
        ),
        "conductors": (
            "GL(1, 9) = 0.05;\nGR(1, 9) = 0.05;\nGL(1, 2) = CNDFN1(T1, T2, CP, 1) * 0.01;"
        ),
        "arrays": "$REAL\nCP(2, 3) = -150.0, 5.0, -50.0, 80.0, 50.0, 100.0;",
    }
    found = []
    for method in ("METHOD = 0", "METHOD = 2"):
        execution = "\n".join([fixed_form(method), TRANSIENT_CALL])
        solution = run(_deck(tmp_path, execution, **blocks)).solutions["transient"]
        found.append(solution.T.values[1:, :2])
    assert found[0] == pytest.approx(found[1], abs=1e-7)


@pytest.mark.skipif(not hasattr(pcc.tmm, "Heaters"), reason="pycanha-core without native heaters")
@pytest.mark.parametrize("method", ["METHOD = 0", "METHOD = 2"])
def test_a_heater_elsewhere_changes_no_property(tmp_path: Path, method: str) -> None:
    """Of nodes 1 and 2, with a heater on node 3 that is joined to the sink alone."""
    heater = (
        "CALL HEATER_DEFINE('H1', 'FAR', -500.0D0, -499.0D0, 1, 'FAR', 0, 0, 1.0D0, 0, 1.0D0,",
        "     &1.0D0, 1, 0, 1, 0.0D0, 1.0D0, -500.0D0)",
    )
    nodes = (
        "D1 = 'HOT', T = -150.0, C = INTRP1(T1, CP, 1);\n"
        "D2 = 'MID', T = -150.0, C = INTRP1(T2, CP, 1);\n"
        "D3 = 'FAR', T = -150.0, C = 1.0;\nB9 = 'SINK', T = 50.0;"
    )
    conductors = (
        "GL(1, 9) = 0.05;\nGR(1, 9) = 0.05;\nGL(1, 2) = CNDFN1(T1, T2, CP, 1) * 0.01;\n"
        "GL(3, 9) = 1.0;"
    )
    arrays = "$REAL\nCP(2, 3) = -150.0, 5.0, -50.0, 80.0, 50.0, 100.0;"
    found = []
    for initial in ("", "\n".join([fixed_form(heater[0]), heater[1]])):
        deck = _deck(
            tmp_path,
            "\n".join([fixed_form(method), TRANSIENT_CALL]),
            nodes=nodes,
            conductors=conductors,
            arrays=arrays,
            initial=initial,
        )
        found.append(run(deck).solutions["transient"].T.values)
    assert found[1] == pytest.approx(found[0], abs=1e-7)


def test_the_results_are_saved_as_hdf5_and_csv(plate: Path, tmp_path: Path) -> None:
    folder = tmp_path / "out"
    result = run(plate, folder, entities=("T", "QR"), csv=("t", "QR"))
    assert result.directory == folder
    assert {path.name for path in folder.iterdir()} == {
        *("deck.h5", "deck_diagnostics.txt", "PLATE.CSV"),
        *("deck_steady_T.csv", "deck_steady_QR.csv"),
        *("deck_transient_T.csv", "deck_transient_QR.csv"),
    }
    assert [path.name for path in result.csv_files] == [
        *("deck_steady_T.csv", "deck_steady_QR.csv"),
        *("deck_transient_T.csv", "deck_transient_QR.csv"),
    ]
    head, rows = _table(folder / "deck_transient_T.csv")
    assert head == ["TIME", "T1", "T2", "T3", "T90", "T99"]
    assert rows[:, :4] == pytest.approx(_plate_by_hand()[:, :4], abs=1e-6)  # the deck's degrees
    head, rows = _table(folder / "deck_transient_QR.csv")
    assert head[3] == "QR3"
    assert rows[6, 3] == 30.0

    # The HDF5 file gives both solutions back, in kelvin, to a model with the same nodes.
    again = ThermalModel("again")
    ESATANReader(again).parse_analysis_file(plate)
    load_results(again, result.results_file, overwrite=True)
    models = again.tmm.thermal_data.models
    for name, data in result.solutions.items():
        loaded = models.get_model(name)
        assert np.array_equal(loaded.T.times, data.T.times)
        assert np.array_equal(loaded.T.values, data.T.values)
    assert again.tmm.nodes.get_T(1) == result.model.tmm.nodes.get_T(1)


def test_the_folder_is_beside_the_deck_and_a_second_run_replaces_it(tmp_path: Path) -> None:
    deck = _deck(tmp_path, outputs=fixed_form("CALL PRNDTB(' ', 'T', CURRENT)"))
    first = run(deck)
    assert first.directory == tmp_path / "deck_pycanha"
    listing = first.directory / "deck_listing.out"
    size = listing.stat().st_size
    assert size > 0
    run(deck)
    assert listing.stat().st_size == size


def test_a_run_shows_what_it_solved_and_where(plate: Path, tmp_path: Path) -> None:
    text = repr(run(plate, tmp_path / "out"))
    assert "steady: 1 output time, 0 s" in text
    assert "transient: 13 output times, 0 to 12000 s" in text
    assert str(tmp_path / "out") in text


def test_the_results_of_an_earlier_run_do_not_stay(tmp_path: Path) -> None:
    """Those of its own names go; the others are the deck's and are listed."""
    folder = tmp_path / "out"
    run(_deck(tmp_path, "\n".join([STEADY_CALL, TRANSIENT_CALL])), folder)
    (folder / "MINE.CSV").write_text("1", encoding="utf-8")
    result = run(_deck(tmp_path), folder)
    names = {path.name for path in folder.iterdir()}
    assert "deck_steady_T.csv" in names
    assert "deck_transient_T.csv" not in names
    (said,) = [d.message for d in result.diagnostics if d.code == "DECK_EARLIER_FILES"]
    assert said.startswith("MINE.CSV:")
    # A deck that is refused leaves what there was.
    with pytest.raises(DeckNotSupportedError):
        run(_deck(tmp_path, fixed_form("CALL SLGEAR")), folder)
    assert (folder / "deck_steady_T.csv").exists()


def test_a_solution_starts_when_the_time_goes_back(tmp_path: Path) -> None:
    """Transients that go on in time are one solution; one that starts again is another."""
    more = fixed_form("TIMEO = TIMEND", "TIMEND = 1200.0D0", "CALL SLCRNC")
    again = fixed_form("TIMEO = 0.0D0", "TIMEND = 300.0D0", "CALL SLCRNC")
    result = run(_deck(tmp_path, "\n".join([TRANSIENT_CALL, more, again])))
    assert list(result.solutions) == ["transient", "transient_2"]
    times = [data.T.times.tolist() for data in result.solutions.values()]
    assert times == [[0.0, 300.0, 600.0, 600.0, 900.0, 1200.0], [0.0, 300.0]]


@pytest.mark.parametrize(
    ("options", "said"),
    [({"entities": ("T", "XX")}, "XX"), ({"entities": ("QI",)}, "must be among the entities")],
)
def test_entities_that_do_not_exist_are_refused(
    tmp_path: Path, options: dict[str, tuple[str, ...]], said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        run(_deck(tmp_path), **options)  # type: ignore[arg-type]


def test_submodels_are_named_in_the_results(tmp_path: Path) -> None:
    text = """\
$MODEL TOP
  $MODEL PANEL
    $NODES
      D1 = 'SKIN', T = 20.0, C = 10.0, QI = 2.0;
      D2 = 'RIB', T = 20.0, C = 10.0;
    $CONDUCTORS
      GL(1, 2) = 0.5;
  $ENDMODEL PANEL
  $NODES
    B1 = 'SINK', T = 0.0;
  $CONDUCTORS
    GL(PANEL:2, 1) = 0.25;
  $EXECUTION
      CALL SOLVFM
  $OUTPUTS
      CALL PRNCSV(' ', 'T', CURRENT, 'NODE', 'NODES.CSV')
      CALL DMPTMD(' ', 'NODES', CURRENT, ' ')
$ENDMODEL TOP
"""
    result = run(_written(tmp_path, text))
    labels = keys.column_labels(result.solutions["steady"])
    assert sorted(labels) == ["1", "panel:1", "panel:2"]
    head, rows = _table(result.directory / "deck_steady_T.csv")
    found = dict(zip(head, rows[0], strict=True))
    assert found == pytest.approx({"TIME": 0.0, "T1": 0.0, "T:panel:1": 12.0, "T:panel:2": 8.0})
    written = (result.directory / "NODES.CSV").read_text(encoding="latin-1")
    assert "T:panel:1" in written
    # As ESATAN dumps them: the number in its model, and the model's place in the list.
    with h5py.File(result.directory / "TOP.TMD") as handle:
        models = np.asarray(handle["AnalysisSet1/models"])
        nodes = np.asarray(handle["AnalysisSet1/thermalNodes"]).tolist()
    assert [(m["modelName"], int(m["parentId"]), m["modelPath"]) for m in models] == [
        (b"TOP", 0, b"TOP"),
        (b"panel", 1, b"TOP:panel"),
    ]
    assert sorted(nodes) == [[1, 1], [1, 2], [2, 2]]


# -- what is not supported ----------------------------------------------------------


def test_everything_unsupported_is_listed_before_anything_is_solved(tmp_path: Path) -> None:
    deck = _deck(
        tmp_path,
        "\n".join([STEADY_CALL, fixed_form("CALL SLFWBK")]),
        conductors="GL(1, 9) = 0.5;\nGP(1, 9) = 1.0;",
        variables1=fixed_form("QI1 = 5.0D0", "GV(1, 9) = 0.1D0"),
        events=fixed_form("X = 1"),
        outputs=fixed_form("CALL PRNDTB(' ', 'T', CURRENT)", "CALL DMPTHM(' ')"),
    )
    with pytest.raises(DeckNotSupportedError) as caught:
        run(deck)
    assert isinstance(caught.value, EsatanParseError)
    assert not (tmp_path / "deck_pycanha").exists()
    found = {problem.allow: problem for problem in caught.value.problems}
    assert {"DECK_FLUID_CONDUCTOR", "$EVENTS", "SLFWBK"} <= set(found)
    assert found["SLFWBK"].where == "$EXECUTION line 3"
    assert found["SLFWBK"].statement == "CALL SLFWBK"
    places = {problem.where for problem in caught.value.problems}
    assert {"$VARIABLES1 line 3", "$OUTPUTS line 3"} <= places
    message = str(caught.value)
    assert message.startswith("deck.d was not solved")
    assert "What pycanha does not do yet:" in message
    assert "allow=(" in message
    assert "What has to be corrected" not in message

    # With all of them allowed the rest is solved, and each one says it was left out.
    result = run(deck, allow=[name for name in found if name is not None])
    assert result.solutions["steady"].T.values[0, 0] - TABS == pytest.approx(10.0)
    assert "DECK_FLUID_CONDUCTOR" in result.diagnostics.codes()
    left_out = " ".join(d.message for d in result.diagnostics if d.severity is Severity.UNSUPPORTED)
    for name in ("$EVENTS", "SLFWBK", "GV", "DMPTHM"):
        assert name in left_out


def test_a_mistake_of_the_deck_cannot_be_allowed(tmp_path: Path) -> None:
    deck = _deck(tmp_path, variables1=fixed_form("QI7 = 1.0D0", "CALL NOTHERE", "QI1 = (2.0D0"))
    with pytest.raises(DeckNotSupportedError) as caught:
        run(deck, allow=("NOTHERE", "OPS_UNKNOWN_NAME"))
    assert all(problem.allow is None for problem in caught.value.problems)
    assert "What has to be changed in the deck:" in str(caught.value)


def test_the_same_problem_is_said_once_with_its_places(tmp_path: Path) -> None:
    deck = _deck(tmp_path, variables1=fixed_form(*["CALL SLGEAR"] * 7))
    with pytest.raises(DeckNotSupportedError) as caught:
        run(deck)
    message = str(caught.value)
    assert message.count("[SLGEAR]") == 1
    assert message.count(": CALL SLGEAR") == 5
    assert "and 2 more" in message


def test_events_with_only_comments_are_no_events(tmp_path: Path) -> None:
    run(_deck(tmp_path, events="C nothing here\n# nor here"))


def test_a_literal_of_another_type_is_refused_or_converted(tmp_path: Path) -> None:
    """ESATAN reads 20.0 as practically zero where it takes 20.0D0; zero is zero."""
    arrays = "$REAL\nX(2) = 0.0, 100.0;\nY(2) = 0.0, 10.0;"
    call = "QI1 = INTCYC({}, X, Y, 1, 100.0D0, 0.0)"
    deck = _deck(tmp_path, arrays=arrays, variables1=fixed_form(call.format("20.0")))
    with pytest.raises(DeckNotSupportedError, match="argument_mismatch='convert'") as caught:
        run(deck)
    assert [problem.allow for problem in caught.value.problems] == [None]
    result = run(deck, argument_mismatch="convert")
    assert result.solutions["steady"].T.values[0, 0] - TABS == pytest.approx(4.0)
    assert "OPS_ARGUMENT_CONVERTED" in result.diagnostics.codes()
    # As a D exponent says it: nothing to refuse (the reader keeps the exponent).
    result = run(_deck(tmp_path, arrays=arrays, variables1=fixed_form(call.format("2.0D1"))))
    assert result.solutions["steady"].T.values[0, 0] - TABS == pytest.approx(4.0)


def test_control_constants_with_no_effect_are_reported(tmp_path: Path) -> None:
    deck = _deck(tmp_path, control="RELXCA = 1.0D-9; NLOOP = 500; RELXMA = 0.5;")
    result = run(deck)
    said = [d.message for d in result.diagnostics if d.code == "DECK_CONTROL_NOT_USED"]
    assert len(said) == 1
    assert "RELXMA" in said[0]
    assert "NLOOP" not in said[0]
    # Nor does it do more when a block sets it.
    result = run(_deck(tmp_path, initial=fixed_form("RELXMA = 0.5D0", "NLOOP = 400")))
    assert [d.message for d in result.diagnostics if d.code == "DECK_CONTROL_NOT_USED"] == said


def test_an_inactive_node_used_by_a_block_is_named(tmp_path: Path) -> None:
    nodes = (
        "D1 = 'HOT', T = 20.0, C = 100.0, QI = 5.0;\nX5 = 'OFF', T = 0.0;\nB9 = 'SINK', T = 0.0;"
    )
    with pytest.raises(DeckNotSupportedError, match="inactive") as caught:
        run(_deck(tmp_path, nodes=nodes, variables1=fixed_form("QI5 = 1.0D0")))
    assert caught.value.problems[0].allow == "entity of an inactive node"


@pytest.mark.parametrize(
    ("blocks", "name"),
    [
        ({"initial": fixed_form("TAB(2, 1) = 1.0D0", "TAB(2, 2) = 1.0D0")}, "TAB"),
        ({"initial": fixed_form("NK = 4")}, "NK"),
        (
            {
                "initial": fixed_form("CALL OUTER(TAB(2, 1))"),
                "subroutines": fixed_form(
                    *("SUBROUTINE OUTER(X)", "DOUBLE PRECISION X", "CALL INNER(X)", "END"),
                    *("SUBROUTINE INNER(Y)", "DOUBLE PRECISION Y", "Y = 1.0D0", "END"),
                ),
            },
            "TAB",
        ),
    ],
)
def test_data_a_formula_would_not_follow_cannot_be_changed(
    tmp_path: Path, blocks: dict[str, str], name: str
) -> None:
    """ESATAN reads the table and the constant again; pycanha's formulas hold their first value."""
    data = {
        "nodes": (
            "D1 = 'HOT', T = 20.0, C = 100.0, QI = 5.0;\n"
            "D2 = 'TWO', T = 20.0, C = 100.0 * NK, QI = 5.0;\nB9 = 'SINK', T = 0.0;"
        ),
        "conductors": "GL(1, 9) = INTRP1(T1, TAB, 1);\nGL(2, 9) = 0.5 * NK;",
        "arrays": "$REAL\nTAB(2, 2) = -100.0, 0.5, 100.0, 0.5;",
        "control": "RELXCA = 1.0D-9; NLOOP = 500;\n$INTEGER\nNK = 1;",
    }
    assert run(_deck(tmp_path, **data)).solutions["steady"].T.values[0, 0] - TABS == pytest.approx(
        10.0
    )
    with pytest.raises(DeckNotSupportedError, match=f"{name} is changed by") as caught:
        run(_deck(tmp_path, **data, **blocks))
    assert {problem.allow for problem in caught.value.problems} == {None}
    # A local variable of that name is another thing.
    local = fixed_form("SUBROUTINE OWN(TAB)", "DOUBLE PRECISION TAB", "TAB = 1.0D0", "END")
    run(_deck(tmp_path, **data, subroutines=local, initial=fixed_form("CALL OWN(XLOC)")))


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({"initial": "TST = 2.0D0"}, True),
        ({"initial": "TAB(1) = 2.0D0"}, True),
        ({"variables1": "TST = 2.0D0"}, True),
        ({"variables2": "TST = 2.0D0"}, False),  # The only solution has started.
        ({"variables2": "TAB(1) = 2.0D0"}, False),
        ({"subroutines": ("SUBROUTINE UNUSED", "TST = 2.0D0", "END")}, False),
        ({"initial": "TSINK = 5.0D0"}, False),
    ],
)
def test_an_initial_temperature_cannot_lose_a_change_of_its_formula(
    tmp_path: Path, change: dict[str, str | tuple[str, ...]], refused: bool
) -> None:
    """It is computed once, as the deck is read; a boundary's follows its constants."""
    blocks = {
        name: fixed_form(*((lines,) if isinstance(lines, str) else lines))
        for name, lines in change.items()
    }
    deck = _deck(
        tmp_path,
        execution=fixed_form("TIMEND = 60.0D0", "DTIMEI = 60.0D0", "CALL SLCRNC"),
        nodes=(
            "D1 = 'HOT', T = TST, C = 100.0;\nD2 = 'TOO', T = TAB(1), C = 100.0;\n"
            "B9 = 'SINK', T = TSINK;"
        ),
        arrays="$REAL\nTAB(2) = 20.0, 1.0;",
        control="RELXCA = 1.0D-9; NLOOP = 500;\n$REAL\nTST = 20.0; TSINK = 0.0;",
        **blocks,
    )
    if refused:
        with pytest.raises(DeckNotSupportedError, match="initial temperatures computed from it"):
            run(deck)
        return
    sink = 5.0 if "initial" in change else 0.0
    start = run(deck).solutions["transient"].T.values[0] - TABS
    assert start == pytest.approx([20.0, 20.0, sink])


@pytest.mark.parametrize(
    "call",
    [
        "FLUXL(1, 1, 3, 3)",
        "FLUXL(1, 2, 3, 3)",  # The inactive node adds nothing.
        "FLUXL(D1, D1, D6, D6)",
        "FLUXT(1, 1, INTNOD(CURRENT, 6), INTNOD(CURRENT, 6))",
    ],
)
def test_flows_between_bands_count_the_inactive_nodes(tmp_path: Path, call: str) -> None:
    """The 5 W of node 1 go to node 6, the third with the inactive one between them."""
    result = run(
        _deck(
            tmp_path,
            nodes=(
                "D1 = 'HOT', T = 20.0, C = 1.0, QI = 5.0;\nX5 = 'OFF', T = 0.0;\n"
                "D6 = 'NEXT', T = 20.0, C = 1.0;\nD7 = 'SEEN', T = 0.0, C = 1.0;\n"
                "B9 = 'SINK', T = 0.0;"
            ),
            conductors="GL(1, 6) = 1.0;\nGL(6, 9) = 1.0;\nGL(7, 9) = 1.0;\nGL(5, 1) = 4.0;",
            variables1=fixed_form(f"QI7 = {call}"),
        )
    )
    assert result.solutions["steady"].T.values[0] - TABS == pytest.approx([10.0, 5.0, -5.0, 0.0])


def test_without_outint_the_outputs_are_the_start_and_the_end(tmp_path: Path) -> None:
    execution = fixed_form("TIMEND = 600.0D0", "DTIMEI = 60.0D0", "CALL SLCRNC")
    result = run(_deck(tmp_path, execution=execution))
    assert list(result.solutions["transient"].T.times) == [0.0, 600.0]


@pytest.mark.parametrize(
    "blocks",
    [
        {"subroutines": fixed_form("SUBROUTINE UNUSED", "METHOD = 1", "CALL SLCRNC", "END")},
        {"variables2": fixed_form("IF (LOOPCT .LT. 0) THEN", "CALL SLCRNC", "END IF")},
        {"execution": fixed_form("CALL SOLVFM", "IF (LOOPCT .GE. 0) RETURN", "CALL SLCRNC")},
    ],
    ids=["never-called", "condition", "after-return"],
)
def test_a_transient_that_is_not_reached_needs_no_times(
    tmp_path: Path, blocks: dict[str, str]
) -> None:
    result = run(_deck(tmp_path, **blocks))
    assert result.solutions["steady"].T.values[0, 0] - TABS == pytest.approx(10.0)


def test_a_transient_reached_through_a_condition_still_says_what_it_needs(tmp_path: Path) -> None:
    execution = fixed_form("IF (LOOPCT .EQ. 0) CALL SLCRNC")
    with pytest.raises(OpsRuntimeError, match="needs the control constant TIMEND"):
        run(_deck(tmp_path, execution=execution))


@pytest.mark.parametrize(
    "declared",
    [
        ("DOUBLE PRECISION KW", "DIMENSION KW(3)"),
        ("DIMENSION KW(3)", "DOUBLE PRECISION KW"),
    ],
)
def test_a_type_and_a_dimension_declare_one_array(
    tmp_path: Path, declared: tuple[str, str]
) -> None:
    lines = (*declared, "KW(2) = 2.5D0", "QI1 = KW(2)")
    result = run(_deck(tmp_path, variables1=fixed_form(*lines)))
    assert result.solutions["steady"].T.values[0, 0] - TABS == pytest.approx(5.0)
    again = fixed_form(*declared, declared[0], *lines[2:])
    with pytest.raises(DeckNotSupportedError, match="KW is declared twice"):
        run(_deck(tmp_path, variables1=again))


def test_one_subscript_counts_the_elements_of_a_table(tmp_path: Path) -> None:
    """The first subscript of TAB runs first: its fifth element is TAB(1, 3)."""
    result = run(
        _deck(
            tmp_path,
            arrays="$REAL\nTAB(2, 3) = 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;",
            variables1=fixed_form("TAB(5) = 9.0D0", "QI1 = TAB(1, 3) + TAB(2)"),
        )
    )
    assert result.solutions["steady"].T.values[0, 0] - TABS == pytest.approx(2.0 * (9.0 + 2.0))
    with pytest.raises(DeckNotSupportedError, match="TAB"):
        run(
            _deck(
                tmp_path,
                arrays="$REAL\nTAB(2, 2) = 1.0, 2.0, 3.0, 4.0;",
                variables1=fixed_form("QI1 = TAB(5)"),
            )
        )


def test_an_earlier_result_open_in_another_program_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deck = _deck(tmp_path)
    run(deck, tmp_path / "out")

    def locked(path: Path) -> None:
        raise PermissionError(13, "in use", str(path))

    monkeypatch.setattr(type(deck), "unlink", locked)
    with pytest.raises(PermissionError, match="of an earlier run, cannot be replaced"):
        run(deck, tmp_path / "out")


def test_an_inactive_node_has_its_place_among_the_others(tmp_path: Path) -> None:
    """QI1(1) is that of the node after node 1, the inactive one."""
    data = {
        "nodes": (
            "D1 = 'HOT', T = 20.0, C = 100.0, QI = 5.0;\nX5 = 'OFF', T = 0.0;\n"
            "D6 = 'NEXT', T = 20.0, C = 1.0;\nB9 = 'SINK', T = 0.0;"
        ),
        "conductors": "GL(1, 9) = 0.5;\nGL(6, 9) = 0.5;",
    }
    result = run(_deck(tmp_path, **data, variables1=fixed_form("QI1(2) = 3.0D0")))
    assert result.solutions["steady"].T.values[0] - TABS == pytest.approx([10.0, 6.0, 0.0])
    with pytest.raises(DeckNotSupportedError, match="QI5: the node is inactive"):
        run(_deck(tmp_path, **data, variables1=fixed_form("QI1(1) = 3.0D0")))


def test_a_specification_takes_its_block_with_it(tmp_path: Path) -> None:
    deck = _deck(tmp_path, variables1=fixed_form("SAVE X", "QI1 = 10.0D0"))
    with pytest.raises(DeckNotSupportedError, match="leaves out its whole block"):
        run(deck)
    result = run(deck, allow="SAVE")
    assert result.solutions["steady"].T.values[0, 0] - TABS == pytest.approx(10.0)


# -- how a run ends ----------------------------------------------------------------


def test_a_stop_ends_the_run_and_keeps_what_it_solved(tmp_path: Path) -> None:
    execution = "\n".join([STEADY_CALL, fixed_form("STOP"), TRANSIENT_CALL])
    result = run(_deck(tmp_path, execution))
    assert list(result.solutions) == ["steady"]
    assert "DECK_STOP" in result.diagnostics.codes()


def test_what_was_solved_before_an_error_is_saved(tmp_path: Path) -> None:
    variables2 = fixed_form("N = 0", "IF (TIMEN .GT. 400.0D0) N = 8", "QI1(N) = 5.0D0")
    deck = _deck(tmp_path, TRANSIENT_CALL, variables2=variables2)
    with pytest.raises(OpsRuntimeError, match="past the model") as caught:
        run(deck)
    assert any("deck_pycanha" in note for note in caught.value.__notes__)
    _, rows = _table(tmp_path / "deck_pycanha" / "deck_transient_T.csv")
    assert rows[:, 0].tolist() == [0.0, 300.0]
    report = tmp_path / "deck_pycanha" / "deck_diagnostics.txt"
    assert "DECK_RUN_FAILED" in report.read_text(encoding="utf-8")


def test_an_unsupported_statement_seen_only_when_it_runs_says_how_to_go_on(tmp_path: Path) -> None:
    """METHOD = 3 comes from an expression, which is not worked out before the run."""
    execution = "\n".join([STEADY_CALL, fixed_form("METHOD = 1 + 2"), TRANSIENT_CALL])
    deck = _deck(tmp_path, execution)
    with pytest.raises(OpsUnsupportedError) as caught:
        run(deck)
    assert any(f"allow=({caught.value.construct!r},)" in note for note in caught.value.__notes__)
    result = run(deck, allow=(caught.value.construct,))
    assert list(result.solutions) == ["steady"]


def test_a_transient_that_stops_half_way_is_not_left_out(tmp_path: Path) -> None:
    """Skipping SLCRNC then would pass half a solution for a whole one."""
    boundary = "IF (TIMEN .GT. 200.0D0 .AND. LOOPCT .EQ. 1) CALL STATST('N1', 'B')"
    deck = _deck(tmp_path, TRANSIENT_CALL, variables1=fixed_form(boundary))
    with pytest.raises(OpsUnsupportedError, match="cannot change its network") as caught:
        run(deck, allow=("node status changed during the iterations of a time step",))
    assert not any("allow=" in note for note in caught.value.__notes__)


def test_a_solution_that_did_not_converge_is_reported(tmp_path: Path) -> None:
    conductors = "GL(1, 9) = 0.5;\nGR(1, 9) = 5.0;"
    control = "RELXCA = 1.0D-12; NLOOP = 1; STEFAN = 5.670374419D-8;"
    deck = _deck(
        tmp_path,
        "\n".join([STEADY_CALL, TRANSIENT_CALL]),
        conductors=conductors,
        control=control,
        initial=fixed_form("T1 = 300.0D0"),
    )
    result = run(deck)
    said = [d.message for d in result.diagnostics if d.code == "OPS_NOT_CONVERGED"]
    assert len(said) == 2
    assert said[0].startswith("SOLVFM")
    assert said[1].startswith("SLCRNC had not converged in 10 of its 10 time steps")


def test_a_deck_that_solves_nothing_says_so(tmp_path: Path) -> None:
    result = run(_deck(tmp_path, ""))
    assert result.solutions == {}
    assert result.csv_files == ()
    assert "DECK_NOTHING_SOLVED" in result.diagnostics.codes()


def test_a_run_restarts_from_the_temperatures_saved_by_another(tmp_path: Path) -> None:
    """``FETCHT`` finds beside the deck the file another run left there."""
    save = _deck(tmp_path, "\n".join([STEADY_CALL, fixed_form("CALL SAVET(CURRENT)")]))
    first = run(save)
    (saved,) = [p for p in first.directory.iterdir() if not p.name.startswith("deck")]
    saved.rename(tmp_path / saved.name)
    restart = "\n".join([fixed_form("CALL FETCHT(CURRENT)"), TRANSIENT_CALL])
    result = run(_deck(tmp_path, restart), tmp_path / "restart")
    temperatures = result.solutions["transient"].T.values[:, 0]
    assert temperatures - TABS == pytest.approx(10.0)  # it starts in balance
