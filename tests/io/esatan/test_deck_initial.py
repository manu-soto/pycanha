"""A straight-line ``$INITIAL`` block of a ``.d`` file, applied on request."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

STEADY = Path(__file__).parents[2] / "data" / "esatan" / "DISC" / "DISCTR_STEADY.d"

_MODEL = (
    "$CONSTANTS\n$REAL\nQBASE = 3.0;\nKBASE = 0.2;\nK1 = 4.0;\n$INTEGER\nNI = 5;\n"
    "$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = QBASE * 2.0;\n"
    "D2 = 'b', T = 20.0, C = 1.0, QI = 2.0;\nD3 = 'c', T = 0.0, C = 1.0, QI = NI / 2 * 1.0;\n"
    "B9 = 'sink', T = -100.0;\nX5 = 'off', T = 0.0;\n"
    "$ALIAS\nprobe = D2;\n"
    "$CONDUCTORS\nGL(1, 2) = KBASE * 1.5;\nGL(2, 9) = 0.4;\n"
    "GL(1, 3) = 0.5;\nGL(3, 1) = 0.3;\nGL(3, 9) = 0.5;\nGL(9, 3) = 0.6;\n"
)


def _read(
    tmp_path: Path, initial: str, *, apply: bool = True
) -> tuple[pc.ThermalModel, ESATANReader, set[str]]:
    deck = tmp_path / "initial.d"
    deck.write_text(f"$MODEL INIT\n{_MODEL}$INITIAL\n{initial}$ENDMODEL INIT\n", encoding="utf-8")
    tm = pc.ThermalModel("init")
    reader = ESATANReader(tm)
    return tm, reader, reader.parse_analysis_file(deck, apply_initial=apply).codes()


def _gl(tm: pc.ThermalModel, n1: int, n2: int) -> float:
    return float(tm.tmm.conductive_couplings.get_coupling_value(n1, n2))


def test_not_applied_by_default(tmp_path: Path) -> None:
    tm, _, codes = _read(tmp_path, "      QI2 = 4.0\n", apply=False)
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(2.0)
    assert "DECK_OPERATIONS_NOT_APPLIED" in codes
    assert "DECK_INITIAL_APPLIED" not in codes


def test_an_expression_of_the_data_blocks_wins_over_an_assignment(tmp_path: Path) -> None:
    # What ESATAN-TMS does: the expressions are evaluated again before the
    # solution; a literal takes the assignment.
    tm, _, codes = _read(
        tmp_path,
        "      QI1 = 25.0D0\n      QI2 = 4.0D0\n      GL(1, 2) = 0.9D0\n      GL(2, 9) = 0.7D0\n",
    )
    nodes = tm.tmm.nodes
    assert nodes.get_qi(1) == pytest.approx(6.0)
    assert nodes.get_qi(2) == pytest.approx(4.0)
    assert _gl(tm, 1, 2) == pytest.approx(0.3)
    assert _gl(tm, 2, 9) == pytest.approx(0.7)
    assert {"DECK_INITIAL_APPLIED", "DECK_INITIAL_OVERWRITTEN"} <= codes


def test_parallel_conductors_are_set_one_by_one(tmp_path: Path) -> None:
    # ESATAN-TMS: GL(1, 3) sets the first conductor of the pair, GL(3, 9, 2) the second.
    tm, _, _ = _read(tmp_path, "      GL(1, 3) = 0.85D0\n      GL(3, 9, 2) = 0.85D0\n")
    assert _gl(tm, 1, 3) == pytest.approx(1.15)
    assert _gl(tm, 3, 9) == pytest.approx(1.35)


@pytest.mark.parametrize(
    ("apply", "parts"),
    [
        (False, {("GL", 1, 3): [0.5, 0.3], ("GL", 3, 9): [0.5, 0.6]}),
        (True, {("GL", 1, 3): [0.85, 0.3], ("GL", 3, 9): [0.5, 0.85]}),
    ],
)
def test_the_conductors_of_each_parallel_pair_are_kept(
    tmp_path: Path, apply: bool, parts: dict[tuple[str, int, int], list[float]]
) -> None:
    # For the operations blocks, which address each by its sequence number.
    _, reader, _ = _read(
        tmp_path, "      GL(1, 3) = 0.85D0\n      GL(3, 9, 2) = 0.85D0\n", apply=apply
    )
    assert reader.conductor_parts == parts


def test_reads_see_earlier_statements_and_the_model(tmp_path: Path) -> None:
    tm, _, codes = _read(
        tmp_path,
        "      T3 = T1 + 1.0D0\n      QI2 = K1 * 2\n      K1 = 6.0D0\n      QI2 = QI2 + K1\n"
        "      GL(2, 9) = GL(1, 3) * 2\n",
    )
    nodes = tm.tmm.nodes
    # Read and written in the model's unit, stored in kelvin.
    assert nodes.get_T(3) == pytest.approx(294.15)
    assert nodes.get_qi(2) == pytest.approx(14.0)
    assert tm.parameters.get_parameter("K1") == pytest.approx(6.0)
    # The first of the parallel pair, not their sum.
    assert _gl(tm, 2, 9) == pytest.approx(1.0)
    assert "DECK_INITIAL_NOT_APPLIED" not in codes


def test_a_changed_constant_reaches_the_formulas(tmp_path: Path) -> None:
    tm, _, _ = _read(tmp_path, "      QBASE = 5.0D0\n")
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(10.0)


DERIVED = (
    "$CONSTANTS\n$REAL\nQA = 3.0;\nQB = QA * 2.0;\nQC = QB + 1.0;\nQD = 4.0;\n"
    "$INTEGER\nNA = 7;\nNB = NA / 2;\n"
    "$NODES\nD1 = 'a', T = 0.0, C = 1.0, QI = QB;\nD2 = 'b', T = 0.0, C = 1.0, QI = QC * 2.0;\n"
    "B9 = 'sink', T = 0.0;\n$CONDUCTORS\nGL(1, 9) = 0.5;\nGL(2, 9) = QD;\n"
)


def test_a_changed_constant_reaches_the_constants_computed_from_it(tmp_path: Path) -> None:
    tm, reader, codes = _read_deck(tmp_path, f"{DERIVED}$INITIAL\n      QA = 5.0D0\n")
    assert "DECK_INITIAL_APPLIED" in codes
    assert [tm.tmm.parameters.get_parameter(name) for name in ("QB", "QC")] == [10.0, 11.0]
    assert [tm.tmm.nodes.get_qi(1), tm.tmm.nodes.get_qi(2)] == [10.0, 22.0]
    assert reader.derived_constants == {"QB": {"QA"}, "QC": {"QB"}, "NB": {"NA"}}
    assert reader.computed_from("qa") == ["QB", "QC"]
    assert reader.computed_from("NA") == ["NB"]
    assert reader.computed_from("QD") == []


def test_the_expression_of_a_constant_wins_over_an_assignment(tmp_path: Path) -> None:
    initial = "      QA = 5.0D0\n      QB = 100.0D0\n"
    tm, _, codes = _read_deck(tmp_path, f"{DERIVED}$INITIAL\n{initial}")
    assert "DECK_INITIAL_OVERWRITTEN" in codes
    assert [tm.tmm.nodes.get_qi(1), tm.tmm.nodes.get_qi(2)] == [10.0, 22.0]


def test_a_constant_computed_again_keeps_its_type(tmp_path: Path) -> None:
    tm, reader, _ = _read_deck(tmp_path, f"{DERIVED}$INITIAL\n      NA = 11\n")
    found = tm.tmm.parameters.get_parameter("NB")
    assert (found, type(found)) == (5, int)
    # One changed after the reading is not followed, and can be asked for.
    tm.tmm.parameters.set_parameter("QA", 1.0)
    assert tm.tmm.parameters.get_parameter("QB") == pytest.approx(6.0)
    assert reader.constant_by_expression("QB") == pytest.approx(2.0)


def test_a_constant_that_can_no_longer_be_computed_is_reported(tmp_path: Path) -> None:
    body = DERIVED.replace("QA * 2.0", "12.0 / (QA - 1.0)")
    tm, _, codes = _read_deck(tmp_path, f"{body}$INITIAL\n      QA = 1.0D0\n")
    assert "DECK_CONSTANT_NOT_COMPUTED" in codes
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(6.0)


def test_an_integer_folded_through_another_is_not_changed(tmp_path: Path) -> None:
    body = DERIVED.replace("QI = QB", "QI = NB / 2 * QA")
    tm, _, codes = _read_deck(tmp_path, f"{body}$INITIAL\n      NA = 11\n")
    assert "DECK_INITIAL_NOT_APPLIED" in codes
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(3.0)


def test_single_precision_literals(tmp_path: Path) -> None:
    tm, _, _ = _read(tmp_path, "      QI2 = 0.1\n      T3 = 0.1D0\n")
    assert tm.tmm.nodes.get_qi(2) == float(np.float32(0.1))
    assert tm.tmm.nodes.get_T(3) == pytest.approx(273.25)


def test_aliases_inactive_nodes_designators_status_and_genmor(tmp_path: Path) -> None:
    tm, reader, codes = _read(
        tmp_path,
        "      CALL GENMOR\n      T:probe = 30.0D0\n      T5 = 10.0D0\n"
        "      T1 = 300.0D0[K]\n      CALL STATST('N3', 'B')\n",
    )
    nodes = tm.tmm.nodes
    assert nodes.get_T(2) == pytest.approx(303.15)
    assert pytest.approx(283.15) == reader.inactive_nodes[5].T
    assert nodes.get_T(1) == pytest.approx(300.0)
    assert nodes.get_type(3) == pc.NodeType.BOUNDARY
    assert "DECK_INITIAL_NOT_APPLIED" not in codes


@pytest.mark.parametrize(
    "statement",
    [
        "      IF (T1 .GT. 0.0) QI2 = 1.0\n",
        "      CALL SOLVFM\n",
        "      TABS = 0.0\n",
        # Folded into the expression of QI3 when the file was read.
        "      NI = 7\n",
        "      QI8 = 1.0\n",
        "   10 QI2 = 1.0\n",
    ],
)
def test_a_block_that_cannot_be_applied_is_left_whole(tmp_path: Path, statement: str) -> None:
    tm, _, codes = _read(tmp_path, "      QI2 = 9.0D0\n" + statement)
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(2.0)
    assert "DECK_INITIAL_NOT_APPLIED" in codes
    assert "DECK_OPERATIONS_NOT_APPLIED" in codes


def _read_deck(tmp_path: Path, body: str) -> tuple[pc.ThermalModel, ESATANReader, set[str]]:
    deck = tmp_path / "other.d"
    deck.write_text(f"$MODEL OTHER, ACDFILE\n{body}$ENDMODEL OTHER\n", encoding="utf-8")
    tm = pc.ThermalModel("other")
    reader = ESATANReader(tm)
    return tm, reader, reader.parse_analysis_file(deck, apply_initial=True).codes()


def _acd(folder: Path, gr: float) -> None:
    """An analysis case definition file with one GR(10, 20) and no flux."""
    pair = np.dtype(
        [
            ("relativeSubmodelPathI", "S1"),
            ("nodeNumberI", "<i4"),
            ("relativeSubmodelPathJ", "S1"),
            ("nodeNumberJ", "<i4"),
        ]
    )
    with h5py.File(folder / "OTHER.acd", "w") as handle:
        handle.attrs["versionNumber"] = np.int32(2)
        handle.create_group("Mission").attrs["numberOfTimes"] = np.int32(0)
        model = handle.create_group("ModelData")
        model.create_dataset("ThermalNodeList", data=np.array([10, 20], dtype=np.int32))
        conductors = model.create_group("Static").create_group("RadiativeConductors")
        conductors.create_dataset("NodePairs", data=np.array([(b"", 10, b"", 20)], dtype=pair))
        conductors.create_dataset("Values", data=np.array([gr]))


def test_an_expression_folded_at_reading_still_wins(tmp_path: Path) -> None:
    # Compiled expressions, evaluated again before the solution in ESATAN-TMS,
    # although the reader folds them into numbers.
    tm, _, codes = _read_deck(
        tmp_path,
        "$CONSTANTS\n$INTEGER\nNI = 5;\n$ARRAYS\n$REAL\nRARR(2) = 1.0, 5.0;\n"
        "$INTEGER\nIDX(2) = 3, 4;\n"
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = NI / 2 * 1.0;\n"
        "D2 = 'b', T = 20.0, C = 1.0, QI = RARR(2) / 2;\nB9 = 'sink', T = -100.0;\n"
        "$CONDUCTORS\nGL(1, 9) = IDX(2) / 2 * 1.0;\n"
        "$INITIAL\n      QI1 = 25.0D0\n      QI2 = 26.0D0\n      GL(1, 9) = 0.9D0\n",
    )
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(2.0)
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(2.5)
    assert _gl(tm, 1, 9) == pytest.approx(2.0)
    assert "DECK_INITIAL_OVERWRITTEN" in codes


def test_the_acd_conductor_of_a_pair_is_the_first(tmp_path: Path) -> None:
    # ESATAN-TMS numbers the file's GR(10, 20) 1 and the deck's 2.
    _acd(tmp_path, 0.25)
    tm, _, codes = _read_deck(
        tmp_path,
        "$NODES\nD10 = 'a', T = 20.0, C = 1.0, QI = 0.0;\nB20 = 'b', T = -100.0;\n"
        "$CONDUCTORS\nGR(10, 20) = 0.5;\n"
        "$INITIAL\n      QI10 = GR(10, 20)\n      GR(10, 20) = 0.0D0\n",
    )
    assert tm.tmm.nodes.get_qi(10) == pytest.approx(0.25)
    assert tm.tmm.radiative_couplings.get_coupling_value(10, 20) == pytest.approx(0.5)
    assert "DECK_INITIAL_NOT_APPLIED" not in codes


def test_locals_and_stefan_in_initial(tmp_path: Path) -> None:
    tm, reader, codes = _read_deck(
        tmp_path,
        "$LOCALS\n$REAL\nQLOC = 7.0;\n"
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = 0.0;\n"
        "D2 = 'b', T = 20.0, C = 1.0, QI = STEFAN * 1.0E8;\nB9 = 'sink', T = -100.0;\n"
        "$CONDUCTORS\nGR(1, 9) = 0.5;\n"
        "$INITIAL\n      QI1 = QLOC\n      STEFAN = 5.670374419D-8\n",
    )
    assert tm.tmm.nodes.get_qi(1) == pytest.approx(7.0)
    # The formula that reads STEFAN sees the value $INITIAL sets.
    assert tm.tmm.nodes.get_qi(2) == pytest.approx(5.670374419)
    assert reader.solver_settings.stefan_scale() == pytest.approx(1.0)
    assert "DECK_STEFAN" not in codes


def test_disc_solves_to_its_tmd_temperatures() -> None:
    """The DISC deck read and solved steady gives the temperatures of its .TMD file.

    Its heat loads are set in $INITIAL; the deck sets STEFAN to pycanha's
    constant (in $EXECUTION, which the reader does not run, so it is set here
    as the run had it) and RELXCA to 1e-10. A unit or Stefan-Boltzmann error
    shows at 1e-2 K and more; 1e-5 K leaves room for the solvers' own
    convergence on any platform (about 3e-7 K here).
    """
    tm = pc.ThermalModel("disc-steady-solve")
    ESATANReader(tm).parse_analysis_file(STEADY, apply_initial=True)
    tm.tmm.stefan_boltzmann = 5.670374419184429e-8
    reference = pc.ThermalModel.from_esatan_tmd(str(STEADY.with_suffix(".TMD")), name="ref")

    solver = tm.solvers.steady.steady_state
    solver.max_iterations = 1000
    solver.tolerance = 1e-12
    solver.initialize()
    solver.solve()

    nodes, ref_nodes = tm.tmm.nodes, reference.tmm.nodes
    numbers = [
        number
        for i in range(ref_nodes.num_nodes)
        if (number := ref_nodes.get_node_num_from_idx(i)) is not None
    ]
    difference = max(abs(nodes.get_T(n) - ref_nodes.get_T(n)) for n in numbers)
    assert difference < 1e-5
