"""Control constants of a ``.d`` file: solver settings, STEFAN, what is not applied."""

from __future__ import annotations

from pathlib import Path

import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha.io.esatan import control
from pycanha.io.esatan_reader import ESATANReader

STEADY = Path(__file__).parents[2] / "data" / "esatan" / "DISC" / "DISCTR_STEADY.d"
_NODES = "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nB2 = 'b', T = -100.0;\n"


def _read(tmp_path: Path, body: str) -> tuple[ESATANReader, set[str]]:
    deck = tmp_path / "control.d"
    deck.write_text(f"$MODEL CTL\n{body}$ENDMODEL CTL\n", encoding="utf-8")
    reader = ESATANReader(pc.ThermalModel("ctl"))
    return reader, reader.parse_analysis_file(deck).codes()


def test_settings_from_the_control_constants(tmp_path: Path) -> None:
    reader, codes = _read(
        tmp_path,
        "$CONSTANTS\n$CONTROL\nRELXCA = 1.0E-4;\nNLOOP = 250;\nTIMEND = 3600.0;\n"
        "DTIMEI = 10.0;\nOUTINT = 60.0;\nTIMEO = 0.0;\nSTEFAN = 5.67E-8;\n" + _NODES,
    )
    settings = reader.solver_settings
    assert settings.convergence == pytest.approx(1.0e-4)
    assert settings.max_iterations == 250
    assert (settings.start_time, settings.end_time) == (0.0, 3600.0)
    assert (settings.time_step, settings.output_interval) == (10.0, 60.0)
    assert settings.stefan == pytest.approx(5.67e-8)
    assert settings.tabs == pytest.approx(273.15)
    assert not settings.others
    assert reader.control_constants["NLOOP"] == pytest.approx(250)
    assert codes == {"DECK_SOLVER_SETTINGS"}


def test_an_unset_stefan_is_esatan_tms_default(tmp_path: Path) -> None:
    reader, codes = _read(tmp_path, _NODES + "$CONDUCTORS\nGR(1, 2) = 0.5;\n")
    settings = reader.solver_settings
    assert settings.stefan == pytest.approx(5.6686e-8)
    assert settings.stefan_scale() == pytest.approx(5.6686e-8 / 5.670374419e-8)
    assert codes == {"DECK_STEFAN"}
    # The network exchanges with it: sigma * GR * (T1^4 - T2^4).
    tmm = reader._tmm
    assert tmm.stefan_boltzmann == pytest.approx(5.6686e-8, rel=1e-15)
    t1, t2 = 20.0 + 273.15, -100.0 + 273.15
    expected = 5.6686e-8 * 0.5 * (t1**4 - t2**4)
    assert abs(tmm.flow_radiative(1, 2)) == pytest.approx(expected, rel=1e-12)


def test_the_files_stefan_is_the_networks(tmp_path: Path) -> None:
    reader, codes = _read(
        tmp_path,
        "$CONSTANTS\n$CONTROL\nSTEFAN = 5.0E-8;\n" + _NODES + "$CONDUCTORS\nGR(1, 2) = 0.5;\n",
    )
    assert reader._tmm.stefan_boltzmann == pytest.approx(5.0e-8, rel=1e-15)
    assert "DECK_STEFAN" in codes


def test_a_stefan_that_is_no_constant_is_refused(tmp_path: Path) -> None:
    reader = ESATANReader(pc.ThermalModel("ctl"))
    deck = tmp_path / "control.d"
    deck.write_text(
        "$MODEL CTL\n$CONSTANTS\n$CONTROL\nSTEFAN = -1.0;\n" + _NODES + "$ENDMODEL CTL\n",
        encoding="utf-8",
    )
    diagnostics = reader.parse_analysis_file(deck)
    assert [d.severity for d in diagnostics if d.code == "DECK_STEFAN"] == ["error"]
    assert reader._tmm.stefan_boltzmann == pytest.approx(control.PYCANHA_STEFAN, rel=1e-15)


def test_pycanha_stefan_draws_no_warning(tmp_path: Path) -> None:
    reader, codes = _read(
        tmp_path,
        "$CONSTANTS\n$CONTROL\nSTEFAN = 5.670374419E-8;\n"
        + _NODES
        + "$CONDUCTORS\nGR(1, 2) = 0.5;\n",
    )
    assert reader.solver_settings.stefan_scale() == pytest.approx(1.0)
    assert codes == {"DECK_SOLVER_SETTINGS"}


def test_what_has_no_counterpart_is_stored_and_reported(tmp_path: Path) -> None:
    reader, codes = _read(
        tmp_path,
        "$CONSTANTS\n$CONTROL\nDTMIN = 0.01;\nDTPMAX = 2;\nHEADER = 'RUN 1';\n" + _NODES,
    )
    assert reader.solver_settings.others == {"DTMIN": 0.01, "DTPMAX": 2.0, "HEADER": "'RUN 1'"}
    params = reader._tmm.parameters
    assert params.get_parameter("HEADER") == "RUN 1"
    assert params.get_parameter("DTMIN") == pytest.approx(0.01)
    assert codes == {"DECK_CONTROL_NOT_APPLIED"}


@pytest.mark.parametrize(
    ("body", "iterations", "recorded"),
    [
        ("", 2, False),  # the default METHOD
        ("$CONSTANTS\n$CONTROL\nMETHOD = 2;\n", 0, True),
        ("$CONSTANTS\n$CONTROL\nMETHOD = 1;\n", 2, True),
        ("$EXECUTION\n      METHOD = 2\n      CALL SLCRNC\n", 0, True),
        ("$EXECUTION\nC     METHOD = 2\n      CALL SLCRNC\n", 2, False),  # a comment line
    ],
)
def test_method_sets_the_formula_iterations(
    tmp_path: Path, body: str, iterations: int, recorded: bool
) -> None:
    deck = tmp_path / "method.d"
    deck.write_text(f"$MODEL M\n{_NODES}{body}$ENDMODEL M\n", encoding="utf-8")
    # By default the Crank-Nicolson keeps its own iteration: data refreshed
    # before every iteration; METHOD is on solver_settings, and reported.
    tm = pc.ThermalModel("method")
    reader = ESATANReader(tm)
    codes = reader.parse_analysis_file(deck).codes()
    solver = tm.solvers.transient.crank_nicolson
    # Left unset: the solver's default, a refresh before every iteration.
    assert solver.formula_iterations in (None, 0)
    assert solver.iteration_method != pcc.solvers.IterationMethod.ESATAN
    assert reader.solver_settings.formula_iterations == iterations
    assert ("DECK_FORMULA_ITERATIONS" in codes) == recorded
    # ESATAN-TMS's iteration, with METHOD's refresh.
    tm = pc.ThermalModel("method")
    reader = ESATANReader(tm, solver="esatan")
    codes = reader.parse_analysis_file(deck).codes()
    solver = tm.solvers.transient.crank_nicolson
    assert solver.iteration_method == pcc.solvers.IterationMethod.ESATAN
    assert solver.formula_iterations == iterations
    assert "DECK_FORMULA_ITERATIONS" in codes


def test_an_unknown_solver_is_refused() -> None:
    with pytest.raises(ValueError, match="solver"):
        ESATANReader(pc.ThermalModel("x"), solver="direct")  # type: ignore[arg-type]


def test_a_reused_reader_forgets_the_control_constants(tmp_path: Path) -> None:
    reader, _ = _read(tmp_path, "$CONSTANTS\n$CONTROL\nNLOOP = 9;\n" + _NODES)
    deck = tmp_path / "second.d"
    deck.write_text("$MODEL B\n" + _NODES + "$ENDMODEL B\n", encoding="utf-8")
    reader.parse_analysis_file(deck)
    assert reader.control_constants == {}
    assert reader.solver_settings.max_iterations is None


def test_settings_defaults() -> None:
    settings = control.SolverSettings.from_constants({})
    assert (settings.tabs, settings.stefan) == (control.TABS, control.STEFAN)
    assert settings.convergence is None


def test_a_stefan_of_an_operations_block_is_not_taken() -> None:
    # The DISC deck sets STEFAN in $EXECUTION, which the reader does not apply.
    reader = ESATANReader(pc.ThermalModel("disc"))
    diagnostics = reader.parse_analysis_file(STEADY)
    assert [d.severity for d in diagnostics if d.code == "DECK_STEFAN"] == ["warning"]
    assert reader.solver_settings.stefan == pytest.approx(5.6686e-8)
    assert reader._tmm.stefan_boltzmann == pytest.approx(5.6686e-8, rel=1e-15)
