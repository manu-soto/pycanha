"""``write_analysis_file``: a model written as a ``.d`` and read back is the same model.

What the reader alone cannot hold (the time, the functions of Fortran) is checked
with :func:`pycanha.io.esatan.run`, which solves the file as ESATAN-TMS does, against
the solvers of pycanha on the model that was written.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha.io import ESATANReader
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan import run, write_analysis_file
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.tmm import keys

DISC = Path(__file__).parents[2] / "data" / "esatan" / "DISC"
#: The parameters that a model has once a file is read into it.
BY_THE_READER = ("time", "STEFAN")
#: Relative: what the 273.15 between the units of a temperature takes from it.
LAST_FIGURE = 1e-14
INTERPOLATION = pcc.tmm.InterpolationMethod
EXTRAPOLATION = pcc.tmm.ExtrapolationMethod

STEADY = "      RELXCA = 1.0D-9\n      NLOOP = 20000\n      CALL SOLVFM"
END, STEP, OUTPUT = 6000.0, 10.0, 500.0
TRANSIENT = f"""\
      RELXCA = 1.0D-9
      NLOOP = 20000
      TIMEND = {END}
      DTIMEI = {STEP}
      OUTINT = {OUTPUT}
      CALL SLCRNC"""


# ------------------------------------------------------------------------ models


def chain(name: str = "chain") -> pc.ThermalModel:
    """Three diffusive nodes in a row and the space, with every kind of coupling."""
    model = pc.ThermalModel(name)
    tmm = model.tmm
    tmm.nodes.add_nodes(
        np.array([1, 2, 3]),
        T=np.array([293.15, 253.15, 287.123456789]),
        C=np.array([10.0, 20.0, 5.0]),
        qi=np.array([0.0, 1.5, 0.0]),
    )
    tmm.nodes.add_nodes(np.array([99]), pcc.NodeType.BOUNDARY, T=np.array([3.0]))
    tmm.add_conductive_coupling(1, 2, 0.5)
    tmm.add_conductive_coupling(2, 3, 0.05)
    tmm.add_radiative_coupling(1, 99, 0.01)
    tmm.add_radiative_coupling(3, 99, 0.002)
    return model


def with_panel() -> pc.ThermalModel:
    """:func:`chain` with a submodel that has nodes of the same numbers."""
    model = chain()
    tmm = model.tmm
    panel = tmm.add_submodel("panel")
    for number, temperature in ((1, 280.0), (2, 290.0)):
        tmm.add_node(number, submodel=panel)
        tmm.nodes.set_T(number, temperature, submodel=panel)
        tmm.nodes.set_C(number, 4.0, submodel=panel)
    tmm.add_conductive_coupling(1, 2, 0.3, submodel_1=panel, submodel_2=panel)
    tmm.add_conductive_coupling(3, 1, 0.2, submodel_1=keys.ROOT, submodel_2=panel)
    tmm.add_radiative_coupling(99, 2, 0.004, submodel_1=keys.ROOT, submodel_2=panel)
    return model


def add_formulas(model: pc.ThermalModel, formulas: dict[str, str]) -> None:
    for entity, expression in formulas.items():
        model.tmm.formulas.add_formula(entity, expression)
    model.tmm.formulas.apply_formulas()


def read(path: Path) -> tuple[pc.ThermalModel, ESATANReader]:
    model = pc.ThermalModel("read")
    reader = ESATANReader(model)
    reader.parse_analysis_file(path)
    model.tmm.formulas.apply_formulas()
    return model, reader


def values_of_formulas(model: pc.ThermalModel) -> dict[str, float]:
    return {
        formula.entity.string_representation(): formula.get_value()
        for formula in model.tmm.formulas.formulas
    }


# --------------------------------------------------------------------- solutions


def steady(model: pc.ThermalModel) -> dict[str, float]:
    solver = model.solvers.steady.steady_state
    solver.max_iterations, solver.tolerance = 500, 1e-10
    solver.initialize()
    solver.solve()
    assert solver.converged
    values = model.tmm.nodes.get_values(pcc.tmm.NodeAttribute.T)
    return dict(zip(_labels(model), np.asarray(values).tolist(), strict=True))


def transient(model: pc.ThermalModel) -> dict[str, np.ndarray]:
    solver = model.solvers.transient.crank_nicolson
    solver.max_iterations, solver.tolerance = 500, 1e-10
    solver.set_simulation_time(0.0, END, STEP, OUTPUT)
    solver.initialize()
    solver.solve()
    data = solver.output_model
    return dict(zip(keys.column_labels(data), data.T.values.T, strict=True))


def _labels(model: pc.ThermalModel) -> list[str]:
    return [keys.label(model.tmm, key) for key in keys.keys(model.tmm)]


def solved(path: Path, folder: Path) -> dict[str, np.ndarray]:
    """The temperatures that ``run`` gives of the only solution of the file."""
    (solution,) = run(path, folder).solutions.values()
    return dict(zip(keys.column_labels(solution), solution.T.values.T, strict=True))


def assert_same(first: dict[str, Any], second: dict[str, Any], tolerance: float = 1e-6) -> None:
    assert first.keys() == second.keys()
    for node, values in first.items():
        np.testing.assert_allclose(values, second[node], rtol=0, atol=tolerance, err_msg=node)


# --------------------------------------------------------------- the same model back


@pytest.mark.parametrize("units", ["C", "K"])
def test_a_network_comes_back_with_every_figure(tmp_path: Path, units: Any) -> None:
    model = chain()
    nodes = model.tmm.nodes
    for value, attribute in enumerate(["qs", "qa", "qe", "qi", "qr", "a", "fx", "fy", "fz"], 1):
        getattr(nodes, f"set_{attribute}")(1, value / 7)
    nodes.set_eps(2, 0.8)
    nodes.set_aph(3, 1.0 / 3.0)
    model.tmm.one_way_couplings.add_coupling(2, 1, 0.123)
    model.tmm.stefan_boltzmann = 5.6686e-8

    diagnostics = write_analysis_file(
        model, tmp_path / "chain.d", temperature_units=units, strict=True
    )
    back, _ = read(tmp_path / "chain.d")

    assert not len(diagnostics)
    assert pc.tmm.compare(model, back, rtol=LAST_FIGURE).identical


def test_temperatures_are_written_without_the_digits_of_the_subtraction(tmp_path: Path) -> None:
    write_analysis_file(chain(), tmp_path / "chain.d")

    text = (tmp_path / "chain.d").read_text()

    assert "D2, T = -20.0, C = 20.0, QI = 1.5;" in text
    assert "D3, T = 13.973456789, C = 5.0;" in text


def test_temperatures_come_back_to_the_last_figure(tmp_path: Path) -> None:
    temperatures = np.random.default_rng(1).uniform(2.7, 1500.0, 500)
    model = pc.ThermalModel("many")
    model.tmm.nodes.add_nodes(np.arange(1, 501), T=temperatures)

    write_analysis_file(model, tmp_path / "many.d")
    back, _ = read(tmp_path / "many.d")

    found = back.tmm.nodes.get_values(pcc.tmm.NodeAttribute.T)
    np.testing.assert_allclose(found, temperatures, rtol=0, atol=3e-13)


def test_submodels_come_back_as_submodels(tmp_path: Path) -> None:
    model = with_panel()

    write_analysis_file(model, tmp_path / "panel.d", strict=True)
    back, _ = read(tmp_path / "panel.d")

    assert pc.tmm.compare(model, back, rtol=LAST_FIGURE).identical
    assert _labels(back) == _labels(model)
    assert "panel:2" in _labels(back)


def test_nodes_keep_their_labels(tmp_path: Path) -> None:
    labels = {1: "the plate's side", 99: "SPACE", "panel:2": "a, b; $END # c"}

    write_analysis_file(with_panel(), tmp_path / "panel.d", labels=labels)
    _, reader = read(tmp_path / "panel.d")

    found = {node: label for node, label in reader.node_labels.items() if label}
    assert found == labels


def test_the_result_files_of_esatan_give_a_deck_with_the_same_network(tmp_path: Path) -> None:
    model = pc.ThermalModel.from_esatan_tmd(str(DISC / "DISCTR_STEADY.TMD"), name="disc")

    write_analysis_file(model, tmp_path / "disc.d", strict=True)
    back, _ = read(tmp_path / "disc.d")

    assert model.tmm.nodes.num_nodes > 10
    assert pc.tmm.compare(model, back).identical


@pytest.mark.parametrize("name", ["DISCTR_STEADY", "DISCTR_TRANSIENT"])
def test_a_deck_of_the_workbench_written_again_is_the_same_model(tmp_path: Path, name: str) -> None:
    model, reader = read(DISC / f"{name}.d")

    write_analysis_file(model, tmp_path / "again.d", labels=reader.node_labels)
    back, again = read(tmp_path / "again.d")

    assert pc.tmm.compare(model, back).identical
    assert values_of_formulas(back) == pytest.approx(values_of_formulas(model))
    active = {node: name for node, name in reader.node_labels.items() if name != "INACTIVE_NODE"}
    assert again.node_labels == active


# ------------------------------------------------------------- parameters and tables


def test_parameters_come_back_with_their_type(tmp_path: Path) -> None:
    model = chain()
    values = {"POWER": 1.0 / 3.0, "tiny": 1e-300, "COUNT": -7, "CASE": "it's hot"}
    for name, value in values.items():
        model.tmm.parameters.add_parameter(name, value)

    write_analysis_file(model, tmp_path / "chain.d", strict=True)
    back, _ = read(tmp_path / "chain.d")

    found = back.tmm.parameters.data
    assert {name: found[name] for name in values} == values
    assert type(found["COUNT"]) is int


def test_the_parameters_of_a_submodel_go_back_to_it(tmp_path: Path) -> None:
    model = with_panel()
    model.tmm.parameters.add_parameter("PANEL__QP", 0.7)
    model.tmm.add_temperature_variable("PANEL__KT", [200.0, 400.0], [1.0, 2.0])
    add_formulas(model, {"QI:panel:1": "PANEL__QP * PANEL__KT(T:panel:2)"})

    write_analysis_file(model, tmp_path / "panel.d", strict=True)
    back, _ = read(tmp_path / "panel.d")

    written = "D1, T = 6.85, C = 4.0, QI = QP * INTRP1(T2 + 273.15D0, KT, 1);"
    assert written in (tmp_path / "panel.d").read_text()
    assert back.tmm.parameters.data["PANEL__QP"] == 0.7
    assert values_of_formulas(back) == pytest.approx(values_of_formulas(model))


def test_a_parameter_named_as_a_control_constant_is_one(tmp_path: Path) -> None:
    model = chain()
    model.tmm.parameters.add_parameter("NLOOP", 500)
    model.tmm.parameters.add_parameter("RELXCA", 1e-3)

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")
    _, reader = read(tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_CONTROL"}
    assert reader.control_constants["NLOOP"] == 500
    assert reader.control_constants["RELXCA"] == pytest.approx(1e-3)


def test_a_name_that_esatan_refuses_is_changed_everywhere(tmp_path: Path) -> None:
    model = chain()
    parameters = model.tmm.parameters
    for name, value in (("k al", 2.0), ("SIN", 3.0), ("SIN_", 5.0), ("NLOOP", 7.0), ("1a", 11.0)):
        parameters.add_parameter(name, value)
    for name in ("L1", "D2"):  # The label of a node, and a node.
        parameters.add_parameter(name, 1.0)
    add_formulas(model, {"QI1": "SIN * SIN_ + NLOOP"})

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")
    back, _ = read(tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_RENAMED"}
    assert values_of_formulas(back) == {"QI1": 22.0}
    found = {
        name: value for name, value in back.tmm.parameters.data.items() if name not in BY_THE_READER
    }
    nodes = {"L1_": 1.0, "D2_": 1.0}
    assert found == {"k_al": 2.0, "SIN__": 3.0, "SIN_": 5.0, "NLOOP_": 7.0, "P_1a": 11.0, **nodes}


def test_names_are_no_longer_than_esatan_takes(tmp_path: Path) -> None:
    model = chain("the_name_of_the_model_is_a_long_one")
    names = [f"a_name_of_twenty_{end}" for end in ("two_1", "two_2", "tw")]
    for name, value in zip(names, (2.0, 3.0, 5.0), strict=True):
        model.tmm.parameters.add_parameter(name, value)
    table = "conductivity_of_the_panel"
    model.tmm.add_temperature_variable(table, [200.0, 400.0], [1.0, 3.0])
    ids = [model.tmm.add_submodel(f"the_panel_of_the_side_plus_{side}") for side in "xy"]
    for number, submodel in enumerate(ids, start=1):
        model.tmm.add_node(7, submodel=submodel)
        model.tmm.nodes.set_T(7, 280.0 + number, submodel=submodel)
        model.tmm.nodes.set_C(7, 1.0, submodel=submodel)
        ends = {"submodel_1": keys.ROOT, "submodel_2": submodel}
        model.tmm.add_conductive_coupling(number, 7, 0.1 * number, **ends)
    add_formulas(model, {"QI1": " * ".join(names), "QI2": f"{table}(T3)"})

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")
    back, _ = read(tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_RENAMED"}
    assert len(diagnostics) == 7
    text = (tmp_path / "chain.d").read_text()
    assert text.startswith("$MODEL the_name_of_the_model_is\n")
    panels = ["the_panel_of_the_side_pl", "the_panel_of_the_side_2"]
    assert [f"$MODEL {panel.upper()}\n" in text for panel in panels] == [True, True]
    found = set(back.tmm.parameters.data) - set(BY_THE_READER)
    assert found == {"a_name_of_twenty_t", "a_name_of_twenty_2", "a_name_of_twenty_3"}
    assert list(back.tmm.thermal_data.tables.table_names) == ["conductivity_of_th"]
    assert values_of_formulas(back) == pytest.approx(values_of_formulas(model))
    there, here = steady(back), steady(model)
    assert list(there.values()) == pytest.approx(list(here.values()), abs=1e-6)


def test_the_label_of_a_node_has_24_characters(tmp_path: Path) -> None:
    labels: dict[int | str, str] = {
        1: "the side of the box plus x",
        2: "the panel's side, plus y",
        3: "a" * 24,
    }

    diagnostics = write_analysis_file(chain(), tmp_path / "chain.d", labels=labels)
    _, reader = read(tmp_path / "chain.d")

    assert [one.code for one in diagnostics] == ["DECK_WRITE_LABEL"] * 2
    found = {node: label for node, label in reader.node_labels.items() if label}
    assert found == {1: "the side of the box plus", 2: "the panel's side, plus", 3: "a" * 24}


@pytest.mark.parametrize(("value", "is_written"), [("a" * 132, True), ("a" * 131 + "'", False)])
def test_the_text_of_a_constant_has_132_characters(
    tmp_path: Path, value: str, is_written: bool
) -> None:
    model = chain()
    model.tmm.parameters.add_parameter("title", value)

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")
    back, _ = read(tmp_path / "chain.d")

    assert back.tmm.parameters.data.get("title") == (value if is_written else None)
    assert diagnostics.codes() == (set() if is_written else {"DECK_WRITE_PARAMETER"})


@pytest.mark.parametrize("value", [True, np.array([[1.0, 2.0]]), 2**40, math.inf])
def test_a_parameter_without_a_type_of_constant_is_reported(tmp_path: Path, value: Any) -> None:
    model = chain()
    model.tmm.parameters.add_parameter("odd", value)

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_PARAMETER"}
    assert "odd" not in (tmp_path / "chain.d").read_text()


def test_the_tables_of_thermal_data_come_back(tmp_path: Path) -> None:
    model = chain()
    store = model.tmm.thermal_data.tables
    x, y = np.array([0.0, 1.0, 2.5]), np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    store.add_table("loads", pcc.tmm.LookupTableVec1D(x, y))

    write_analysis_file(model, tmp_path / "chain.d", strict=True)
    back, _ = read(tmp_path / "chain.d")

    found = back.tmm.thermal_data.tables.get_table("loads")
    np.testing.assert_array_equal(found.x, x)
    np.testing.assert_array_equal(found.y, y)


@pytest.mark.parametrize(
    "method", [INTERPOLATION.LINEAR, INTERPOLATION.NEAREST_LOWER, INTERPOLATION.NEAREST_UPPER]
)
def test_a_table_gives_the_same_values(tmp_path: Path, method: Any) -> None:
    model = chain()
    model.tmm.add_temperature_variable(
        "prop", [200.0, 250.0, 300.0, 400.0], [1.0, 3.0, 2.0, 7.0], method
    )
    add_formulas(model, {"QI1": "prop(T1)"})

    write_analysis_file(model, tmp_path / "chain.d", strict=True)
    back, _ = read(tmp_path / "chain.d")

    for temperature in (100.0, 200.0, 249.9, 250.0, 250.1, 299.0, 300.0, 301.0, 400.0, 500.0):
        for one in (model, back):
            one.tmm.nodes.set_T(1, temperature)
            one.tmm.formulas.apply_formulas()
        assert values_of_formulas(back) == pytest.approx(values_of_formulas(model))


@pytest.mark.parametrize("method", [INTERPOLATION.NEAREST_LOWER, INTERPOLATION.NEAREST_UPPER])
@pytest.mark.parametrize(
    "x", [[0.0, 1e-4, 1e6], [8e8, 8e8 + 20.0, 8e8 + 50.0], [1.0, math.nextafter(1.0, 2.0), 2.0]]
)
def test_a_step_does_not_reach_the_point_before_it(
    tmp_path: Path, method: Any, x: list[float]
) -> None:
    model = chain()
    model.tmm.add_temperature_variable("prop", x, [1.0, 5.0, 3.0], method)
    add_formulas(model, {"QI1": "prop(T1)"})

    write_analysis_file(model, tmp_path / "chain.d", strict=True)
    back, _ = read(tmp_path / "chain.d")

    for value in (*x, (x[0] + x[1]) / 2.0, (x[1] + x[2]) / 2.0):
        table = back.tmm.parameters.table("prop").lookup_table
        expected = model.tmm.parameters.table("prop").lookup_table
        assert table.evaluate(value) == pytest.approx(expected.evaluate(value))


def test_a_table_of_one_point_is_a_constant_one(tmp_path: Path) -> None:
    model = chain()
    model.tmm.add_temperature_variable("prop", [300.0], [4.0])
    add_formulas(model, {"QI1": "prop(T1)", "QI2": "prop(T1, T2)"})

    write_analysis_file(model, tmp_path / "chain.d", strict=True)
    back, _ = read(tmp_path / "chain.d")

    assert values_of_formulas(back) == {"QI1": 4.0, "QI2": 4.0}


def test_a_table_that_goes_on_beyond_its_data_is_reported(tmp_path: Path) -> None:
    model = chain()
    model.tmm.add_temperature_variable(
        "prop", [200.0, 300.0], [1.0, 2.0], INTERPOLATION.LINEAR, EXTRAPOLATION.LINEAR
    )
    add_formulas(model, {"QI1": "prop(T1)"})

    assert write_analysis_file(model, tmp_path / "chain.d").codes() == {"DECK_WRITE_EXTRAPOLATION"}


def test_a_table_that_nothing_calls_is_kept_as_an_array(tmp_path: Path) -> None:
    model = chain()
    model.tmm.add_temperature_variable("prop", [200.0, 300.0], [1.0, 2.0])

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")
    back, _ = read(tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_UNUSED_TABLE"}
    assert list(back.tmm.thermal_data.tables.table_names) == ["prop"]


# -------------------------------------------------------------------------- formulas

#: What a data block holds: the reader makes each one a formula of the model again.
FORMULAS = {
    "QI1": "K * 2 + 1",
    "QS1": "-K^2 * (K + 1)^-2 - (K - (K - 1)) - K / (K / 2) * n",
    "QR1": "2^-K - -3 / 4 * T1**2 / 1e5 + (-K)^2 + pi",
    "C1": "8 + prop(T1) / 100",
    "C2": "prop(T2, T1)",
    "QI2": "1.5 * GL(1,2) + C2 / 300 - QI3^0.5",
    "GL(1,2)": "0.4 * K * prop((T1 + T2) / 2) / 1000",
    "GR(1,99)": "0.01 * (1 + K / 10) * T1 / 300",
    "T99": "4 + K * (T1 - 273.15) / 100",
}


def with_formulas() -> pc.ThermalModel:
    model = chain()
    model.tmm.nodes.set_qi(3, 0.25)
    model.tmm.parameters.add_parameter("K", 2.0)
    model.tmm.parameters.add_parameter("n", 3.0)
    model.tmm.add_temperature_variable("prop", [200.0, 300.0, 400.0], [500.0, 900.0, 1000.0])
    add_formulas(model, FORMULAS)
    return model


@pytest.mark.parametrize("units", ["C", "K"])
def test_formulas_come_back_as_formulas(tmp_path: Path, units: Any) -> None:
    model = with_formulas()

    diagnostics = write_analysis_file(
        model, tmp_path / "chain.d", temperature_units=units, strict=True
    )
    back, _ = read(tmp_path / "chain.d")

    assert not len(diagnostics)
    for one in (model, back):
        one.tmm.nodes.set_T(1, 330.0)
        one.tmm.parameters.set_parameter("K", 3.5)
        one.tmm.parameters.set_parameter("n", 4.0)
        for _ in range(3):
            one.tmm.formulas.apply_formulas()
    found, expected = values_of_formulas(back), values_of_formulas(model)
    assert found.keys() == expected.keys() == FORMULAS.keys()
    assert found == pytest.approx(expected, rel=1e-12)
    assert pc.tmm.compare(model, back, rtol=1e-12).identical


@pytest.mark.parametrize("units", ["C", "K"])
@pytest.mark.parametrize("solve", [steady, transient])
def test_the_solutions_are_those_of_the_model(tmp_path: Path, units: Any, solve: Any) -> None:
    write_analysis_file(with_formulas(), tmp_path / "chain.d", temperature_units=units)

    back, _ = read(tmp_path / "chain.d")

    assert_same(solve(back), solve(with_formulas()))


@pytest.mark.parametrize("units", ["C", "K"])
def test_writing_what_was_read_gives_the_same_file(tmp_path: Path, units: Any) -> None:
    first, second = tmp_path / "first.d", tmp_path / "second.d"
    write_analysis_file(with_formulas(), first, name="A", temperature_units=units)
    write_analysis_file(read(first)[0], second, name="A", temperature_units=units)
    write_analysis_file(read(second)[0], first, name="A", temperature_units=units)

    assert "+ 273.15D0 - 273.15D0" not in first.read_text()
    assert first.read_text() == second.read_text()


def test_a_formula_reads_what_an_earlier_one_gives(tmp_path: Path) -> None:
    """The file evaluates the nodes in order, and then the conductors."""
    model = chain()
    model.tmm.parameters.add_parameter("K", 2.0)
    add_formulas(model, {"GL(1,2)": "K / 4", "QI2": "GL(1,2) * 6", "QI1": "QI2 + 1"})

    write_analysis_file(model, tmp_path / "chain.d", strict=True)
    back, _ = read(tmp_path / "chain.d")
    back.tmm.parameters.set_parameter("K", 8.0)
    back.tmm.formulas.apply_formulas()

    assert values_of_formulas(back) == {"QI1": 13.0, "QI2": 12.0, "GL(1,2)": 2.0}


def test_formulas_that_read_each_other_are_written(tmp_path: Path) -> None:
    formulas = {"QI2": "QI1 / 2 + 1", "QI1": "QI2 / 3", "C1": "10 + QI1"}
    model = chain()
    add_formulas(model, formulas)

    write_analysis_file(model, tmp_path / "chain.d", strict=True)
    back, _ = read(tmp_path / "chain.d")

    assert values_of_formulas(back).keys() == formulas.keys()
    assert_same(steady(back), steady(model))


def test_a_sum_of_many_terms_is_written(tmp_path: Path) -> None:
    model = chain()
    terms = " + ".join(["T1", "T2 / 2"] * 1000)
    add_formulas(model, {"QI1": f"({terms}) / 2000", "QI2": "+".join(["T1"] * 200)})

    write_analysis_file(model, tmp_path / "chain.d", strict=True)

    text = (tmp_path / "chain.d").read_text()
    assert text.count("T1") == 1200
    assert text.count("T2") == 1000


def series(formulas: dict[str, str]) -> pc.ThermalModel:
    """400 nodes with a load that a formula gives from that of the node beside."""
    model = pc.ThermalModel("series")
    numbers = np.arange(1, 403)
    model.tmm.nodes.add_nodes(numbers, T=np.full(402, 290.0), qi=np.full(402, 0.1))
    model.tmm.nodes.add_nodes(np.array([999]), pcc.NodeType.BOUNDARY, T=np.array([280.0]))
    for number in numbers.tolist():
        model.tmm.add_conductive_coupling(number, 999, 1.0)
    add_formulas(model, formulas)
    return model


@pytest.mark.parametrize("expression", ["QI{next} + 1", "QI{next} * 0.5 + QI{next}^2 / 100"])
def test_a_long_series_of_formulas_is_in_order(tmp_path: Path, expression: str) -> None:
    model = series({f"QI{n}": expression.format(next=n + 1) for n in range(400, 0, -1)})
    expected = values_of_formulas(model)
    path = tmp_path / "series.d"

    diagnostics = write_analysis_file(model, path, blocks={"$EXECUTION": STEADY}, strict=True)
    nodes = run(path, tmp_path / "run").model.tmm.nodes

    # The expressions grow until one is too long, and is a statement that the next ones read.
    assert diagnostics.codes() == {"DECK_WRITE_VARIABLES1"}
    assert 0 < len(diagnostics) < 100
    assert path.stat().st_size < 1e6
    assert {f"QI{n}": nodes.get_qi(n) for n in range(1, 401)} == pytest.approx(expected)


def test_a_statement_that_reads_a_long_series_takes_the_values_before(tmp_path: Path) -> None:
    formulas = {f"QI{n}": f"QI{n - 1} + 1" for n in range(2, 402)}
    model = series(formulas | {"QI402": "sqrt(QI401)"})
    path = tmp_path / "series.d"

    diagnostics = write_analysis_file(model, path, blocks={"$EXECUTION": STEADY}, strict=True)
    nodes = run(path, tmp_path / "run").model.tmm.nodes

    assert diagnostics.codes() == {"DECK_WRITE_VARIABLES1", "DECK_WRITE_ORDER"}
    assert nodes.get_qi(402) == pytest.approx(math.sqrt(400.1))


def test_a_formula_without_names_is_its_number(tmp_path: Path) -> None:
    model = chain()
    add_formulas(model, {"QI1": "3 * 4 + 0.5"})

    write_analysis_file(model, tmp_path / "chain.d", strict=True)

    assert "D1, T = 20.0, C = 10.0, QI = 12.5;" in (tmp_path / "chain.d").read_text()


def test_formulas_that_are_off_leave_their_values(tmp_path: Path) -> None:
    model = chain()
    add_formulas(model, {"QI1": "T2 / 253.15 * 2.5"})
    model.tmm.formulas.active = False

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_FORMULAS_OFF"}
    assert "QI = 2.5;" in (tmp_path / "chain.d").read_text()


# ------------------------------------------- what only the operations blocks can hold


def orbit() -> pc.ThermalModel:
    """:func:`with_panel` with loads that follow the time and functions of Fortran."""
    model = with_panel()
    tmm = model.tmm
    for name, value in (("K", 2.0), ("PANEL__QP", 0.7), ("period", 3000.0)):
        tmm.parameters.add_parameter(name, value)
    repeats = (INTERPOLATION.LINEAR, EXTRAPOLATION.PERIODIC)
    tmm.add_time_variable("sun", [0.0, 1000.0, 3000.0], [1.0, 6.0, 1.0], *repeats)
    tmm.add_time_variable("late", [500.0, 1000.0, 3500.0], [2.0, 6.0, 2.0], *repeats)
    tmm.add_time_variable(
        "mode", [0.0, 1200.0, 4000.0], [0.0, 3.0, 1.0], INTERPOLATION.NEAREST_LOWER
    )
    tmm.add_temperature_variable("prop", [200.0, 300.0, 400.0], [0.2, 0.4, 0.9])
    add_formulas(
        model,
        {
            "QS1": "sun * K",
            "QS3": "late",
            "QI1": "mode",
            "QE2": "abs(sin(2 * pi * time / period)) * 2",
            "GR(3,99)": "0.001 * (1 + exp(-T3 / 300))",
            "GL(1,2)": "prop(T1, T2)",
            "QR3": "0.1 * QS1",
            "QI:panel:1": "PANEL__QP * 2 + 0.01 * T:panel:2",
            "QI:panel:2": "K * 0.1 + T3 / 1000",
        },
    )
    return model


@pytest.mark.parametrize("units", ["C", "K"])
@pytest.mark.parametrize(("block", "solve"), [(STEADY, steady), (TRANSIENT, transient)])
def test_the_file_is_solved_as_the_model(
    tmp_path: Path, units: Any, block: str, solve: Any
) -> None:
    path = tmp_path / "orbit.d"

    diagnostics = write_analysis_file(
        orbit(), path, temperature_units=units, blocks={"$EXECUTION": block}, strict=True
    )

    assert diagnostics.codes() == {"DECK_WRITE_VARIABLES1"}
    assert {one.severity for one in diagnostics} == {Severity.INFO}
    assert_same(solve(orbit()), solved(path, tmp_path / "run"), tolerance=1e-4)


def test_the_statements_leave_the_values_of_now_in_the_data_blocks(tmp_path: Path) -> None:
    model = orbit()

    write_analysis_file(model, tmp_path / "orbit.d")
    back, _ = read(tmp_path / "orbit.d")

    assert pc.tmm.compare(model, back).identical


def test_every_function_of_fortran_is_written(tmp_path: Path) -> None:
    names = "exp log ln sqrt abs sin cos tan asin acos atan sinh cosh tanh"
    model = chain()
    model.tmm.parameters.add_parameter("a", 0.3)
    terms = [f"{name}(a)" for name in names.split()]
    terms += ["max(a, 1)", "min(a, T1)", "atan2(a, 2)"]
    add_formulas(model, {"QI1": " + ".join(terms)})
    expected = values_of_formulas(model)["QI1"]

    write_analysis_file(model, tmp_path / "c.d", blocks={"$EXECUTION": STEADY}, strict=True)
    result = run(tmp_path / "c.d", tmp_path / "run")

    assert result.model.tmm.nodes.get_qi(1) == pytest.approx(expected, rel=1e-12)
    text = (tmp_path / "c.d").read_text().splitlines()
    statements = text[text.index("  $VARIABLES1") + 1 : text.index("  $VARIABLES2")]
    assert len(statements) > 1
    assert all(len(line) <= 72 and line[:5].isspace() for line in statements)


@pytest.mark.parametrize(("terms", "is_statement"), [(38, False), (39, True)])
def test_a_long_expression_is_a_statement(tmp_path: Path, terms: int, is_statement: bool) -> None:
    model = chain()
    model.tmm.parameters.add_parameter("power", 0.5)
    # Thirteen characters each term with its sign, power*0.25D0+.
    add_formulas(model, {"QI1": " + ".join(["power * 0.25"] * terms)})

    diagnostics = write_analysis_file(
        model, tmp_path / "c.d", blocks={"$EXECUTION": STEADY}, strict=True
    )
    result = run(tmp_path / "c.d", tmp_path / "run")

    assert diagnostics.codes() == ({"DECK_WRITE_VARIABLES1"} if is_statement else set())
    assert ("\n      QI1 = power" in (tmp_path / "c.d").read_text()) is is_statement
    assert result.model.tmm.nodes.get_qi(1) == pytest.approx(0.125 * terms, rel=1e-12)


def test_a_long_word_goes_on_in_the_next_line(tmp_path: Path) -> None:
    model = chain()
    model.tmm.parameters.add_parameter("a", 16.0)
    add_formulas(model, {"QI1": f"{'abs(' * 40}a{')' * 40} + 1"})

    write_analysis_file(model, tmp_path / "c.d", blocks={"$EXECUTION": STEADY}, strict=True)
    result = run(tmp_path / "c.d", tmp_path / "run")

    assert result.model.tmm.nodes.get_qi(1) == 17.0
    text = (tmp_path / "c.d").read_text().splitlines()
    statements = text[text.index("  $VARIABLES1") + 1 : text.index("  $VARIABLES2")]
    assert max(len(line) for line in statements) == 72


def test_a_table_that_repeats_is_read_before_its_start(tmp_path: Path) -> None:
    model = chain()
    model.tmm.add_time_variable(
        "sun",
        [500.0, 1500.0, 3500.0],
        [1.0, 6.0, 1.0],
        INTERPOLATION.LINEAR,
        EXTRAPOLATION.PERIODIC,
    )
    add_formulas(model, {"QI1": "sun(time - 7200)", "QI2": "sun(time)", "QI3": "sun(-3 * T1)"})
    steady(model)
    loads = values_of_formulas(model)

    write_analysis_file(model, tmp_path / "c.d", blocks={"$EXECUTION": STEADY}, strict=True)
    result = run(tmp_path / "c.d", tmp_path / "run")

    nodes = result.model.tmm.nodes
    assert {f"QI{n}": nodes.get_qi(n) for n in (1, 2, 3)} == pytest.approx(loads, abs=1e-6)
    assert "INTCY1(TIMEM, sun, 1, 3000.0D0, 2500.0D0)" in (tmp_path / "c.d").read_text()


def test_the_mean_of_a_table_in_the_operations_is_reported(tmp_path: Path) -> None:
    """``run`` does not have CNDFN3 among the routines of the operations blocks."""
    model = chain()
    model.tmm.add_temperature_variable("prop", [200.0, 400.0], [1.0, 2.0])
    add_formulas(model, {"QI1": "exp(prop(T1, T2))"})

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_VARIABLES1_MEAN"}


def test_a_time_that_is_not_zero_is_reported(tmp_path: Path) -> None:
    model = orbit()
    transient(model)

    diagnostics = write_analysis_file(model, tmp_path / "orbit.d")

    assert "DECK_WRITE_TIME" in diagnostics.codes()


def test_the_blocks_given_go_with_the_statements_of_the_formulas(tmp_path: Path) -> None:
    model = chain()
    add_formulas(model, {"QI1": "sqrt(T99)"})
    blocks = {"$execution": STEADY, "$VARIABLES1": "      QI2 = QI1 * 2.0D0"}

    write_analysis_file(model, tmp_path / "chain.d", blocks=blocks)
    result = run(tmp_path / "chain.d", tmp_path / "run")

    assert result.model.tmm.nodes.get_qi(2) == pytest.approx(2.0 * math.sqrt(3.0))


# ------------------------------------------------------------- what is not in the file


def test_a_formula_that_fortran_has_no_word_for_is_reported(tmp_path: Path) -> None:
    model = chain()
    add_formulas(model, {"QI1": "floor(T1 / 100)"})

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_FORMULA"}
    assert "QI = 2.0;" in (tmp_path / "chain.d").read_text()


def test_the_mean_of_a_table_that_repeats_is_reported(tmp_path: Path) -> None:
    model = chain()
    model.tmm.add_time_variable(
        "sun", [0.0, 5.0, 9.0], [1.0, 2.0, 1.0], INTERPOLATION.LINEAR, EXTRAPOLATION.PERIODIC
    )
    add_formulas(model, {"QI1": "sun(1, T1 / 100)"})

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_FORMULA"}


def test_python_functions_are_reported(tmp_path: Path) -> None:
    model = chain()
    model.tmm.formulas.add_callable_formula("QI1", lambda: 4.0)
    model.tmm.formulas.apply_formulas()
    model.callbacks.solver_loop = lambda _context: None

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_FORMULA", "DECK_WRITE_CALLBACK"}
    assert "QI = 4.0;" in (tmp_path / "chain.d").read_text()


def test_heaters_are_reported(tmp_path: Path) -> None:
    model = chain()
    heater = pcc.tmm.ThermostatHeater()
    heater.nodes.sensors = heater.nodes.loads = [1]
    heater.on_temperature, heater.off_temperature, heater.power = 290.0, 295.0, 5.0
    model.tmm.heaters.define("plate", heater)

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")

    assert [str(one).split(" is ")[0] for one in diagnostics] == [
        "chain.d:0: unsupported: [DECK_WRITE_HEATER] the heater plate"
    ]


def test_the_temperature_of_a_diffusive_node_is_a_number(tmp_path: Path) -> None:
    model = chain()
    add_formulas(model, {"T1": "T99 + 300"})

    diagnostics = write_analysis_file(model, tmp_path / "chain.d")

    assert diagnostics.codes() == {"DECK_WRITE_DIFFUSIVE_T"}
    assert "D1, T = 29.85, C = 10.0;" in (tmp_path / "chain.d").read_text()


def test_a_value_that_is_no_number_is_an_error(tmp_path: Path) -> None:
    model = chain()
    model.tmm.nodes.set_qi(1, math.nan)
    model.tmm.add_conductive_coupling(1, 3, math.inf)
    path = tmp_path / "chain.d"

    with pytest.raises(EsatanParseError, match="DECK_WRITE_NOT_FINITE"):
        write_analysis_file(model, path, strict=True)
    assert not path.exists()

    diagnostics = write_analysis_file(model, path)
    assert [one.severity for one in diagnostics] == [Severity.ERROR] * 2
    assert "D1, T = 20.0, C = 10.0, QI = U;" in path.read_text()
    assert "GL(1, 3)" not in path.read_text()


@pytest.mark.parametrize("number", [0, -4, 2**31])
def test_a_number_that_esatan_does_not_take_is_refused(tmp_path: Path, number: int) -> None:
    model = chain()
    model.tmm.add_node(number)

    with pytest.raises(ValueError, match=f"node {number} cannot be written"):
        write_analysis_file(model, tmp_path / "chain.d")


def test_wrong_arguments_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "chain.d"
    units: Any = "F"
    with pytest.raises(ValueError, match=r"\$NODES: not an operations block"):
        write_analysis_file(chain(), path, blocks={"$NODES": ""})
    with pytest.raises(ValueError, match="temperature_units must be"):
        write_analysis_file(chain(), path, temperature_units=units)


def test_the_name_of_the_model(tmp_path: Path) -> None:
    path = tmp_path / "chain.d"

    write_analysis_file(chain(""), path)
    assert path.read_text().startswith("$MODEL MAIN\n")

    diagnostics = write_analysis_file(chain().tmm, path, name="my model")
    assert path.read_text().startswith("$MODEL my_model\n")
    assert path.read_text().endswith("$ENDMODEL my_model\n")
    assert diagnostics.codes() == {"DECK_WRITE_RENAMED"}


def test_a_submodel_is_not_called_as_the_model(tmp_path: Path) -> None:
    model = with_panel()
    path = tmp_path / "panel.d"

    diagnostics = write_analysis_file(model, path, name="Panel")
    back, _ = read(path)

    assert diagnostics.codes() == {"DECK_WRITE_RENAMED"}
    assert path.read_text().startswith("$MODEL Panel_\n")
    assert pc.tmm.compare(model, back).identical
