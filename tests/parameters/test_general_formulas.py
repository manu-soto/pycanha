"""Formulas written as a Python function of the model."""

import gc
import weakref

import pytest

import pycanha as pc
import pycanha.tmm as pm


@pytest.fixture
def model() -> pc.ThermalModel:
    """Node 1 coupled with 5 W/K to node 2, a boundary at 10 K."""
    tm = pc.ThermalModel("general_formulas")
    node = pm.Node(1)
    node.C = 1.0
    boundary = pm.Node(2)
    boundary.type = pm.NodeType.BOUNDARY
    boundary.T = 10.0
    tm.tmm.add_node(node)
    tm.tmm.add_node(boundary)
    tm.tmm.add_conductive_coupling(1, 2, 5.0)
    return tm


def test_a_general_formula_follows_the_temperature_during_a_solve(model: pc.ThermalModel) -> None:
    # QI1 = 10 + (T1 - 10) / 2 against a loss of 5 (T1 - 10): T1 - 10 = 10 / 4.5.
    formula = model.tmm.formulas.add_general_formula(
        "QI1", update=lambda tm: 10.0 + 0.5 * (tm.tmm.nodes.get_T(1) - 10.0)
    )
    solver = model.solvers.steady.steady_state
    solver.max_iterations = 50
    solver.tolerance = 1e-9
    solver.initialize()
    solver.solve()

    assert solver.converged
    assert model.tmm.nodes.get_T(1) == pytest.approx(10.0 + 10.0 / 4.5)
    assert formula.get_value() == pytest.approx(50.0 / 4.5)
    solver.deinitialize()


def test_a_general_formula_runs_at_its_place_in_the_insertion_order(
    model: pc.ThermalModel,
) -> None:
    formulas = model.tmm.formulas
    nodes = model.tmm.nodes
    model.parameters.add_parameter("solar", 3.0)
    general = formulas.add_general_formula("QI1", update=lambda tm: 2.0 * tm.tmm.nodes.get_qs(1))
    formulas.add_formula("QS1", "solar")
    formulas.add_formula("QR1", "QI1 + 1")

    formulas.apply_formulas()
    # It ran before QS1 was written, and QR1 after it.
    assert (nodes.get_qi(1), nodes.get_qs(1), nodes.get_qr(1)) == (0.0, 3.0, 1.0)

    formulas.move_formula_to_end(general.entity)
    formulas.apply_formulas()
    assert nodes.get_qi(1) == pytest.approx(6.0)


def test_a_target_the_model_does_not_have_is_refused(model: pc.ThermalModel) -> None:
    with pytest.raises(RuntimeError, match="QI99 is not in the network"):
        model.tmm.formulas.add_general_formula("QI99", update=lambda _: 1.0)
    assert len(model.tmm.formulas) == 0


def test_the_general_formulas_are_those_of_the_collection(model: pc.ThermalModel) -> None:
    formulas = model.tmm.formulas
    first = formulas.add_general_formula("QI1", update=lambda _: 1.0, name="heater")
    second = formulas.add_general_formula(
        model.tmm.entities.solar_heat(1), update=lambda _: 2.0, initial_value=7.0
    )
    formulas.add_callable_formula("QA1", lambda: 3.0)

    assert formulas.general_formulas == [first, second]
    assert (first.name, second.name) == ("heater", "QS1")
    assert model.tmm.nodes.get_qs(1) == 7.0

    formulas.move_formula_to_end("QI1")
    assert formulas.general_formulas == [second, first]

    assert formulas.remove_formula("QS1")
    assert formulas.general_formulas == [first]
    formulas.apply_formulas()
    assert model.tmm.nodes.get_qs(1) == 7.0

    formulas.remove_formulas(pc.parameters.Origin.USER)
    assert formulas.general_formulas == []


def test_a_target_that_is_not_an_entity_is_refused(model: pc.ThermalModel) -> None:
    with pytest.raises(ValueError, match="Unknown formula target 'heater'"):
        model.tmm.formulas.add_general_formula("heater", update=lambda _: 1.0)
    with pytest.raises(RuntimeError, match="not associated with a network"):
        pc.parameters.Formulas().add_general_formula("QI1", update=lambda _: 1.0)
    assert len(model.tmm.formulas) == 0


def test_an_exception_of_the_function_reaches_the_caller(model: pc.ThermalModel) -> None:
    def broken(_: object) -> float:
        msg = "no heater table"
        raise KeyError(msg)

    model.tmm.formulas.add_general_formula("QI1", update=broken)
    with pytest.raises(KeyError, match="no heater table"):
        model.tmm.formulas.apply_formulas()


def test_a_model_with_a_general_formula_is_freed() -> None:
    model = pc.ThermalModel("dropped")
    model.tmm.add_node(1)
    model.tmm.formulas.add_general_formula("QI1", update=lambda _: 1.0)
    model.tmm.formulas.apply_formulas()
    references = [weakref.ref(model), weakref.ref(model.tmm), weakref.ref(model.tmm.formulas)]

    del model
    gc.collect()
    assert [reference() for reference in references] == [None, None, None]


def test_a_parameter_change_reaches_the_next_solve(model: pc.ThermalModel) -> None:
    """The solver applies the formulas itself, so a sweep only sets the parameter."""
    model.tmm.nodes.set_qi(1, 10.0)
    model.parameters.add_parameter("k", 5.0)
    model.tmm.formulas.add_formula("GL(1,2)", "k")
    solver = model.solvers.steady.steady_state
    solver.initialize()

    solver.solve()
    assert model.tmm.nodes.get_T(1) == pytest.approx(12.0)

    model.parameters.set_parameter("k", 10.0)
    solver.solve()
    assert model.tmm.nodes.get_T(1) == pytest.approx(11.0)
    solver.deinitialize()
