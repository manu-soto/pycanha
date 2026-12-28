"""General formulas: Python functions of the model, their place among the formulas, and
the names of pycanha 0.24."""

import gc
import weakref

import numpy as np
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
    general = formulas.add_general_formula(
        "QI1", update=lambda tm: 2.0 * tm.tmm.nodes.get_qs(1), last=False
    )
    formulas.add_formula("QS1", "solar")
    formulas.add_formula("QR1", "QI1 + 1")

    formulas.apply_formulas()
    # It ran before QS1 was written, and QR1 after it.
    assert (nodes.get_qi(1), nodes.get_qs(1), nodes.get_qr(1)) == (0.0, 3.0, 1.0)

    formulas.move_formula_to_end(general.entity)
    formulas.apply_formulas()
    assert nodes.get_qi(1) == pytest.approx(6.0)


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


def coupled_model() -> pc.tmm.ThermalMathematicalModel:
    tmm = pc.tmm.ThermalMathematicalModel("order")
    tmm.add_node(1)
    tmm.add_node(2)
    tmm.add_conductive_coupling(1, 2, 1.0)
    tmm.parameters.add_parameter("k", 1.0)
    return tmm


def formulas_of(tmm: pc.tmm.ThermalMathematicalModel) -> pc.parameters.Formulas:
    """The model's formulas as pycanha's Formulas, the type with the general formulas."""
    formulas = tmm.formulas
    assert isinstance(formulas, pc.parameters.Formulas)
    return formulas


def ten_times_gl(model: object) -> float:
    assert isinstance(model, pc.tmm.ThermalMathematicalModel)
    return 10.0 * model.conductive_couplings.get_coupling_value(1, 2)


def test_a_general_formula_runs_after_the_formulas_added_later() -> None:
    """pycanha 0.24's order: a general formula reads the values of the same apply."""
    tmm = coupled_model()
    formulas_of(tmm).add_general_formula("QI1", update=ten_times_gl)
    tmm.formulas.add_formula("GL(1,2)", "k")
    tmm.parameters.set_parameter("k", 5.0)

    tmm.formulas.apply_formulas()

    assert tmm.nodes.get_qi(1) == pytest.approx(50.0)
    order = [f.entity.string_representation() for f in tmm.formulas.formulas]
    assert order == ["GL(1,2)", "QI1"]


def test_general_formulas_keep_their_order_at_the_end() -> None:
    tmm = coupled_model()
    formulas_of(tmm).add_general_formula("QI1", update=ten_times_gl)
    formulas_of(tmm).add_general_formula("QI2", update=lambda model: 1.0)
    tmm.formulas.add_formula("GL(1,2)", "k")
    tmm.formulas.add_formula("C1", 2.0)
    tmm.formulas.move_formula_to_end("GL(1,2)")

    order = [f.entity.string_representation() for f in tmm.formulas.formulas]
    assert order == ["C1", "GL(1,2)", "QI1", "QI2"]


def test_general_formulas_stay_after_generated_formulas() -> None:
    tmm = coupled_model()
    tmm.add_node(3)
    formulas_of(tmm).add_general_formula("QI1", update=ten_times_gl)
    template = pc.parameters.FormulaTemplate("GL({a},{b})", "{g} * k")
    tmm.add_conductive_coupling(2, 3, 1.0)
    tmm.formulas.add_formulas(
        template,
        {"a": np.array([1, 2], dtype=np.int64), "b": np.array([2, 3], dtype=np.int64)},
        {"g": np.array([1.0, 2.0])},
    )
    report = tmm.formulas.add_generated_formulas(
        pc.parameters.Origin.ORBITAL_LOADS,
        [pc.parameters.GeneratedFormula(tmm.entity("QI2"), "k")],
    )
    assert report.added == 1
    tmm.parameters.set_parameter("k", 5.0)
    tmm.formulas.apply_formulas()

    order = [f.entity.string_representation() for f in tmm.formulas.formulas]
    assert order[-1] == "QI1"
    assert tmm.nodes.get_qi(1) == pytest.approx(50.0)


def test_a_general_formula_at_its_place_in_the_insertion_order() -> None:
    tmm = coupled_model()
    formulas_of(tmm).add_general_formula("QI1", update=ten_times_gl, last=False)
    tmm.formulas.add_formula("GL(1,2)", "k")
    tmm.parameters.set_parameter("k", 5.0)

    tmm.formulas.apply_formulas()

    # It ran before GL(1,2) took k: it read the coupling of the previous apply.
    assert tmm.nodes.get_qi(1) == pytest.approx(10.0)
    tmm.formulas.apply_formulas()
    assert tmm.nodes.get_qi(1) == pytest.approx(50.0)


def test_the_formulas_of_0_24_warn_and_work() -> None:
    tmm = coupled_model()
    tmm.parameters.add_parameter("q", 3.0)
    with pytest.warns(DeprecationWarning, match=r"add_formula\(target, name\)"):
        formula = formulas_of(tmm).add_parameter_formula("GL(1,2)", "k")
    assert formula is not None
    with pytest.warns(DeprecationWarning, match="add_formula"):
        formulas_of(tmm).add_value_formula("QI2", 7.0)
    with pytest.warns(DeprecationWarning, match="add_formula"):
        formulas_of(tmm).add_expression_formula("QI1", "2 * q")
    with pytest.warns(DeprecationWarning, match="create_formula"):
        created = formulas_of(tmm).create_parameter_formula(tmm.entity("C1"), "q")
    assert created.get_value() == pytest.approx(3.0)
    with pytest.warns(DeprecationWarning, match=r"apply_formulas\(\)"):
        formulas_of(tmm).apply_compiled_formulas()

    assert tmm.nodes.get_qi(1) == pytest.approx(6.0)
    assert tmm.nodes.get_qi(2) == pytest.approx(7.0)


def test_the_time_variable_helpers_of_0_24_warn_and_work() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("variables")
    tmm.add_time_variable("load", [0.0, 1.0], [10.0, 20.0])
    tmm.add_temperature_variable("kappa", [200.0, 300.0], [1.0, 2.0])

    with pytest.warns(DeprecationWarning, match="has_table"):
        assert tmm.has_time_variable("load")
    with pytest.warns(DeprecationWarning, match=r"parameters\.table"):
        assert tmm.get_temperature_variable("kappa").evaluate(250.0) == pytest.approx(1.5)
    with pytest.warns(DeprecationWarning, match="remove_table"):
        tmm.remove_time_variable("load")
    assert not tmm.parameters.has_table("load")


def test_removed_names_say_what_replaces_them() -> None:
    with pytest.raises(AttributeError, match="add_formula"):
        _ = pc.parameters.ParameterFormula
    with pytest.raises(AttributeError, match="add_formula"):
        _ = pc.parameters.ValueFormula
    with pytest.raises(AttributeError, match="table"):
        _ = pc.tmm.TimeVariable
    with pytest.raises(AttributeError, match="table"):
        _ = pc.tmm.TemperatureVariable

    tmm = coupled_model()
    general = formulas_of(tmm).add_general_formula("QI1", update=ten_times_gl)
    with pytest.raises(AttributeError, match="find"):
        _ = general.backing_formula
    with pytest.warns(DeprecationWarning, match="apply_formula"):
        general.apply_compiled_formula()
    assert tmm.nodes.get_qi(1) == pytest.approx(10.0)
