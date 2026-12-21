"""General formulas: their place among the formulas, and the names of pycanha 0.24."""

import numpy as np
import pytest

import pycanha as pc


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
