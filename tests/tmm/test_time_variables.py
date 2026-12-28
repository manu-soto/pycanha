"""Time- and temperature-driven variables: tables of the parameters.

add_time_variable writes a table evaluated at ``time``, whose value formulas
read as a parameter; add_temperature_variable writes a table that formulas call
at a temperature.
"""

import pytest

import pycanha as pc


def test_variables_are_tables_of_the_parameters() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("variables")

    tmm.add_time_variable("load", [0, 1], [10, 20])
    tmm.add_temperature_variable("kappa", (200.0, 300.0), (1.0, 2.0))

    assert tmm.parameters.table_names() == ["kappa", "load"]
    assert tmm.parameters.table("load").evaluated_at == "time"
    assert tmm.parameters.table("kappa").evaluated_at == ""

    assert tmm.parameters.remove_table("load")
    assert tmm.parameters.remove_table("kappa")
    assert not tmm.parameters.has_table("load")
    assert not tmm.parameters.has_table("kappa")


def test_missing_variable_raises() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("m")
    with pytest.raises(IndexError):
        tmm.parameters.table("missing")
    assert tmm.parameters.find_table("missing") is None


def test_duplicate_and_clashing_names_raise() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("dup")
    tmm.parameters.add_parameter("existing", 1.0)
    tmm.add_time_variable("schedule", [0.0, 1.0], [10.0, 20.0])
    for name in ("schedule", "existing"):
        with pytest.raises(ValueError, match=f"'{name}'"):
            tmm.add_temperature_variable(name, [0.0, 1.0], [30.0, 40.0])


def test_a_variable_needs_one_dimensional_data() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("shape")
    with pytest.raises(ValueError, match="1-D"):
        tmm.add_time_variable("load", [[0.0, 1.0]], [[10.0, 20.0]])


def test_interpolation_and_extrapolation_reach_the_table() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("methods")
    tmm.add_temperature_variable(
        "kappa",
        [200.0, 300.0],
        [1.0, 2.0],
        pc.tmm.InterpolationMethod.STEP,
        pc.tmm.ExtrapolationMethod.LINEAR,
    )
    table = tmm.parameters.table("kappa").lookup_table
    assert table.interpolation_method is pc.tmm.InterpolationMethod.STEP
    assert table.extrapolation_method is pc.tmm.ExtrapolationMethod.LINEAR


def test_a_formula_calls_a_temperature_variable() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("temp")
    tmm.add_node(1)
    tmm.add_node(2)
    tmm.nodes.set_T(1, 340.0)
    tmm.nodes.set_T(2, 360.0)
    tmm.add_conductive_coupling(1, 2, 0.0)

    tmm.add_temperature_variable("kappa", [200.0, 300.0, 400.0], [2.0, 3.0, 4.0])
    tmm.formulas.add_formula("GL(1,2)", "0.1 * kappa((T1 + T2) / 2)")
    tmm.formulas.apply_formulas()

    assert tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(0.35)


def test_time_and_variable_sync_before_formulas() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("variable-model")
    tmm.add_node(1)
    tmm.nodes.set_qi(1, 0.0)

    tmm.add_time_variable("load", [0.0, 5.0, 10.0], [0.0, 50.0, 100.0])

    formula = tmm.formulas.create_formula(tmm.entity("QI1"), "load + time")
    tmm.formulas.add_formula(formula)
    tmm.formulas.validate_for_execution()
    tmm.formulas.compile_formulas()
    tmm.formulas.lock_parameters_for_execution()

    tmm.time = 6.0
    tmm.callback_solver_loop()

    assert tmm.parameters.get_parameter("time") == pytest.approx(6.0)
    assert tmm.parameters.get_parameter("load") == pytest.approx(60.0)
    assert tmm.nodes.get_qi(1) == pytest.approx(66.0)

    tmm.formulas.unlock_parameters()
