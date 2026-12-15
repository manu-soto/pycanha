"""Time- and temperature-driven variables, stored as tables of the parameters.

add_time_variable writes a table evaluated at ``time``, whose value formulas
read as a parameter; add_temperature_variable writes a table that formulas call
at a temperature.
"""

import pytest

import pycanha as pc


def test_variable_helpers_add_query_remove() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("variable-helpers")
    tmm.parameters.add_parameter("existing", 1.0)

    tmm.add_time_variable("load", [0.0, 1.0], [10.0, 20.0])
    assert tmm.parameters.has_table("load")
    assert tmm.parameters.table("load").name == "load"
    assert tmm.parameters.table("load").evaluated_at == "time"

    tmm.add_temperature_variable("kappa", [200.0, 300.0], [1.0, 2.0])
    assert tmm.parameters.has_table("kappa")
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
    tmm.add_time_variable("schedule", [0.0, 1.0], [10.0, 20.0])
    with pytest.raises(ValueError, match="already exists"):
        tmm.add_time_variable("schedule", [0.0, 1.0], [30.0, 40.0])

    tmm.parameters.add_parameter("existing", 1.0)
    with pytest.raises(ValueError, match="already a parameter"):
        tmm.add_temperature_variable("existing", [200.0, 300.0], [1.0, 2.0])


def test_temperature_variable_evaluates() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("temp")
    tmm.add_temperature_variable("kappa", [200.0, 300.0, 400.0], [2.0, 3.0, 4.0])
    variable = tmm.parameters.table("kappa")
    assert variable.evaluate(350.0) == pytest.approx(3.5)
    assert variable.lookup_table.size == 3


def test_temperature_variable_in_a_formula() -> None:
    tmm = pc.tmm.ThermalMathematicalModel("conductivity")
    tmm.add_node(1)
    tmm.add_node(2)
    tmm.nodes.set_T(1, 300.0)
    tmm.nodes.set_T(2, 400.0)
    tmm.add_conductive_coupling(1, 2, 1.0)
    tmm.add_temperature_variable("kappa", [200.0, 300.0, 400.0], [2.0, 3.0, 4.0])

    tmm.formulas.add_formula("GL(1,2)", "0.5 * kappa((T1 + T2) / 2)")
    tmm.formulas.apply_formulas()

    assert tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.75)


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
