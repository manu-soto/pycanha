"""Crank-Nicolson with time_step_mode = ADAPTIVE, through the Python API."""

import math

import numpy as np

import pycanha as pc
import pycanha.tmm as pm

CAPACITY = 100.0
CONDUCTANCE = 1.0
DISSIPATION = 10.0
SINK = 200.0
START = 300.0


def exact(time: np.ndarray) -> np.ndarray:
    """Node 1 (100 J/K, 10 W) - 1 W/K - a 200 K sink, from 300 K."""
    settled = SINK + DISSIPATION / CONDUCTANCE
    return settled + (START - settled) * np.exp(-time * CONDUCTANCE / CAPACITY)


def make_model() -> pc.ThermalModel:
    tm = pc.ThermalModel("adaptive")
    node = pm.Node(1)
    node.T = START
    node.capacity = CAPACITY
    node.qi = DISSIPATION
    sink = pm.Node(2)
    sink.T = SINK
    sink.type = pm.NodeType.BOUNDARY
    tm.tmm.add_node(node)
    tm.tmm.add_node(sink)
    tm.tmm.add_conductive_coupling(1, 2, CONDUCTANCE)
    return tm


def test_adaptive_steps_follow_the_error_and_end_at_the_outputs():
    tm = make_model()
    solver = tm.solvers.transient.crank_nicolson
    solver.tolerance = 1e-10
    solver.max_iterations = 50
    solver.set_simulation_time(0.0, 250.0, 7.0, 30.0)
    solver.time_step_mode = pc.solvers.TimeStepMode.ADAPTIVE
    solver.step_tolerance = 1e-3
    solver.initialize()
    solver.solve()

    assert solver.converged
    times = np.asarray(solver.output_model.T.times)
    expected = np.append(30.0 * np.arange(9), 250.0)
    assert np.array_equal(times, expected)
    temperatures = np.asarray(solver.output_model.T.values)[:, 0]
    assert np.max(np.abs(temperatures - exact(times))) < 1e-2

    report = solver.report()
    assert report.steps >= 9
    assert 0.0 < report.min_step <= report.max_step <= 30.0
    assert report.max_step_error <= 1e-3
    assert report.to_dict()["rejected_steps"] == report.rejected_steps


def test_fixed_steps_stay_the_default():
    tm = make_model()
    solver = tm.solvers.transient.crank_nicolson
    solver.set_simulation_time(0.0, 100.0, 10.0, 10.0)
    assert solver.resolved_settings().time_step_mode == pc.solvers.TimeStepMode.FIXED
    solver.initialize()
    solver.solve()
    assert solver.report().steps == 10
    assert solver.report().max_step == 0.0
    assert math.isclose(np.asarray(solver.output_model.T.times)[-1], 100.0)
