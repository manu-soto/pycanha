"""Transients: conduction in depth and a mass that cools by radiation."""

from __future__ import annotations

import math

import numpy as np

import pycanha as pc
from pycanha.tmm import Node

from .checks import Case, Check, converging, extrapolated, published
from .conduction import NAFEMS, STEFAN_BOLTZMANN, ZERO_CELSIUS, boundary, plate

SOLVER_TOLERANCE = 1e-8  # [K] asked of the iterations of each step


def solve_transient(model: pc.ThermalModel, end: float, steps: int) -> None:
    solver = model.solvers.transient.crank_nicolson
    solver.tolerance = SOLVER_TOLERANCE
    solver.max_iterations = 100
    solver.set_simulation_time(0.0, end, end / steps, end)
    solver.initialize()
    solver.solve()
    if not solver.converged:
        msg = "a time step did not converge"
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------- NAFEMS T3

T3_LENGTH = 0.1  # [m]
T3_CONDUCTIVITY = 35.0  # [W/m/K]
T3_DENSITY = 7200.0  # [kg/m^3]
T3_SPECIFIC_HEAT = 440.5  # [J/kg/K]
T3_AMPLITUDE = 100.0  # [K]
T3_RATE = math.pi / 40.0  # [rad/s] of the temperature of the far end
T3_POINT, T3_TIME = 0.08, 32.0  # [m], [s]
T3_PUBLISHED = 36.60  # [deg C]


def t3_exact(x: float, time: float, terms: int = 20_000) -> float:
    """Duhamel's integral, term by term, for one end at 0 and the other at 100 sin(pi t / 40)."""
    n = np.arange(1, terms + 1)
    diffusivity = T3_CONDUCTIVITY / (T3_DENSITY * T3_SPECIFIC_HEAT)
    decay = diffusivity * (n * math.pi / T3_LENGTH) ** 2
    phase = T3_RATE * time
    memory = decay * math.cos(phase) + T3_RATE * math.sin(phase) - decay * np.exp(-decay * time)
    series = (
        2.0 * (-1.0) ** (n + 1) / (n * math.pi)
        * T3_RATE * memory / (decay**2 + T3_RATE**2)
        * np.sin(n * math.pi * x / T3_LENGTH)
    )  # fmt: skip
    return T3_AMPLITUDE * float(x / T3_LENGTH * math.sin(phase) - series.sum())


def t3_temperature(count: int, steps: int) -> float:
    """The temperature at 0.08 m after 32 s [deg C]; the point is between two cells."""
    side = 0.01
    model, cells = plate(
        (T3_LENGTH, side), (count, 1), side, T3_CONDUCTIVITY,
        density=T3_DENSITY, specific_heat=T3_SPECIFIC_HEAT,
    )  # fmt: skip
    node = cells[:, 0]
    for number in node:
        model.tmm.nodes.set_T(int(number), ZERO_CELSIUS)
    boundary(model, 90001, ZERO_CELSIUS)
    boundary(model, 90002, ZERO_CELSIUS)
    model.tmm.formulas.add_formula(
        "T90002", f"{ZERO_CELSIUS!r} + {T3_AMPLITUDE!r} * sin({T3_RATE!r} * time)"
    )
    half_cell = T3_CONDUCTIVITY * side**2 / (0.5 * T3_LENGTH / count)
    model.tmm.add_conductive_coupling(int(node[0]), 90001, half_cell)
    model.tmm.add_conductive_coupling(int(node[-1]), 90002, half_cell)
    solve_transient(model, T3_TIME, steps)
    after = round(T3_POINT / T3_LENGTH * count)
    pair = [model.tmm.nodes.get_T(int(n)) for n in node[after - 1 : after + 1]]
    return sum(pair) / 2.0 - ZERO_CELSIUS


def run_nafems_t3(_rays: int) -> list[Check]:
    values = [t3_temperature(10 * k, 32 * k) for k in (1, 2, 4, 8)]
    return [
        published("published value", extrapolated(values), T3_PUBLISHED, 0.005, "°C"),
        *converging("temperature at 0.08 m, 32 s", values, t3_exact(T3_POINT, T3_TIME), "°C"),
    ]


# ---------------------------------------------------------------------------- radiative cooling

COOLING_START = 600.0  # [K]
COOLING_CAPACITY = 500.0  # [J/K]
COOLING_COUPLING = 0.05  # [m^2], emissivity times area
COOLING_END = 7200.0  # [s]


def cooling_exact(time: float) -> float:
    """dT/dt = -s T^4 integrates to 1/T^3 = 1/T0^3 + 3 s t."""
    rate = STEFAN_BOLTZMANN * COOLING_COUPLING / COOLING_CAPACITY
    return float((COOLING_START**-3 + 3.0 * rate * time) ** (-1.0 / 3.0))


def cooling_temperature(steps: int) -> float:
    model = pc.ThermalModel("mass")
    node = Node(1)
    node.T = COOLING_START
    node.C = COOLING_CAPACITY
    model.tmm.add_node(node)
    boundary(model, 99, 0.0)
    model.tmm.add_radiative_coupling(1, 99, COOLING_COUPLING)
    solve_transient(model, COOLING_END, steps)
    return float(model.tmm.nodes.get_T(1))


def run_radiative_cooling(_rays: int) -> list[Check]:
    values = [cooling_temperature(steps) for steps in (30, 60, 120, 240)]
    return converging("temperature after 2 h", values, cooling_exact(COOLING_END), "K")


CASES = (
    Case(
        "transient.nafems_t3",
        "Bar with one end at a sinusoidal temperature",
        f"{NAFEMS}, test T3. Exact by Duhamel's integral",
        run_nafems_t3,
    ),
    Case(
        "transient.radiative_cooling",
        "Isothermal mass that cools by radiation to a 0 K sink",
        "Lienhard and Lienhard, A Heat Transfer Textbook, section 5.2 (lumped capacity). "
        "Exact by integration of dT/dt = -s T^4",
        run_radiative_cooling,
    ),
)
