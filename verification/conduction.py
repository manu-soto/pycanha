"""Steady conduction, with the conductors built by pycanha from the geometry."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

import pycanha as pc
from pycanha import gmm
from pycanha.tmm import Node, NodeType

from .checks import Case, Check, converging, exact, extrapolated, published, root

if TYPE_CHECKING:
    from numpy.typing import NDArray

ZERO_CELSIUS = 273.15
SOLVER_TOLERANCE = 1e-9  # [K] asked of the solver
EXACT = 1e-6  # [K] accepted where the network has the exact answer
STEFAN_BOLTZMANN = 5.670374419e-8  # CODATA, the value of pycanha-core


def plate(
    size: tuple[float, float],
    cells: tuple[int, int],
    thickness: float,
    conductivity: float,
    *,
    density: float = 0.0,
    specific_heat: float = 0.0,
) -> tuple[pc.ThermalModel, NDArray[np.int64]]:
    """A flat plate with the network pycanha builds for it.

    With it goes the node number of every cell, by its place (i, j) along the
    two sides.
    """
    mesh = gmm.ThermalMesh(*(list(np.linspace(0.0, 1.0, n + 1)) for n in cells))
    mesh.node1_start = mesh.node1_step = 1
    mesh.conductive_active_side = gmm.ActiveSide.SIDE1
    mesh.radiative_active_side = gmm.ActiveSide.NONE
    mesh.side1_thick = thickness
    mesh.side1_material = gmm.BulkMaterial("material", density, conductivity, specific_heat)
    model = pc.ThermalModel("plate")
    corners = ((0.0, 0.0, 0.0), (size[0], 0.0, 0.0), (0.0, size[1], 0.0))
    model.gmm.add(gmm.GeometryItem("plate", gmm.Rectangle(*corners), mesh))
    model.build_tmm_from_gmm()
    nodes = [[mesh.node_of(i, j, 1) for j in range(cells[1])] for i in range(cells[0])]
    return model, np.array(nodes)


def boundary(model: pc.ThermalModel, number: int, temperature: float) -> None:
    node = Node(number)
    node.type = NodeType.BOUNDARY
    node.T = temperature
    model.tmm.add_node(node)


def solve_steady(model: pc.ThermalModel) -> None:
    solver = model.solvers.steady.steady_state
    solver.tolerance = SOLVER_TOLERANCE
    solver.max_iterations = 200
    solver.initialize()
    solver.solve()
    if not solver.converged:
        msg = "the steady state did not converge"
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------- NAFEMS T4

T4_SIZE = (0.6, 1.0)  # [m]
T4_CONDUCTIVITY = 52.0  # [W/m/K]
T4_FILM = 750.0  # [W/m^2/K]
T4_HOT = 100.0  # [deg C], the lower edge; the air is at 0
T4_POINT = (0.6, 0.2)  # E, on the convecting right edge
T4_PUBLISHED = 18.25  # [deg C]


def t4_exact(x: float, y: float, terms: int = 60) -> float:
    """Separation of variables: cosines in x that meet the film at x = W, decaying in y."""
    width, height = T4_SIZE
    biot = T4_FILM * width / T4_CONDUCTIVITY
    total = 0.0
    for n in range(terms):
        zero = root(
            lambda z: z * math.sin(z) - biot * math.cos(z), n * math.pi, (n + 0.5) * math.pi
        )
        eigenvalue = zero / width
        film = T4_FILM / (T4_CONDUCTIVITY * eigenvalue)
        # cosh(l (H - y)) + film sinh(l (H - y)) over its value at y = 0, without overflow
        up, down = 1.0 + film, 1.0 - film
        shape = (
            up * math.exp(-eigenvalue * y) + down * math.exp(-eigenvalue * (2.0 * height - y))
        ) / (up + down * math.exp(-2.0 * eigenvalue * height))
        weight = 4.0 * math.sin(zero) / (2.0 * zero + math.sin(2.0 * zero))
        total += weight * math.cos(eigenvalue * x) * shape
    return T4_HOT * total


def t4_temperature(cells: tuple[int, int]) -> float:
    """The temperature at E [deg C] on a mesh whose lines pass through y = 0.2 m."""
    thickness = 0.01
    dx, dy = T4_SIZE[0] / cells[0], T4_SIZE[1] / cells[1]
    model, node = plate(T4_SIZE, cells, thickness, T4_CONDUCTIVITY)
    boundary(model, 90001, T4_HOT + ZERO_CELSIUS)
    boundary(model, 90002, ZERO_CELSIUS)

    def to_air(depth: float, length: float) -> float:
        """Half a cell of plate and the film, in series [W/K]."""
        return length * thickness / (0.5 * depth / T4_CONDUCTIVITY + 1.0 / T4_FILM)

    add = model.tmm.add_conductive_coupling
    for number in node[:, 0]:
        add(int(number), 90001, T4_CONDUCTIVITY * dx * thickness / (0.5 * dy))
    couplings: dict[int, float] = {}
    for number in node[-1, :]:
        couplings[int(number)] = to_air(dx, dy)
    for number in node[:, -1]:
        couplings[int(number)] = couplings.get(int(number), 0.0) + to_air(dy, dx)
    for number, value in couplings.items():
        add(number, 90002, value)
    solve_steady(model)

    row = round(T4_POINT[1] / dy)
    cell = np.mean([model.tmm.nodes.get_T(int(n)) for n in node[-1, row - 1 : row + 1]])
    inner = T4_CONDUCTIVITY / (0.5 * dx)
    return float((cell - ZERO_CELSIUS) * inner / (inner + T4_FILM))


def run_nafems_t4(_rays: int) -> list[Check]:
    reference = t4_exact(*T4_POINT)
    values = [t4_temperature((6 * k, 10 * k)) for k in (1, 2, 4, 8)]
    return [
        published("published value", extrapolated(values), T4_PUBLISHED, 0.005, "°C"),
        *converging("temperature at E", values, reference, "°C"),
    ]


# ---------------------------------------------------------------------------- NAFEMS T2

T2_LENGTH = 0.1  # [m]
T2_CONDUCTIVITY = 55.6  # [W/m/K]
T2_EMISSIVITY = 0.98
T2_HOT, T2_AMBIENT = 1000.0, 300.0  # [K]
T2_PUBLISHED = 927.0  # [K]


def t2_exact() -> float:
    """The end temperature at which the bar conducts what its end radiates."""
    return root(
        lambda t: (
            T2_CONDUCTIVITY / T2_LENGTH * (T2_HOT - t)
            - T2_EMISSIVITY * STEFAN_BOLTZMANN * (t**4 - T2_AMBIENT**4)
        ),
        T2_AMBIENT,
        T2_HOT,
    )


def run_nafems_t2(_rays: int) -> list[Check]:
    side, count = 0.01, 10
    model, cells = plate((T2_LENGTH, side), (count, 1), side, T2_CONDUCTIVITY)
    node = cells[:, 0]
    for number in node:  # a first guess: from 0 K the solver takes its own
        model.tmm.nodes.set_T(int(number), T2_AMBIENT)
    half_cell = T2_CONDUCTIVITY * side**2 / (0.5 * T2_LENGTH / count)
    boundary(model, 90001, T2_HOT)
    boundary(model, 90002, T2_AMBIENT)
    end = Node(90003)  # the radiating face, without capacity
    end.T = T2_AMBIENT
    model.tmm.add_node(end)
    model.tmm.add_conductive_coupling(int(node[0]), 90001, half_cell)
    model.tmm.add_conductive_coupling(int(node[-1]), 90003, half_cell)
    model.tmm.add_radiative_coupling(90003, 90002, T2_EMISSIVITY * side**2)
    solve_steady(model)
    value = model.tmm.nodes.get_T(90003)
    return [
        published("published value", value, T2_PUBLISHED, 0.05, "K"),
        exact("temperature of the radiating end", value, t2_exact(), EXACT, "K"),
    ]


# ---------------------------------------------------------------------------- slab with k of T

SLAB_COLD, SLAB_HOT = 200.0, 400.0  # [K]
SLAB_SLOPE = 2.0e-3  # [1/K], b in k = k0 (1 + b (T - 300 K))
SLAB_MIDDLE = 300.0  # [K]


def slab_exact(position: NDArray[np.float64]) -> NDArray[np.float64]:
    """Kirchhoff's transform: the integral of k over T is linear in x (x from 0 to 1)."""

    def transform(t: float) -> float:
        return (t - SLAB_MIDDLE) + 0.5 * SLAB_SLOPE * (t - SLAB_MIDDLE) ** 2

    theta = transform(SLAB_COLD) + position * (transform(SLAB_HOT) - transform(SLAB_COLD))
    return SLAB_MIDDLE + (np.sqrt(1.0 + 2.0 * SLAB_SLOPE * theta) - 1.0) / SLAB_SLOPE


def run_variable_conductivity(_rays: int) -> list[Check]:
    count, conductivity, area, length = 8, 10.0, 0.01, 0.2
    model = pc.ThermalModel("slab")
    for number in range(1, count + 1):
        node = Node(number)
        node.T = SLAB_MIDDLE
        model.tmm.add_node(node)
    boundary(model, 101, SLAB_COLD)
    boundary(model, 102, SLAB_HOT)
    base = conductivity * area / (length / count)
    links = [(101, 1, 2.0), *((n, n + 1, 1.0) for n in range(1, count)), (count, 102, 2.0)]
    for a, b, factor in links:
        low, high = min(a, b), max(a, b)
        model.tmm.add_conductive_coupling(low, high, factor * base)
        mean = f"(T{low} + T{high}) / 2"
        model.tmm.formulas.add_formula(
            f"GL({low},{high})",
            f"{factor * base!r} * (1 + {SLAB_SLOPE!r} * ({mean} - {SLAB_MIDDLE!r}))",
        )
    solve_steady(model)
    value = np.array([model.tmm.nodes.get_T(n) for n in range(1, count + 1)])
    reference = slab_exact((np.arange(count) + 0.5) / count)
    worst = int(np.argmax(np.abs(value - reference)))
    middle = count // 2
    return [
        exact("temperature beside the middle", value[middle], reference[middle], EXACT, "K"),
        exact(f"worst node ({worst + 1})", value[worst], reference[worst], EXACT, "K"),
    ]


NAFEMS = "The Standard NAFEMS Benchmarks, TNSB Rev. 3, NAFEMS, 1990"

CASES = (
    Case(
        "conduction.nafems_t4",
        "Plate with convection: two-dimensional conduction",
        f"{NAFEMS}, test T4 (18.3 °C); 18.25 °C in Cameron, Casey and Simpson, NAFEMS, 1986. "
        "Exact by separation of variables",
        run_nafems_t4,
    ),
    Case(
        "conduction.nafems_t2",
        "Bar that radiates from one end",
        f"{NAFEMS}, test T2. Exact: the root of the heat balance of the end",
        run_nafems_t2,
    ),
    Case(
        "conduction.variable_conductivity",
        "Slab whose conductivity is linear in the temperature",
        "Lienhard and Lienhard, A Heat Transfer Textbook, section 2.1 (heat equation with k(T)). "
        "Exact by Kirchhoff's transform",
        run_variable_conductivity,
    ),
)
