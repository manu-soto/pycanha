"""Small networks with closed-form answers for the uncertainty tests."""

from __future__ import annotations

import math

import pycanha as pc
import pycanha.tmm as pm

#: The networks are tiny: one solver thread is the fastest, and the only
#: sensible choice on a busy machine, where a pool of threads oversubscribes
#: the cores and a solve of two nodes can take seconds.
ONE_THREAD = pc.solvers.Settings(threads=1)

# Steady chain: QA on node 1 and QB on node 2; 1 -(G12)- 2 -(G2B)- 9 (boundary).
TB = 250.0
QA = 10.0
QB = 4.0
G12 = 2.0
G2B = 1.0


def chain_temperatures(
    qa: float = QA, qb: float = QB, g12: float = G12, g2b: float = G2B
) -> tuple[float, float]:
    """Steady temperatures of nodes 1 and 2 of the chain."""
    t2 = TB + (qa + qb) / g2b
    return t2 + qa / g12, t2


def _node(
    num: int, temperature: float, *, boundary: bool = False, capacity: float = 0.0
) -> pm.Node:
    node = pm.Node(num)
    if boundary:
        node.type = pm.NodeType.BOUNDARY
    node.T = temperature
    node.capacity = capacity
    return node


def chain() -> pc.ThermalModel:
    """The steady chain, every value carried by a parameter formula."""
    model = pc.ThermalModel("uq_chain")
    tmm = model.tmm
    tmm.add_node(_node(1, 300.0))
    tmm.add_node(_node(2, 300.0))
    tmm.add_node(_node(9, TB, boundary=True))
    tmm.add_conductive_coupling(1, 2, 1.0)
    tmm.add_conductive_coupling(2, 9, 1.0)
    params = model.parameters
    for name, value in (("qa", QA), ("qb", QB), ("g12", G12), ("g2b", G2B)):
        params.add_parameter(name, value)
    ent = tmm.entities
    tmm.formulas.add_formula(ent.internal_heat(1), "qa")
    tmm.formulas.add_formula(ent.internal_heat(2), "qb")
    tmm.formulas.add_formula(ent.conductive_coupling(1, 2), "g12")
    tmm.formulas.add_formula(ent.conductive_coupling(2, 9), "g2b")
    tmm.formulas.apply_formulas()
    return model


def radiating_chain() -> pc.ThermalModel:
    """The chain with node 1 also radiating to the boundary (a non-linear steady state)."""
    model = chain()
    tmm = model.tmm
    tmm.add_radiative_coupling(1, 9, 1.0)
    model.parameters.add_parameter("gr19", 0.02)
    tmm.formulas.add_formula(tmm.entities.radiative_coupling(1, 9), "gr19")
    tmm.formulas.apply_formulas()
    return model


# Transient: node 1 (capacity C, load Q) -(G)- node 9 (boundary), starting at TB.
Q = 10.0
G = 1.0
C = 50.0
END = 100.0


def rc_temperature(t: float, q: float = Q, g: float = G, c: float = C) -> float:
    """Temperature of node 1 of the RC network at time t."""
    return TB + q / g * (1.0 - math.exp(-g * t / c))


def rc() -> pc.ThermalModel:
    model = pc.ThermalModel("uq_rc")
    tmm = model.tmm
    tmm.add_node(_node(1, TB, capacity=C))
    tmm.add_node(_node(9, TB, boundary=True))
    tmm.add_conductive_coupling(1, 9, 1.0)
    for name, value in (("q", Q), ("g", G), ("c", C)):
        model.parameters.add_parameter(name, value)
    ent = tmm.entities
    tmm.formulas.add_formula(ent.internal_heat(1), "q")
    tmm.formulas.add_formula(ent.conductive_coupling(1, 9), "g")
    tmm.formulas.add_formula(ent.capacity(1), "c")
    tmm.formulas.apply_formulas()
    return model


def add_submodel_twin(model: pc.ThermalModel, scale: float = 2.0) -> pc.ThermalModel:
    """Repeat the network of ``model`` in submodel "unit", same numbers, its loads ``scale`` times.

    The loads of the twin come from a parameter ``twin`` (``scale``), the rest from the
    parameters of ``model``.
    """
    tmm = model.tmm
    unit = tmm.add_submodel("unit")
    numbers = [int(n) for n in tmm.nodes.node_numbers_sm()[0]]
    for number in numbers:
        old = tmm.nodes.get_node_from_node_num(number)
        boundary = old.type == pm.NodeType.BOUNDARY
        tmm.add_node(_node(number, old.T, boundary=boundary, capacity=old.C), submodel=unit)
    first, second, values, *_ = tmm.conductive_couplings.to_arrays_sm()
    for n1, n2, value in zip(first, second, values, strict=True):
        tmm.conductive_couplings.add_coupling(
            int(n1), int(n2), float(value), submodel_1=unit, submodel_2=unit
        )
    model.parameters.add_parameter("twin", scale)
    for formula in tmm.formulas.formulas:
        target = formula.entity.string_representation()
        text = formula.parameter_dependencies[0]
        if target.startswith("GL("):
            n1, n2 = target[3:-1].split(",")
            tmm.formulas.add_formula(f"GL(unit:{n1.strip()}, unit:{n2.strip()})", text)
        elif target.startswith("QI"):
            tmm.formulas.add_formula(f"QI:unit:{target[2:]}", f"twin * {text}")
        else:
            tmm.formulas.add_formula(f"C:unit:{target[1:]}", text)
    tmm.formulas.apply_formulas()
    return model
