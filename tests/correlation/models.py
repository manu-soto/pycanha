"""Made-up tests whose answer is known, on the networks of tests.uq.models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import pycanha as pc
import pycanha.tmm as pm
from pycanha import correlation as co

from ..uq.models import ONE_THREAD, TB, chain_temperatures, rc_temperature

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: The loads of node 1 and node 2 in each steady case of the chain.
LOADS = {"hot": (10.0, 4.0), "cold": (3.0, 8.0)}
SENSORS = (co.Sensor("A", 1, sigma=0.1), co.Sensor("B", 2, sigma=0.1))


def chain_cases(
    g12: float, g2b: float, noise: NDArray[np.float64] | None = None
) -> list[co.SteadyCase]:
    """What A and B read on a chain with these conductances, from its closed form."""
    if noise is None:
        noise = np.zeros((len(LOADS), 2))
    return [
        co.SteadyCase(
            name,
            dict(zip("AB", chain_temperatures(qa, qb, g12, g2b) + error, strict=True)),
            parameters={"qa": qa, "qb": qb},
        )
        for (name, (qa, qb)), error in zip(LOADS.items(), noise, strict=True)
    ]


def chain_parameters(*, log: bool = False) -> list[co.FitParameter]:
    return [
        co.FitParameter("g12", 0.2, 10.0, log=log),
        co.FitParameter("g2b", 0.2, 10.0, log=log),
    ]


def warm_up(
    times: Sequence[float] | NDArray[np.float64], q: float, g: float, c: float, step: float = 0.5
) -> co.TransientCase:
    """What a sensor reads on the node of the RC network, from its closed form."""
    readings = [rc_temperature(t, q, g, c) for t in times]
    return co.TransientCase("warm-up", times, {"A": readings}, time_step=step, start_time=0.0)


def correlation(
    model: pc.ThermalModel,
    parameters: Sequence[co.FitParameter],
    cases: Sequence[co.SteadyCase | co.TransientCase],
    sensors: Sequence[co.Sensor] = SENSORS,
    **kwargs: object,
) -> co.Correlation:
    return co.Correlation(
        model,
        parameters,
        sensors,
        cases,
        settings=ONE_THREAD,
        **kwargs,  # type: ignore[arg-type]
    )


def hidden_node() -> pc.ThermalModel:
    """Node 1 (10 W) -(ga)- node 3 -(gb)- node 9 (boundary): node 1 only feels ga and gb in
    series. Node 1 also has a capacity, which no steady state feels."""
    model = pc.ThermalModel("hidden")
    tmm = model.tmm
    for number, boundary in ((1, False), (3, False), (9, True)):
        node = pm.Node(number)
        node.T = TB
        if boundary:
            node.type = pm.NodeType.BOUNDARY
        tmm.add_node(node)
    tmm.nodes.set_qi(1, 10.0)
    for name, value in (("ga", 2.0), ("gb", 2.0), ("c", 100.0)):
        model.parameters.add_parameter(name, value)
    tmm.add_conductive_coupling(1, 3, 1.0)
    tmm.add_conductive_coupling(3, 9, 1.0)
    tmm.formulas.add_formula("GL(1,3)", "ga")
    tmm.formulas.add_formula("GL(3,9)", "gb")
    tmm.formulas.add_formula("C1", "c")
    tmm.formulas.apply_formulas()
    return model
