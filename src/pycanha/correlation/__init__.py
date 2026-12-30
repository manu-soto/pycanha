"""Correlation of a thermal model with a test.

State what was measured and with what uncertainty, which parameters of the model
(``ThermalModel.parameters``) may move and between which bounds, and fit them::

    from pycanha import correlation

    sensors = [
        correlation.Sensor("TC01", 101, sigma=0.2, bias=0.5),
        correlation.Sensor("TC02", {102: 0.7, 103: 0.3}, sigma=0.2, bias=0.5),
    ]
    cases = [
        correlation.SteadyCase("hot", {"TC01": 312.4, "TC02": 305.1}, heat={101: 30.0}),
        correlation.SteadyCase("cold", {"TC01": 268.0, "TC02": 266.3}, heat={101: 5.0}),
    ]
    parameters = [
        correlation.FitParameter("g_strap", 0.1, 5.0, log=True),
        correlation.FitParameter("eps_radiator", 0.75, 0.90),
    ]
    test = correlation.Correlation(model, parameters, sensors, cases)
    print(test.identifiability())   # what these sensors can tell, before any fit
    result = test.fit()
    print(result)                   # the error before and after, and each parameter
    result.apply(model)

The fit is a least squares problem with bounds (``scipy.optimize.least_squares``)
on the error of every reading over its uncertainty, over all the cases at once,
steady and transient. Its derivatives are those pycanha-core computes
(``SteadyState.jacobian()`` and the ``JacobianPropagation`` transient), so an
iteration costs one solve of each case whatever the number of parameters.
"""

from __future__ import annotations

from .correlation import Correlation
from .identifiability import Entangled, Identifiability
from .measurements import Sensor, SteadyCase, TransientCase
from .parameters import FitParameter
from .results import Comparison, CorrelationResult, Errors, FittedParameter

__all__ = [
    "Comparison",
    "Correlation",
    "CorrelationResult",
    "Entangled",
    "Errors",
    "FitParameter",
    "FittedParameter",
    "Identifiability",
    "Sensor",
    "SteadyCase",
    "TransientCase",
]
