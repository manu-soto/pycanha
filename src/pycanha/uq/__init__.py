"""Uncertainty and sensitivity analysis of a thermal model (ECSS-E-HB-31-03A section 6).

Declare the uncertain parameters of a model - parameters of
``ThermalModel.parameters`` that formulas carry into the network - with their
ranges, then run a study on them::

    from pycanha import uq

    parameters = [
        uq.ecss.uncertain("eps_radiator", "emissivity"),  # +/- 0.03, Table 6-2
        uq.ecss.uncertain("g_unit_1", "contact_by_similarity", reciprocal=True, group="contacts"),
        uq.ecss.uncertain("g_unit_2", "contact_by_similarity", reciprocal=True, group="contacts"),
        uq.UncertainParameter("q_unit", 0.10, relative=True),  # +/- 10 %
    ]
    study = uq.SteadyStudy(model, parameters, outputs=[101, 102])
    classical = study.classical()                     # equation 6-1
    stochastic = study.monte_carlo(10_000, seed=1)    # section 6.4
    rise, fall = stochastic.uncertainty(0.95)

The first-order analyses use the derivatives pycanha-core computes
(``SteadyState.jacobian()``, the ``JacobianPropagation`` transient), so a
sensitivity analysis costs one solve and any number of Monte Carlo draws is
cheap. :meth:`SteadyStudy.linearity` and the ``check`` draws of
:meth:`SteadyStudy.monte_carlo` measure where that first-order response does
not hold; ``method="direct"`` and ``evaluator="direct"`` solve the model for
every point instead.
"""

from __future__ import annotations

from . import ecss
from .ecss import TypicalInaccuracy
from .parameters import Distribution, Nature, Range, UncertainParameter
from .results import Classical, Kmo, Linearity, MonteCarlo, Sensitivity, SurrogateCheck
from .study import SteadyStudy, TransientStudy

__all__ = [
    "Classical",
    "Distribution",
    "Kmo",
    "Linearity",
    "MonteCarlo",
    "Nature",
    "Range",
    "Sensitivity",
    "SteadyStudy",
    "SurrogateCheck",
    "TransientStudy",
    "TypicalInaccuracy",
    "UncertainParameter",
    "ecss",
]
