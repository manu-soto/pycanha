:mod:`pycanha.uq` — Uncertainty and sensitivity
================================================

.. currentmodule:: pycanha.uq

Uncertainty and sensitivity analysis of a thermal model after section 6 of
ECSS-E-HB-31-03A, the classical analysis (equation 6-1) and the stochastic one
(Monte Carlo), in plain Python on top of the model's solvers and the
derivatives pycanha-core computes. See :doc:`/user_guide/uncertainty`.

Uncertain parameters
--------------------

.. autoclass:: UncertainParameter
   :members:

.. autoclass:: Distribution
   :members:

.. autoclass:: Nature
   :members:

.. autoclass:: Range
   :members:

Studies
-------

.. autoclass:: SteadyStudy
   :members:
   :inherited-members:

.. autoclass:: TransientStudy
   :members:
   :inherited-members:

Results
-------

.. autoclass:: Kmo
   :members:

.. autoclass:: Sensitivity
   :members:

.. autoclass:: Classical
   :members:

.. autoclass:: Linearity
   :members:

.. autoclass:: MonteCarlo
   :members:

.. autoclass:: SurrogateCheck
   :members:

ECSS-E-HB-31-03A
----------------

.. automodule:: pycanha.uq.ecss
   :members: TypicalInaccuracy, typical, uncertain, combine

.. autodata:: pycanha.uq.ecss.TABLE_6_1
   :no-value:

.. autodata:: pycanha.uq.ecss.TABLE_6_2
   :no-value:
