:mod:`pycanha.scenario` — Scenarios
===================================

.. currentmodule:: pycanha.scenario

A mission, the operating modes of the spacecraft, its heaters, when each mode is
on and what to calculate, in one object and one file, which may hold the thermal
model too, with its geometry. See :doc:`/user_guide/scenarios`.

.. autoclass:: Scenario
   :members:

.. autoclass:: OperatingMode
   :members:

.. autoclass:: Heater

.. autoclass:: Thermostat

.. autoclass:: ModeChange

.. autoclass:: Calculation
   :members: output_name

.. autoclass:: ModeTables

.. autofunction:: load_model

.. autofunction:: remove_modes

.. autodata:: POWER_FACTOR
