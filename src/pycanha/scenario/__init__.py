"""Scenarios: a mission, the operating modes of the spacecraft and what to calculate.

An :class:`OperatingMode` is what the equipment dissipates and the
:class:`Thermostat` of each :class:`Heater` while it is on; a
:class:`ModeChange` switches to one at a time or at an eclipse; a
:class:`Calculation` is a steady state, a transient or a periodic state, with
its settings and outputs. A :class:`Scenario` joins them to a
:class:`~pycanha.orbit.Mission` and the positions to evaluate it at, writes the
dissipations into a thermal model, solves it and is saved whole in one file::

    from pycanha import orbit as orb
    from pycanha import scenario as sc

    hot = sc.Scenario(
        name="hot",
        mission=mission,
        anomalies=orb.grid(0.0, 360.0, step=5.0),
        heaters=[sc.Heater("battery", sensors=[20], loads=[20, 21])],
        modes=[
            sc.OperatingMode(
                "science",
                {12: 30.0, "panel:5": "p_radio / 2"},
                heaters={"battery": sc.Thermostat(20.0, on=283.15, off=286.15)},
            ),
            sc.OperatingMode(
                "safe",
                {12: 4.0},
                heaters={"battery": sc.Thermostat(20.0, on=268.15, off=271.15)},
            ),
        ],
        start="science",
        changes=[
            sc.ModeChange("safe", event="umbra_entry"),
            sc.ModeChange("science", event="umbra_exit", delay=600.0),
        ],
        calculations=[
            sc.Calculation("orbit", "transient", {"time_step": 10.0, "output_interval": 60.0}),
        ],
    )
    hot.write(model)
    hot.solve(model)["orbit"].output_model
    hot.save("hot.json")
    hot = sc.Scenario.load("hot.json")

``hot.save("hot.json", model)`` puts the thermal model in the file too, with its
geometry, and :func:`load_model` reads it.

In the model each mode is a table of time, ``mode_science``, that is 1 while
the mode is on and 0 otherwise, and the ``QI`` of each node a formula of them::

    QI12 = modes_power_factor * (mode_science(time) * (30) + mode_safe(time) * (4))

Any other formula may call the tables too, for a conductor that changes with
the mode. ``modes_power_factor`` is a parameter, 1 unless the user changes it,
that scales every dissipation, and no heater: a margin, or an uncertainty to
sample.

Each heater is a native one, ``heater_battery`` in ``model.tmm.heaters``, or one
for each pair of temperatures that its modes give it, ``heater_battery_science``
and ``heater_battery_safe``. Its power is a table of time with the same name,
and it goes into the ``QR`` of its nodes.

The heaters, the tables and the formulas of a ``QI`` that read both
``modes_power_factor`` and the table of a mode belong to the scenario: the next
:meth:`Scenario.write` and :func:`remove_modes` take them out. The parameter
``modes_written`` keeps the names of the tables.
"""

from __future__ import annotations

from .calculations import Calculation
from .heaters import Heater, Thermostat
from .modes import POWER_FACTOR, ModeChange, ModeTables, OperatingMode, remove_modes
from .scenario import Scenario, load_model

__all__ = [
    "POWER_FACTOR",
    "Calculation",
    "Heater",
    "ModeChange",
    "ModeTables",
    "OperatingMode",
    "Scenario",
    "Thermostat",
    "load_model",
    "remove_modes",
]
