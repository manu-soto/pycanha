"""Scenarios: a mission, the operating modes of the spacecraft and when each one is on.

An :class:`OperatingMode` is what the equipment dissipates while it is on; a
:class:`ModeChange` switches to one at a time or at an eclipse. A
:class:`Scenario` joins them to a :class:`~pycanha.orbit.Mission` and the
positions to evaluate it at, writes the dissipations into a thermal model and
is saved whole in one file::

    from pycanha import orbit as orb
    from pycanha import scenario as sc

    hot = sc.Scenario(
        name="hot",
        mission=mission,
        anomalies=orb.grid(0.0, 360.0, step=5.0),
        modes=[
            sc.OperatingMode("science", {12: 30.0, "panel:5": "p_radio / 2"}),
            sc.OperatingMode("safe", {12: 4.0}),
        ],
        start="science",
        changes=[
            sc.ModeChange("safe", event="umbra_entry"),
            sc.ModeChange("science", event="umbra_exit", delay=600.0),
        ],
    )
    hot.write(model)
    hot.save("hot.json")
    hot = sc.Scenario.load("hot.json")

In the model each mode is a table of time, ``mode_science``, that is 1 while
the mode is on and 0 otherwise, and the ``QI`` of each node a formula of them::

    QI12 = modes_power_factor * (mode_science(time) * (30) + mode_safe(time) * (4))

Any other formula may call the tables too, for a conductor that changes with
the mode. ``modes_power_factor`` is a parameter, 1 unless the user changes it,
that scales every dissipation: a margin, or an uncertainty to sample.

The tables of the modes and the formulas of a ``QI`` that read both
``modes_power_factor`` and one of them belong to the scenario: the next
:meth:`Scenario.write` and :func:`remove_modes` take them out. The parameter
``modes_written`` keeps the names of the tables.
"""

from __future__ import annotations

from .modes import POWER_FACTOR, ModeChange, ModeTables, OperatingMode, remove_modes
from .scenario import Scenario

__all__ = [
    "POWER_FACTOR",
    "ModeChange",
    "ModeTables",
    "OperatingMode",
    "Scenario",
    "remove_modes",
]
