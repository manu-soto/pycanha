"""Control constants of an ESATAN analysis file that the reader needs to know.

ESATAN-TMS defines them whether or not a file sets them in a ``$CONTROL``
section of ``$CONSTANTS``; these are its defaults.
"""

from __future__ import annotations

from typing import Final

__all__ = ["DEFAULTS", "STEFAN", "TABS"]

#: Added to a written temperature to make it absolute: by default a file
#: writes its temperatures in degrees Celsius.
TABS: Final[float] = 273.15

#: The Stefan-Boltzmann constant of ESATAN-TMS, which differs from the
#: CODATA value pycanha uses in the fourth digit.
STEFAN: Final[float] = 5.6686e-8

#: Every control constant above by name.
DEFAULTS: Final[dict[str, float]] = {"TABS": TABS, "STEFAN": STEFAN}
