"""Control constants of an ESATAN analysis file, as solver settings.

ESATAN-TMS steers its solvers through control constants, set in the
``$CONTROL`` sections of ``$CONSTANTS`` (and in the operations blocks), and
defines TABS and STEFAN whether or not a file sets them.  The reader keeps
every one it reads (:attr:`ESATANReader.control_constants`);
:class:`SolverSettings` names the ones that have a counterpart in pycanha's
solvers, for the caller to apply.  Nothing here changes a solver by itself:
the meaning of a convergence criterion differs between the two programs, and
the analysis file's operations blocks may change these values while solving.
TABS and STEFAN are the exceptions the reader applies to the model: TABS to
the temperatures it reads, STEFAN as the network's Stefan-Boltzmann constant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from pycanha.tmm.thermalnetwork import _STEFAN_BOLTZMANN

__all__ = [
    "CONTROL_NAMES",
    "DEFAULTS",
    "DEFAULT_FORMULA_ITERATIONS",
    "PYCANHA_STEFAN",
    "STEFAN",
    "TABS",
    "SolverSettings",
]

#: pycanha's default Stefan-Boltzmann constant (CODATA 2018), which a network
#: keeps unless it is set.
PYCANHA_STEFAN: Final[float] = _STEFAN_BOLTZMANN

#: Added to a written temperature to make it absolute: by default a file
#: writes its temperatures in degrees Celsius.
TABS: Final[float] = 273.15

#: The Stefan-Boltzmann constant of ESATAN-TMS, which differs from the
#: CODATA value pycanha uses in the fourth digit.
STEFAN: Final[float] = 5.6686e-8

#: Every control constant above by name.
DEFAULTS: Final[dict[str, float]] = {"TABS": TABS, "STEFAN": STEFAN}

#: Control constants named by :class:`SolverSettings`, and what they set.
CONTROL_NAMES: Final[dict[str, str]] = {
    "TABS": "the offset that makes a temperature absolute",
    "STEFAN": "the Stefan-Boltzmann constant of the radiative conductors",
    "RELXCA": "the temperature-change convergence criterion",
    "NLOOP": "the maximum number of iterations",
    "TIMEO": "the start time of a transient",
    "TIMEND": "the end time of a transient",
    "DTIMEI": "the time step of a transient",
    "OUTINT": "the output interval of a transient",
    "METHOD": "when a transient refreshes the temperature-dependent data",
}

#: The Crank-Nicolson iterations after which ESATAN-TMS's default METHOD stops
#: refreshing the temperature-dependent data of a step: it refreshes them at
#: the start of the step and before its first two iterations (measured on our
#: own ESATAN-TMS runs).  METHOD = 2 refreshes them before every iteration (0).
DEFAULT_FORMULA_ITERATIONS: Final[int] = 2


@dataclass(frozen=True)
class SolverSettings:
    """The control constants of a deck that pycanha's solvers have a setting for.

    ``tabs`` and ``stefan`` are ESATAN-TMS's defaults where the deck does not
    set them; the others are ``None`` then.  ``formula_iterations`` is the
    Crank-Nicolson setting of the same name that METHOD stands for in
    ESATAN-TMS's iteration: 0 with METHOD = 2, otherwise
    :data:`DEFAULT_FORMULA_ITERATIONS` (``ESATANReader(tm, solver="esatan")``
    applies it).  ``others`` holds the control constants without a
    counterpart, by name.
    """

    tabs: float = TABS
    stefan: float = STEFAN
    convergence: float | None = None
    max_iterations: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    time_step: float | None = None
    output_interval: float | None = None
    formula_iterations: int = DEFAULT_FORMULA_ITERATIONS
    others: dict[str, float | int | str] = field(default_factory=dict)

    @classmethod
    def from_constants(
        cls, constants: dict[str, float | int | str], method: float | None = None
    ) -> SolverSettings:
        """Sort a deck's control constants into settings.

        ``method`` is a METHOD an operations block assigns, which wins over the
        control constant.
        """

        def real(name: str) -> float | None:
            value = constants.get(name)
            return None if value is None or isinstance(value, str) else float(value)

        tabs, stefan, iterations = real("TABS"), real("STEFAN"), real("NLOOP")
        method = real("METHOD") if method is None else method
        return cls(
            tabs=TABS if tabs is None else tabs,
            stefan=STEFAN if stefan is None else stefan,
            convergence=real("RELXCA"),
            max_iterations=None if iterations is None else int(iterations),
            start_time=real("TIMEO"),
            end_time=real("TIMEND"),
            time_step=real("DTIMEI"),
            output_interval=real("OUTINT"),
            formula_iterations=0 if method == 2 else DEFAULT_FORMULA_ITERATIONS,
            others={k: v for k, v in constants.items() if k not in CONTROL_NAMES},
        )

    def stefan_scale(self) -> float:
        """The deck's STEFAN over pycanha's default constant.

        ESATAN-TMS exchanges ``STEFAN * GR * (T1^4 - T2^4)``, with its default
        STEFAN when the deck does not set one.  The reader makes STEFAN the
        network's constant, so a model it reads needs no scaling; for a network
        that keeps pycanha's default, multiplying every GR by this factor
        reproduces the deck.
        """
        return self.stefan / PYCANHA_STEFAN
