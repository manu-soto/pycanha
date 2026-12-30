"""Density, conductivity and specific heat, each with its source."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from numpy.polynomial.polynomial import polyval

from pycanha.gmm import BulkMaterial
from pycanha.tmm import LookupTable1D

from . import _library as lib

if TYPE_CHECKING:
    from pycanha_core.parameters import Parameters

#: What a unit of the sources is in SI. The calorie is the thermochemical one.
_SI: Final = {
    "g/cm3": 1000.0,
    "W/(m K)": 1.0,
    "W/(cm K)": 100.0,
    "cal/(cm s K)": 418.4,
    "J/(kg K)": 1.0,
    "cal/(g K)": 4184.0,
}
#: Points of a table made from a curve. They are spaced as the logarithm of the
#: temperature, which leaves the interpolation within 0.1 % of the curve.
_POINTS = 300


@dataclass(frozen=True)
class Value:
    """One number, as its source prints it."""

    number: float
    unit: str
    #: The temperature the source gives it at, in the source's words.
    at: str
    source: lib.Source
    #: Where in the source.
    where: str
    note: str = ""

    def __call__(self, temperature: float) -> float:
        """The value in SI units, the same at every temperature."""
        del temperature
        return self.number * _SI[self.unit]

    def __str__(self) -> str:
        note = f"; {self.note}" if self.note else ""
        return (
            f"{self.number:g} {self.unit} at {self.at}{note} [{self.source.report}, {self.where}]"
        )


@dataclass(frozen=True)
class Curve:
    """A curve of the temperature [K], with the coefficients its source prints.

    With x = log10(T), and a, b, c... the coefficients in order:

    * ``log``: log10(y) = a + b x + c x^2 + ...
    * ``quotient``: log10(y) = (a + c T^0.5 + e T + g T^1.5 + i T^2) /
      (1 + b T^0.5 + d T + f T^1.5 + h T^2)
    * ``linear``: y = a + b T
    """

    form: Literal["log", "quotient", "linear"]
    coefficients: tuple[float, ...]
    unit: str
    #: The range [K] of the curve; there is no value outside it.
    lowest: float
    highest: float
    source: lib.Source
    where: str
    #: How far the measurements are from the curve at most [%], where the source says it.
    error: float | None = None

    def __call__(self, temperature: float) -> float:
        """The value in SI units at a temperature [K] of the range."""
        if not self.lowest <= temperature <= self.highest:
            raise ValueError(
                f"{temperature} K is outside the {self.lowest:g}-{self.highest:g} K of {self.where}"
            )
        c = self.coefficients
        if self.form == "linear":
            value = c[0] + c[1] * temperature
        elif self.form == "log":
            value = 10.0 ** float(polyval(np.log10(temperature), c))
        else:
            root = temperature**0.5
            value = 10.0 ** float(polyval(root, c[::2]) / polyval(root, (1.0, *c[1::2])))
        return value * _SI[self.unit]

    def table(self) -> LookupTable1D:
        """The curve as a table of SI values, which holds its ends beyond the range."""
        temperatures = np.geomspace(self.lowest, self.highest, _POINTS)
        return LookupTable1D(temperatures, np.array([self(float(t)) for t in temperatures]))

    def __str__(self) -> str:
        error = "" if self.error is None else f" within {self.error:g} %"
        return (
            f"curve of {self.lowest:g}-{self.highest:g} K{error} "
            f"[{self.source.report}, {self.where}]"
        )


@dataclass(frozen=True)
class Bulk:
    """The bulk properties of a material."""

    name: str
    description: str
    #: None where no public source was found.
    density: Value | None
    conductivity: Value | Curve
    specific_heat: Value | Curve

    def material(
        self,
        temperature: float = 300.0,
        *,
        density: float | None = None,
        parameters: Parameters | None = None,
    ) -> BulkMaterial:
        """The material for a geometry, with its properties at a temperature [K].

        A property with a single value has it at every temperature.

        With ``parameters``, those of the model (``tm.parameters``), the
        properties that have a curve are added there as tables, ``k_<name>`` and
        ``cp_<name>``, and the conduction build follows them. ``density``
        [kg/m3] takes the place of the density of the library, and is needed
        where the library has none.
        """
        if density is None:
            if self.density is None:
                raise ValueError(f"the library has no density for {self.name}: give one")
            density = self.density(temperature)
        material = BulkMaterial(
            self.name, density, self.conductivity(temperature), self.specific_heat(temperature)
        )
        if parameters is not None:
            tables = {
                name: curve.table()
                for name, curve in (
                    (f"k_{self.name}", self.conductivity),
                    (f"cp_{self.name}", self.specific_heat),
                )
                if isinstance(curve, Curve)
            }
            _add(parameters, tables)
            if isinstance(self.conductivity, Curve):
                material.conductivity_table = f"k_{self.name}"
            if isinstance(self.specific_heat, Curve):
                material.specific_heat_table = f"cp_{self.name}"
        return material

    def __str__(self) -> str:
        density = self.density or "none found"
        return (
            f"{self.description}\n    density: {density}\n"
            f"    conductivity: {self.conductivity}\n    specific heat: {self.specific_heat}"
        )


def _add(parameters: Parameters, tables: dict[str, LookupTable1D]) -> None:
    """Add the tables that are not there yet; one of the user is never replaced."""
    missing = [name for name in tables if not parameters.has_table(name)]
    for name in tables.keys() - missing:
        held = parameters.table(name).lookup_table
        if not (np.array_equal(held.x, tables[name].x) and np.array_equal(held.y, tables[name].y)):
            raise ValueError(f"the model already has another table {name}")
    for name in missing:
        parameters.add_table(name, tables[name])


_ABSTRACT = "tabular abstract, p. iv"
_ROOM = "room temperature"
_UNKNOWN = "a temperature not given"
_K, _CP = "W/(m K)", "J/(kg K)"
_CAL_K, _CAL_CP = "cal/(cm s K)", "cal/(g K)"


def _density(number: float, at: str, source: lib.Source, where: str, note: str = "") -> Value:
    return Value(number, "g/cm3", at, source, where, note)


def _nist(unit: str, where: str, lowest: float, error: float, coefficients: str) -> Curve:
    """A curve of the NIST pages, in the form most of them have; all end at 300 K."""
    numbers = tuple(map(float, coefficients.split()))
    return Curve("log", numbers, unit, lowest, 300.0, lib.CRYOGENIC, where, error)


def _argonne(unit: str, where: str, constant: float, slope: float) -> Curve:
    return Curve("linear", (constant, slope), unit, 300.0, 1000.0, lib.STEELS, where)


# NIST gives one conductivity for 304, 304L and 316.
_STEEL_K = "-1.4087 1.3982 0.2543 -0.6260 0.2334 0.4256 -0.4658 0.1650 -0.0199"
_G10_CP = _nist(
    _CP,
    "G-10 CR, specific heat",
    4.0,
    2.0,
    "-2.4083 7.6006 -8.2982 7.3301 -4.2386 1.4294 -0.24396 0.015236",
)

_BULKS = (
    Bulk(
        "aluminium_2014_t6",
        "Aluminium alloy 2014-T6",
        _density(2.80, _ROOM, lib.AL_2014, _ABSTRACT),
        Value(0.37, _CAL_K, _UNKNOWN, lib.AL_2014, _ABSTRACT),
        Value(0.23, _CAL_CP, "100 degC", lib.AL_2014, _ABSTRACT),
    ),
    Bulk(
        "aluminium_6061_t6",
        "Aluminium alloy 6061-T6",
        _density(2.70, "20 degC", lib.AL_6061, _ABSTRACT),
        _nist(
            _K,
            "6061-T6 aluminum, thermal conductivity",
            4.0,
            0.5,
            "0.07918 1.0957 -0.07277 0.08084 0.02803 -0.09464 0.04179 -0.00571",
        ),
        _nist(
            _CP,
            "6061-T6 aluminum, specific heat",
            4.0,
            5.0,
            "46.6467 -314.292 866.662 -1298.3 1162.27 -637.795 210.351 -38.3094 2.96344",
        ),
    ),
    Bulk(
        "aluminium_7075_t6",
        "Aluminium alloy 7075-T6",
        _density(2.80, _ROOM, lib.AL_7075, _ABSTRACT),
        Value(0.31, _CAL_K, "25 degC", lib.AL_7075, _ABSTRACT),
        Value(0.23, _CAL_CP, "100 degC", lib.AL_7075, _ABSTRACT),
    ),
    Bulk(
        "copper_ofhc",
        "Oxygen-free copper with a residual resistivity ratio of 100",
        _density(8.89, "20 degC", lib.COPPER, "p. 4", "the standard for annealed copper"),
        Curve(
            "quotient",
            (
                *(2.2154, -0.47461, -0.88068, 0.13871, 0.29505),
                *(-0.02043, -0.04831, 0.001281, 0.003207),
            ),
            _K,
            4.0,
            300.0,
            lib.CRYOGENIC,
            "OFHC copper, thermal conductivity, RRR = 100",
            1.0,
        ),
        _nist(
            _CP,
            "OFHC copper, specific heat",
            4.0,
            10.0,
            "-1.91844 -0.15973 8.61013 -18.996 21.9661 -12.7328 3.54322 -0.3797",
        ),
    ),
    Bulk(
        "g10_cr_normal",
        "Glass-epoxy laminate G-10 CR, conductivity through the plies",
        None,
        _nist(
            _K,
            "G-10 CR, thermal conductivity, normal direction",
            10.0,
            5.0,
            "-4.1236 13.788 -26.068 26.272 -14.663 4.4954 -0.6905 0.0397",
        ),
        _G10_CP,
    ),
    Bulk(
        "g10_cr_warp",
        "Glass-epoxy laminate G-10 CR, conductivity along the warp",
        None,
        _nist(
            _K,
            "G-10 CR, thermal conductivity, warp direction",
            12.0,
            5.0,
            "-2.64827 8.80228 -24.8998 41.1625 -39.8754 23.1778 -7.95635 1.48806 -0.11701",
        ),
        _G10_CP,
    ),
    Bulk(
        "inconel_718",
        "Nickel alloy Inconel 718",
        _density(8.19, _ROOM, lib.INCONEL_718, _ABSTRACT),
        # The measurements end at 275 K; NIST gives the curve up to 300 K.
        _nist(
            _K,
            "Inconel 718, thermal conductivity",
            6.0,
            2.0,
            "-8.28921 39.4470 -83.4353 98.1690 -67.2088 26.7082 -5.7205 0.51115",
        ),
        Value(0.104, _CAL_CP, _UNKNOWN, lib.INCONEL_718, _ABSTRACT),
    ),
    Bulk(
        "kapton",
        "Polyimide film Kapton",
        _density(1.4273, _UNKNOWN, lib.POLYMERS, "table 1, p. 5", "of Kapton H"),
        _nist(
            _K,
            "polyimide (Kapton), thermal conductivity",
            4.0,
            2.0,
            "5.73101 -39.5199 79.9313 -83.8572 50.9157 -17.9835 3.42413 -0.27133",
        ),
        _nist(
            _CP,
            "polyimide (Kapton), specific heat",
            4.0,
            3.0,
            "-1.3684 0.65892 2.8719 0.42651 -3.0088 1.9558 -0.51998 0.051574",
        ),
    ),
    Bulk(
        "ptfe",
        "Teflon PTFE",
        _density(2.1503, _UNKNOWN, lib.POLYMERS, "table 1, p. 5", "of Chemfilm DF-100"),
        _nist(
            _K,
            "Teflon, thermal conductivity",
            4.0,
            5.0,
            "2.7380 -30.677 89.430 -136.99 124.69 -69.556 23.320 -4.3135 0.33829",
        ),
        _nist(
            _CP,
            "Teflon, specific heat",
            4.0,
            1.5,
            "31.88256 -166.51949 352.01879 -393.44232 259.98072 -104.61429 24.99276"
            " -3.20792 0.16503",
        ),
    ),
    Bulk(
        "steel_301",
        "Stainless steel 301",
        _density(7.91, _ROOM, lib.STEEL_301, _ABSTRACT),
        Value(0.039, _CAL_K, "100 degC", lib.STEEL_301, _ABSTRACT),
        Value(0.12, _CAL_CP, "0-100 degC", lib.STEEL_301, _ABSTRACT),
    ),
    Bulk(
        "steel_304",
        "Stainless steel 304, up to 300 K",
        _density(7.894, "300 K", lib.STEELS, "table 7, p. 14", "of 304L"),
        _nist(_K, "304 stainless, thermal conductivity", 4.0, 2.0, _STEEL_K),
        _nist(
            _CP,
            "304 stainless, specific heat",
            4.0,
            5.0,
            "22.0061 -127.5528 303.647 -381.0098 274.0328 -112.9212 24.7593 -2.239153",
        ),
    ),
    Bulk(
        "steel_304l",
        "Stainless steel 304L, from 300 K",
        _density(7.894, "300 K", lib.STEELS, "table 7, p. 14"),
        _argonne("W/(cm K)", "eq. 28, p. 18", 8.116e-2, 1.618e-4),
        _argonne(_CAL_CP, "eq. 5, p. 2", 0.1122, 3.222e-5),
    ),
    Bulk(
        "steel_316",
        "Stainless steel 316, up to 300 K",
        _density(7.954, "300 K", lib.STEELS, "table 7, p. 14", "of 316L"),
        _nist(_K, "316 stainless, thermal conductivity", 4.0, 2.0, _STEEL_K),
        _nist(
            _CP,
            "316 stainless, specific heat, 50-300 K",
            50.0,
            2.0,
            "-1879.464 3643.198 76.70125 -6176.028 7437.6247 -4305.7217 1382.4627"
            " -237.22704 17.05262",
        ),
    ),
    Bulk(
        "steel_316l",
        "Stainless steel 316L, from 300 K",
        _density(7.954, "300 K", lib.STEELS, "table 7, p. 14"),
        _argonne("W/(cm K)", "eq. 30, p. 19", 9.248e-2, 1.571e-4),
        _argonne(_CAL_CP, "eq. 7, p. 2", 0.1097, 3.174e-5),
    ),
    Bulk(
        "titanium_6al_4v",
        "Titanium alloy Ti-6Al-4V",
        _density(4.424, "20 degC", lib.TI_6AL_4V, _ABSTRACT),
        # The NASA handbook gives less, 0.012 cal/(cm s K) at 20 degC: 5.0 W/(m K).
        _nist(
            _K,
            "Ti-6Al-4V, thermal conductivity",
            23.0,
            2.0,
            "-5107.8774 19240.422 -30789.064 27134.756 -14226.379 4438.2154 -763.07767 55.796592",
        ),
        Value(0.135, _CAL_CP, "20 degC", lib.TI_6AL_4V, _ABSTRACT),
    ),
)
#: The bulk materials, by name.
BULKS: Final = lib.Library({bulk.name: bulk for bulk in _BULKS})
