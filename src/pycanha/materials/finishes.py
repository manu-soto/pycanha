"""Solar absorptance and infrared emittance, new and after an exposure, with their source."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final

from pycanha.gmm import OpticalMaterial

from . import _library as lib

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class Exposure:
    """What a finish went through, and its properties before and after.

    Before is the control the source compares with, which may be another sample.
    """

    conditions: str
    #: Before and after.
    absorptivity_solar: tuple[float, float]
    #: Before and after; None where it was not measured.
    emissivity_ir: tuple[float, float] | None
    source: lib.Source
    where: str
    #: Whether the value after is an estimate of the source, not a measurement.
    estimated: bool = False

    def __str__(self) -> str:
        after = "estimated after" if self.estimated else "after"
        text = "absorptance {:.2f} -> {:.2f}".format(*self.absorptivity_solar)
        if self.emissivity_ir is not None:
            text += ", emittance {:.2f} -> {:.2f}".format(*self.emissivity_ir)
        return f"{text} {after} {self.conditions} [{self.source.report}, {self.where}]"


@dataclass(frozen=True)
class Finish:
    """The thermo-optical properties of a surface, at the beginning of life."""

    name: str
    description: str
    absorptivity_solar: float
    #: None where the source does not give it.
    emissivity_ir: float | None
    #: ``normal``, ``hemispherical`` or ``not stated``: the emittance the source gives.
    emittance: str
    source: lib.Source
    where: str
    exposures: Mapping[str, Exposure] = field(default_factory=dict)

    def material(
        self, exposure: str | None = None, *, emissivity_ir: float | None = None
    ) -> OpticalMaterial:
        """The material for a geometry, at the beginning of life or after an exposure.

        An emittance that was not measured after the exposure stays as it was at
        the beginning of life. ``emissivity_ir`` takes the place of the emittance
        of the library, and is needed where the library has none.
        """
        name = self.name
        absorptivity_solar = self.absorptivity_solar
        library = self.emissivity_ir
        if exposure is not None:
            if exposure not in self.exposures:
                known = ", ".join(self.exposures) or "none"
                raise KeyError(f"{self.name} has no exposure {exposure!r}, only: {known}")
            name = f"{self.name}_{exposure}"
            after = self.exposures[exposure]
            absorptivity_solar = after.absorptivity_solar[1]
            if after.emissivity_ir is not None:
                library = after.emissivity_ir[1]
        if emissivity_ir is None:
            if library is None:
                raise ValueError(f"the library has no emittance for {self.name}: give one")
            emissivity_ir = library
        return OpticalMaterial(name, emissivity_ir, absorptivity_solar)

    def __str__(self) -> str:
        emittance = "none given"
        if self.emissivity_ir is not None:
            emittance = f"{self.emissivity_ir:.2f} ({self.emittance})"
        lines = [
            self.description,
            f"absorptance {self.absorptivity_solar:.2f}, emittance {emittance} "
            f"[{self.source.report}, {self.where}]",
            *(f"{name}: {exposure}" for name, exposure in self.exposures.items()),
        ]
        return "\n    ".join(lines)


_ESH = "equivalent Sun hours"
_LEO = "in low Earth orbit"


def _coating(
    name: str, description: str, absorptance: float, emittance: float, page: int
) -> Finish:
    """A finish of NASA RP-1121, measured on the ground."""
    return Finish(name, description, absorptance, emittance, "normal", lib.COATINGS, f"p. {page}")


def _flown(
    name: str,
    description: str,
    table: str,
    new: tuple[float, float],
    **after: tuple[str, float, float],
) -> Finish:
    """A finish flown outside the space station, with the properties of its control sample."""
    absorptance, emittance = new
    return Finish(
        name,
        description,
        absorptance,
        emittance,
        "not stated",
        lib.MISSE,
        table,
        {
            exposure: Exposure(
                conditions, (absorptance, alpha), (emittance, epsilon), lib.MISSE, table
            )
            for exposure, (conditions, alpha, epsilon) in after.items()
        },
    )


def _also(finish: Finish, **exposures: Exposure) -> Finish:
    """The finish with exposures of another source."""
    return replace(finish, exposures={**finish.exposures, **exposures})


def _scatha(years: int, before: float, after: float, *, estimated: bool = False) -> Exposure:
    """An exposure on a satellite that the source calls relatively free of contamination."""
    conditions = f"{years} year{'s' * (years > 1)} in geosynchronous orbit, clean (SCATHA, 1979)"
    return Exposure(
        conditions, (before, after), None, lib.GEOSTATIONARY, "table 6", estimated=estimated
    )


def _nts(before: float, after: float) -> Exposure:
    """An exposure on a satellite whose contamination darkened even the solar reflectors."""
    conditions = "337 days in geosynchronous orbit, with contamination (NTS, 1977)"
    return Exposure(conditions, (before, after), None, lib.GEOSTATIONARY, "table 5")


def _misse(years: str, sun: int, oxygen: str, side: str) -> str:
    return f"{years} years {_LEO}, {side}: {sun} {_ESH}, {oxygen} O atoms/cm2"


# The trays of MISSE-2 did not all get the same Sun and oxygen.
_RAM = _misse("3.95", 6000, "7.6e21", "ram")
_RAM_ANODIZED = _misse("3.95", 6600, "9e21", "ram")
_WAKE = _misse("3.95", 4900, "1.4e20", "wake")
_WAKE_FILMS = _misse("3.95", 5700, "1e20", "wake")
_RAM_1_YEAR = _misse("1.04", 1750, "1.2e21", "ram")
_RAM_17_MONTHS = _misse("1.45", 2600, "2e21", "ram")
_WAKE_17_MONTHS = _misse("1.45", 1950, "1.2e20", "wake")

_FINISHES = (
    # Metals.
    _coating("aluminium_buffed", "Buffed aluminium", 0.16, 0.03, 11),
    _coating("aluminium_vapor_deposited", "Aluminium vapour-deposited on glass", 0.08, 0.02, 12),
    _coating("gold_electroplated", "Electroplated gold", 0.23, 0.03, 11),
    _coating("gold_vapor_deposited", "Gold vapour-deposited on glass", 0.19, 0.02, 12),
    _coating("silver_vapor_deposited", "Silver vapour-deposited on glass", 0.04, 0.02, 12),
    _coating("steel_polished", "Polished stainless steel", 0.42, 0.11, 11),
    _coating("steel_sandblasted", "Sandblasted stainless steel", 0.58, 0.38, 11),
    _flown(
        "nickel_electroless",
        "Electroless nickel",
        "table 10, p. 15",
        (0.42, 0.09),
        leo_ram=(_RAM_17_MONTHS, 0.41, 0.09),
    ),
    # Conversion coatings and anodizes.
    _flown(
        "chromate_conversion",
        "Chromate conversion coating on aluminium 2219-T851 (Anadite)",
        "table 6, p. 10",
        (0.50, 0.07),
        leo_ram=(_RAM_1_YEAR, 0.51, 0.07),
    ),
    _flown(
        "anodize_sulfuric",
        "Sulphuric acid anodize on aluminium 2219-T851, sealed in deionised water",
        "table 7, p. 12",
        (0.47, 0.86),
        leo_ram=(_RAM_ANODIZED, 0.48, 0.88),
    ),
    _flown(
        "anodize_sulfuric_nickel_acetate",
        "Sulphuric acid anodize sealed in nickel acetate (N1 frame)",
        "table 8, p. 13",
        (0.46, 0.83),
        leo_wake=(_WAKE_FILMS, 0.56, 0.83),
    ),
    _flown(
        "anodize_black",
        "Black-dyed anodize on aluminium 7075 clad with 7072 (AaCron)",
        "table 9, p. 15",
        (0.90, 0.85),
        leo=(_misse("3.95", 6600, "8e21", "MISSE-2"), 0.90, 0.85),
    ),
    _coating("black_chrome", "Black chrome", 0.96, 0.62, 11),
    # Paints.
    _coating("z306", "Black paint Chemglaze Z306", 0.96, 0.91, 7),
    Finish(
        "a276",
        "White paint Hughson (Chemglaze) A-276",
        0.26,
        0.88,
        "normal",
        lib.COATINGS,
        "p. 8",
        {
            "uv_1036_esh": Exposure(
                f"1036 {_ESH} of ultraviolet in the laboratory",
                (0.26, 0.44),
                (0.88, 0.88),
                lib.COATINGS,
                "p. 8",
            )
        },
    ),
    _flown(
        "z93p",
        "White paint Z-93P, zinc oxide in potassium silicate",
        "table 11, p. 16",
        (0.14, 0.91),
        leo_ram=(_RAM, 0.13, 0.90),
        leo_wake=(_WAKE, 0.14, 0.91),
    ),
    _flown(
        "az93",
        "White paint AZ93, zinc oxide in potassium silicate, on aluminium 6061",
        "table 12, p. 17",
        (0.15, 0.92),
        leo_ram=(_RAM, 0.15, 0.92),
    ),
    _flown(
        "yb71p",
        "White paint YB-71P, zinc orthotitanate in potassium silicate",
        "table 13, p. 18",
        (0.12, 0.86),
        leo_ram=(_RAM, 0.11, 0.87),
        leo_wake=(_WAKE, 0.12, 0.87),
    ),
    _flown(
        "s13gp_lo1",
        "White paint S13GP:6N/LO-1, zinc oxide in silicone",
        "table 15, p. 19",
        (0.18, 0.90),
        leo_ram=(_RAM, 0.20, 0.89),
        leo_wake=(_WAKE, 0.34, 0.90),
    ),
    Finish(
        "z93c55",
        "Conductive white paint Z93C55",
        0.14,
        0.94,
        "hemispherical",
        lib.GEOSTATIONARY,
        "table 1",
        {
            "geo_15_years": Exposure(
                "15 years in geostationary orbit; the source gives it as an upper limit for design",
                (0.14, 0.45),
                None,
                lib.GEOSTATIONARY,
                "text",
                estimated=True,
            )
        },
    ),
    # The source also measured the formulation of 1978 in the laboratory: 0.20 when new.
    Finish(
        "ns43g_scatha",
        "Conductive paint NS43G as flown on SCATHA in 1979",
        0.31,
        None,
        "",
        lib.GEOSTATIONARY,
        "table 6",
        {
            "geo_1_year": _scatha(1, 0.31, 0.36),
            "geo_10_years": _scatha(10, 0.31, 0.43),
            "geo_15_years": _scatha(15, 0.31, 0.44, estimated=True),
        },
    ),
    # Films and second-surface mirrors.
    Finish(
        "osr",
        "Optical solar reflector (OSR/CC in the source)",
        0.08,
        None,
        "",
        lib.GEOSTATIONARY,
        "table 6",
        {
            "geo_337_days_contaminated": _nts(0.15, 0.26),
            "geo_1_year": _scatha(1, 0.08, 0.08),
            "geo_10_years": _scatha(10, 0.08, 0.10),
            "geo_15_years": _scatha(15, 0.08, 0.11, estimated=True),
        },
    ),
    _flown(
        "teflon_silver_51um",
        "Teflon of 2 mil (51 um) over silver",
        "table 22, p. 27",
        (0.07, 0.64),
        leo_ram=(_RAM, 0.07, 0.59),
        leo_wake=(_WAKE_FILMS, 0.07, 0.65),
    ),
    _also(
        _flown(
            "teflon_silver_127um",
            "Teflon of 5 mil (127 um) over silver",
            "table 22, p. 27",
            (0.08, 0.78),
            leo_ram=(_RAM, 0.07, 0.77),
            leo_wake=(_WAKE_FILMS, 0.07, 0.79),
        ),
        geo_337_days_contaminated=_nts(0.08, 0.26),
        geo_1_year=_scatha(1, 0.11, 0.16),
        geo_10_years=_scatha(10, 0.11, 0.34),
        geo_15_years=_scatha(15, 0.11, 0.36, estimated=True),
    ),
    _flown(
        "teflon_silver_254um",
        "Teflon of 10 mil (254 um) over silver",
        "table 22, p. 27",
        (0.08, 0.85),
        leo_ram=(_RAM, 0.08, 0.85),
    ),
    _flown(
        "teflon_aluminium_51um",
        "Teflon of 2 mil (51 um) over aluminium",
        "table 21, p. 26",
        (0.12, 0.65),
        leo_ram=(_RAM_17_MONTHS, 0.12, 0.65),
        leo_wake=(_WAKE_17_MONTHS, 0.12, 0.65),
    ),
    _coating("teflon_aluminium_127um", "Teflon of 5 mil (127 um) over aluminium", 0.13, 0.81, 16),
    _coating("kapton_aluminium_13um", "Kapton of 0.5 mil (13 um) over aluminium", 0.34, 0.55, 15),
    _coating("kapton_aluminium_25um", "Kapton of 1 mil (25 um) over aluminium", 0.38, 0.67, 15),
    _coating("kapton_aluminium_51um", "Kapton of 2 mil (51 um) over aluminium", 0.41, 0.75, 15),
    _coating("kapton_aluminium_127um", "Kapton of 5 mil (127 um) over aluminium", 0.46, 0.86, 15),
    _flown(
        "kapton_ito",
        "Kapton with indium tin oxide of 1500 ohm per square, of a thickness not given",
        "table 24, p. 28",
        (0.40, 0.79),
        leo_wake=(_misse("1.49", 2000, "2.9e20", "wake"), 0.40, 0.79),
    ),
    _flown(
        "beta_cloth_aluminized",
        "Aluminized beta cloth of the space station",
        "table 17, p. 22",
        (0.34, 0.89),
        leo_ram=(_RAM, 0.37, 0.89),
        leo_wake=(_WAKE_FILMS, 0.38, 0.89),
    ),
)
#: The finishes, by name.
FINISHES: Final = lib.Library({finish.name: finish for finish in _FINISHES})
