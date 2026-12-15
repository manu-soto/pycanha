"""ECSS-E-HB-31-03A section 6: typical parameter inaccuracies and equation 6-1.

Source: ECSS-E-HB-31-03A, *Space engineering - Thermal analysis handbook*,
15 November 2016, section 6 "Uncertainty analysis". The values below are the
ones printed in its Table 6-1 (pre-phase A and phase B) and Table 6-2 (phase B
and phase C/D), with the notes printed under each table.

The handbook presents them as a starting point: "for specific cases these
values need to be challenged and additional uncertainties contributions need
to be added". It reads the values of Table 6-2 as roughly a 2-sigma interval,
which is the default ``sigma_level`` of :class:`UncertainParameter`; it gives
no such reading for Table 6-1.

Equation 6-1 combines the specific uncertainties of the sensitivity analysis
into the uncertainty of each key model output:

.. math::

    \\Delta\\phi_i = \\sqrt{\\sum_{j=1}^{n_s} (\\Delta\\phi_{r,j})_i^2} + (\\Delta\\phi_s)_i

where the :math:`(\\Delta\\phi_{r,j})_i` come from the statistical parameters and
:math:`(\\Delta\\phi_s)_i` is the systematic uncertainty, the specific
uncertainties of systematic nature added algebraically (:func:`combine`).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from .parameters import UncertainParameter

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "HANDBOOK",
    "TABLE_6_1",
    "TABLE_6_2",
    "TypicalInaccuracy",
    "combine",
    "typical",
    "uncertain",
]

#: The document the tables and equation 6-1 come from.
HANDBOOK = "ECSS-E-HB-31-03A (15 November 2016)"


@dataclass(frozen=True)
class TypicalInaccuracy:
    """One row of Table 6-1 or Table 6-2 of ECSS-E-HB-31-03A.

    ``plus`` and ``minus`` are the inaccuracy above and below the nominal
    value: fractions of it when ``relative`` (0.5 is the printed "± 50 %"),
    otherwise absolute in ``unit`` (a temperature in degC is the same amount
    in K). ``lower`` and ``upper`` are the physical bounds a value cannot
    leave, used to truncate the Monte Carlo draws.
    """

    key: str
    table: str
    category: str
    parameter: str
    plus: float
    minus: float
    relative: bool
    unit: str
    lower: float | None = None
    upper: float | None = None
    note: str = ""

    @property
    def source(self) -> str:
        """Where the row is printed."""
        return f"{HANDBOOK}, Table {self.table}: {self.parameter}"

    def parameter_for(self, name: str, **overrides: Any) -> UncertainParameter:
        """An :class:`UncertainParameter` on model parameter ``name`` with this range.

        Any field of :class:`UncertainParameter` can be given to change the
        row's value (``group``, ``nature``, ``reciprocal``, ``distribution``...).
        """
        fields: dict[str, Any] = {
            "plus": self.plus,
            "minus": self.minus,
            "relative": self.relative,
            "lower": self.lower,
            "upper": self.upper,
            "note": self.source,
        }
        fields.update(overrides)
        return UncertainParameter(name, **fields)


def _row(
    key: str,
    table: str,
    category: str,
    parameter: str,
    amount: float,
    *,
    relative: bool,
    unit: str,
    minus: float | None = None,
    lower: float | None = None,
    upper: float | None = None,
    note: str = "",
) -> tuple[str, TypicalInaccuracy]:
    return key, TypicalInaccuracy(
        key=key,
        table=table,
        category=category,
        parameter=parameter,
        plus=amount,
        minus=amount if minus is None else minus,
        relative=relative,
        unit=unit,
        lower=lower,
        upper=upper,
        note=note,
    )


_MLI_6_1 = "For very complex MLI an inaccuracy of +100 %, -50 % can be considered (note [1])."
_MLI_6_2 = "For very complex MLI an inaccuracy of +75 %, -50 % can be considered (note [3])."
_ENV = (
    "For Earth orbits. For interplanetary missions and surface missions (Mars, the Moon) "
    "different uncertainties are needed, derived case by case (note [1])."
)
_CONTACT = (
    "Printed for a contact resistance: for a parameter that is the conductance, "
    "pass reciprocal=True."
)
_TEST = (
    "Covers uncertainties of the test set-up, for example heat leaks via harness or "
    "missing appendages; reviewed case by case (note [2])."
)

#: Table 6-1, typical parameter inaccuracies (pre-phase A and phase B).
TABLE_6_1: Mapping[str, TypicalInaccuracy] = MappingProxyType(
    dict(
        (
            _row(
                "mli",
                "6-1",
                "",
                "Effective MLI performance (both radiative and conductive)",
                0.50,
                relative=True,
                unit="%",
                lower=0.0,
                note=_MLI_6_1,
            ),
            _row(
                "mli_very_complex",
                "6-1",
                "",
                "Effective MLI performance, very complex MLI (note [1])",
                1.00,
                minus=0.50,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "external_radiative_couplings",
                "6-1",
                "",
                "External radiative couplings",
                0.20,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "internal_radiative_couplings",
                "6-1",
                "",
                "Internal radiative couplings",
                0.10,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "linear_couplings",
                "6-1",
                "",
                "Linear couplings",
                0.50,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "external_heat_loads",
                "6-1",
                "",
                "External heat loads",
                0.20,
                relative=True,
                unit="%",
            ),
            _row(
                "internal_heat_loads_large",
                "6-1",
                "",
                "Internal heat loads (large values)",
                0.20,
                relative=True,
                unit="%",
            ),
            _row(
                "internal_heat_loads_small",
                "6-1",
                "",
                "Internal heat loads (small values)",
                0.40,
                relative=True,
                unit="%",
            ),
        )
    )
)

_E, _P, _G, _T = "Environmental", "Physical", "Geometrical", "Test facility"

#: Table 6-2, typical parameter inaccuracies (phase B and phase C/D).
TABLE_6_2: Mapping[str, TypicalInaccuracy] = MappingProxyType(
    dict(
        (
            _row(
                "solar_intensity",
                "6-2",
                _E,
                "Solar intensity",
                21.0,
                relative=False,
                unit="W/m2",
                note=_ENV,
            ),
            _row(
                "earth_radiation",
                "6-2",
                _E,
                "Earth radiation",
                65.0,
                relative=False,
                unit="W/m2",
                note=_ENV,
            ),
            _row(
                "albedo_factor",
                "6-2",
                _E,
                "Albedo factor",
                0.1,
                relative=False,
                unit="",
                lower=0.0,
                upper=1.0,
                note=_ENV,
            ),
            _row(
                "absorptivity",
                "6-2",
                _P,
                "Absorptivity",
                0.1,
                relative=False,
                unit="",
                lower=0.0,
                upper=1.0,
            ),
            _row(
                "absorptivity_low",
                "6-2",
                _P,
                "Absorptivity (<0,2)",
                0.03,
                relative=False,
                unit="",
                lower=0.0,
                upper=1.0,
            ),
            _row(
                "emissivity",
                "6-2",
                _P,
                "Emissivity",
                0.03,
                relative=False,
                unit="",
                lower=0.0,
                upper=1.0,
            ),
            _row(
                "emissivity_low",
                "6-2",
                _P,
                "Emissivity (< 0,2)",
                0.02,
                relative=False,
                unit="",
                lower=0.0,
                upper=1.0,
            ),
            _row(
                "specularity_ratio",
                "6-2",
                _P,
                "Specularity ratio",
                0.50,
                relative=True,
                unit="%",
                lower=0.0,
                upper=1.0,
            ),
            _row(
                "radiating_area",
                "6-2",
                _P,
                "Radiating area (effective)",
                0.05,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "mli",
                "6-2",
                _P,
                "Effective MLI performance (both radiative and conductive)",
                0.50,
                relative=True,
                unit="%",
                lower=0.0,
                note=_MLI_6_2,
            ),
            _row(
                "mli_very_complex",
                "6-2",
                _P,
                "Effective MLI performance, very complex MLI (note [3])",
                0.75,
                minus=0.50,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "conductivity_homogeneous",
                "6-2",
                _P,
                "Thermal conductivity (homogeneous materials)",
                0.10,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "conductivity_composite",
                "6-2",
                _P,
                "Thermal conductivity (composites)",
                0.30,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "contact_by_similarity",
                "6-2",
                _P,
                "Contact resistance unit-structure (by similarity)",
                0.50,
                relative=True,
                unit="%",
                lower=0.0,
                note=_CONTACT,
            ),
            _row(
                "contact_tested",
                "6-2",
                _P,
                "Contact resistance for units supported by conductance tests",
                0.25,
                relative=True,
                unit="%",
                lower=0.0,
                note=_CONTACT,
            ),
            _row(
                "dissipation_small",
                "6-2",
                _P,
                "Dissipation (for absolute value <10 W)",
                0.10,
                relative=True,
                unit="%",
            ),
            _row(
                "dissipation_large",
                "6-2",
                _P,
                "Dissipation (for absolute value >10 W)",
                0.05,
                relative=True,
                unit="%",
            ),
            _row(
                "capacity_equipment",
                "6-2",
                _P,
                "Thermal capacity (equipment)",
                0.25,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "capacity_structure",
                "6-2",
                _P,
                "Thermal capacity (structures)",
                0.15,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "view_factor_simple",
                "6-2",
                _G,
                "Shape (view) factors (simple geometry)",
                0.10,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "view_factor_complex",
                "6-2",
                _G,
                "Shape (view) factors (complex geometry)",
                0.50,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "chamber_wall_temperature",
                "6-2",
                _T,
                "Chamber wall temperature",
                10.0,
                relative=False,
                unit="degC",
            ),
            _row(
                "chamber_wall_emittance",
                "6-2",
                _T,
                "Chamber wall emittance",
                0.03,
                relative=False,
                unit="",
                lower=0.0,
                upper=1.0,
            ),
            _row(
                "test_adaptor_temperature",
                "6-2",
                _T,
                "Test adaptor temperature",
                2.0,
                relative=False,
                unit="degC",
            ),
            _row(
                "test_adaptor_conductance",
                "6-2",
                _T,
                "Test adaptor IF conductance",
                0.50,
                relative=True,
                unit="%",
                lower=0.0,
            ),
            _row(
                "solar_simulation",
                "6-2",
                _T,
                "Solar intensity distribution and spectrum",
                0.03,
                relative=True,
                unit="%",
            ),
            _row(
                "test_configuration",
                "6-2",
                _T,
                "Test configuration and hardware",
                0.10,
                relative=True,
                unit="%",
                note=_TEST,
            ),
            _row(
                "sensor_accuracy",
                "6-2",
                _T,
                "Temperature sensor measurement accuracy",
                1.5,
                relative=False,
                unit="degC",
            ),
            _row(
                "sensor_position",
                "6-2",
                _T,
                "Nodal or sensor position error",
                3.0,
                relative=False,
                unit="degC",
            ),
        )
    )
)

_TABLES = {"6-1": TABLE_6_1, "6-2": TABLE_6_2}


def typical(key: str, table: str = "6-2") -> TypicalInaccuracy:
    """The row ``key`` of Table 6-1 or Table 6-2 (the default)."""
    try:
        rows = _TABLES[table]
    except KeyError:
        msg = f"no Table {table!r} in {HANDBOOK}: use '6-1' or '6-2'"
        raise ValueError(msg) from None
    try:
        return rows[key]
    except KeyError:
        msg = f"no row {key!r} in Table {table}; the rows are {sorted(rows)}"
        raise KeyError(msg) from None


def uncertain(name: str, key: str, *, table: str = "6-2", **overrides: Any) -> UncertainParameter:
    """An :class:`UncertainParameter` on model parameter ``name`` with a typical range.

    ``uncertain("eps_radiator", "emissivity")`` is ``eps_radiator`` ± 0.03,
    read as 2 sigma and kept in [0, 1]. Any field of
    :class:`UncertainParameter` given as a keyword changes the row's value.
    """
    return typical(key, table).parameter_for(name, **overrides)


def combine(
    statistical: ArrayLike,
    systematic: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Equation 6-1: the root sum square of the statistical specific uncertainties
    plus the sum of the systematic ones.

    ``statistical`` holds one row per statistical item and ``systematic`` one row
    per systematic item, one column per key model output (or one value per item
    for a single output). The values are the specific uncertainties in one
    direction, as positive amounts.
    """
    r = np.atleast_1d(np.asarray(statistical, dtype=np.float64))
    total = np.sqrt(np.sum(r * r, axis=0)) if r.size else np.zeros(r.shape[1:])
    if systematic is not None:
        s = np.atleast_1d(np.asarray(systematic, dtype=np.float64))
        if s.size:
            total = total + np.sum(s, axis=0)
    return np.asarray(total, dtype=np.float64)
