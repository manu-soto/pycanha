"""A radiative case's mission: what ``DEFINE_MISSION`` sets, and the orbit it gives.

``DEFINE_MISSION`` sets the Sun-planet system, the orbit, the positions, the
attitude and the planet's radiation of a radiative case, each argument an
attribute over the defaults, as the case's other procedures do.  A
:class:`MissionSpec` holds those attributes as the file left them, with the
property tables the Euler angles named copied at the call (a property is not
bound: redefining it later does not change the case).

:meth:`MissionSpec.to_mission` is the one bridge to :mod:`pycanha.orbit`.  It
builds the :class:`~pycanha.orbit.Mission` and the positions of the case
(:class:`PositionSpec`).  Two profiles:

* ``parity="esatan"`` (default) takes the source tool's conventions where they
  differ from the physical model: the Stefan-Boltzmann constant
  5.6686e-8 for the computed solar constant, the rays of sunlight drawn from
  1.4959787e11 m along the planet-to-Sun line whatever the Sun's distance, and
  the Sun's centre for the shadow;
* ``parity="physical"``: the CODATA constant, the rays from the Sun's centre,
  and the penumbra.

The mission clock is the case's: the first position is at ``init_time``, Euler
rates and the Sun's precession count from it.  Missions this module cannot
build are refused by name (:data:`REFUSALS`); a refused mission has no
:class:`~pycanha.orbit.Mission`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from ..lang.signatures import ArgType, Param, Signature

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    import numpy as np
    from numpy.typing import NDArray

    from pycanha import orbit as orb

    from ..lang.signatures import Bound
    from .specs import AttributeValue, PropertySpec

__all__ = [
    "DEFINE_MISSION",
    "MISSION_ATTRIBUTES",
    "MISSION_DEFAULTS",
    "PARITY_LIGHT_DISTANCE",
    "PARITY_STEFAN_BOLTZMANN",
    "REFUSALS",
    "MissionNotReadError",
    "MissionSpec",
    "PositionSpec",
    "refusals",
]

#: The Stefan-Boltzmann constant the source tool computes the solar constant with.
PARITY_STEFAN_BOLTZMANN = 5.6686e-8

#: The distance [m], along the planet-to-Sun line, the source tool draws the
#: rays of sunlight from when the mission does not override it.
PARITY_LIGHT_DISTANCE = 1.4959787e11

_REAL = ArgType.REAL
_STRING = ArgType.STRING
_LOGICAL = ArgType.LOGICAL
_INTEGER = ArgType.INTEGER

_DIRECTIONS = (
    "NADIR",
    "ZENITH",
    "TRUE_SUN",
    "ANTI_TRUE_SUN",
    "CELESTIAL_BODY",
    "GENERAL",
    "VELOCITY",
    "ANTI_VELOCITY",
    "NORMAL_TO_ORBIT",
    "ANTI_NORMAL_TO_ORBIT",
)


#: The planets and moons the format names.
_PLANETS = ("Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Other")
_MOONS = ("Luna", "Phobos", "Callisto", "Europa", "Ganymede", "Io", "Enceladus", "Titan")


def _p(
    name: str,
    kind: ArgType,
    *choices: str,
    aliases: tuple[str, ...] = (),
    deprecated: bool = False,
) -> Param:
    return Param(name=name, type=kind, choices=choices, aliases=aliases, deprecated=deprecated)


DEFINE_MISSION = Signature(
    "DEFINE_MISSION",
    (
        Param(name="radiative_case", type=ArgType.SYMBOL, required=True, kinds=("RADIATIVE_CASE",)),
        _p("orbit_centre", _STRING, "PLANET", "SUN", "MOON"),
        _p("start_date", _STRING),
        _p("celestial_body_positioning", _STRING, "USER", "INTRINSIC"),
        _p("planet_name", _STRING, *_PLANETS),
        _p("planet_radius", _REAL),
        _p("moon_name", _STRING, *_MOONS),
        _p("moon_radius", _REAL),
        _p("sun_distance", _REAL),
        _p("sun_radius", _REAL),
        _p("sun_alpha", _REAL),
        _p("solar_decln", _REAL),
        _p("orbital_precession", _REAL),
        _p("gc", _REAL),
        _p("omega", _REAL),
        _p("incln", _REAL),
        _p("alpha", _REAL),
        _p("alt_p", _REAL),
        _p("alt_a", _REAL),
        _p(
            "position_method",
            _STRING,
            "ANGLE",
            "ANOMALIES",
            "TIME_GAP",
            "TIMES",
            "POSITION_VELOCITY",
            "POSITION_ORIENTATION",
        ),
        _p("init_time", _REAL),
        _p("init_anomaly", _REAL),
        _p("final_anomaly", _REAL),
        _p("angle_gap", _REAL),
        _p("orbit_anomalies", ArgType.REALS),
        _p("time_gap", _REAL),
        _p("times", ArgType.REALS),
        _p("eclipse_points", _LOGICAL),
        _p("eclipse_offset", _REAL),
        _p("latitude", _REAL),
        _p("longitude", _REAL),
        _p("azimuth", _REAL),
        Param(name="ephemeris_data", type=ArgType.MATRIX, columns=7),
        _p("day_period", _REAL),
        _p(
            "orientation",
            _STRING,
            "POINTING",
            "PLANET_ORIENTED",
            "SUN_ORIENTED",
            "TRUE_SUN_ORIENTED",
            "TRANSFER_ORIENTED",
        ),
        _p("primary_vector", ArgType.VECTOR),
        _p("primary_direction", _STRING, *_DIRECTIONS),
        _p("primary_pointing_cel_body_name", _STRING),
        _p("primary_gen_vector", ArgType.VECTOR),
        _p("second_vector", ArgType.VECTOR),
        _p("second_direction", _STRING, *_DIRECTIONS),
        _p("second_pointing_cel_body_name", _STRING),
        _p("second_gen_vector", ArgType.VECTOR),
        _p("init_phi", ArgType.REAL_OR_PROPERTY),
        _p("init_psi", ArgType.REAL_OR_PROPERTY),
        _p("init_omega", ArgType.REAL_OR_PROPERTY),
        _p("phi_rot_rate", _REAL),
        _p("psi_rot_rate", _REAL),
        _p("omega_rot_rate", _REAL),
        _p("euler_order", _STRING),
        _p("init_offset", _REAL),
        _p("rotation_rate", _REAL),
        _p("spinning_craft", _LOGICAL),
        _p("spin_orientations", _INTEGER),
        _p("spin", ArgType.VECTOR),
        _p("prop_env", _STRING),
        _p("sun_temperature", _REAL),
        _p("solar_const_override", _REAL),
        _p("sun_size_finite", _LOGICAL),
        _p("sun_distance_override", _REAL, aliases=("sun_distance_overide",)),
        _p("planet_temperature_method", _STRING, "UNIFORM", "MATRIX", "CALCULATED"),
        _p("planet_temperature", _REAL),
        Param(name="planet_temperature_distribution", type=ArgType.MATRIX),
        _p("planet_temperature_interpolate", _LOGICAL, aliases=("interpolate_temps",)),
        _p("rotate_planet_temperature", _LOGICAL),
        _p("planet_temp_offset_lat", _REAL),
        _p("planet_temp_offset_long", _REAL),
        _p("planet_num_lat_steps", _INTEGER),
        _p("planet_num_long_steps", _INTEGER),
        _p("planet_solar_absorptivity", _REAL),
        _p("planet_minimum_temperatures", ArgType.REALS),
        _p("planet_infra_red_emissivity", _REAL),
        _p("planet_albedo_method", _STRING, "UNIFORM", "MATRIX"),
        _p("planet_albedo", _REAL, aliases=("albedo_reflect_coeff",)),
        Param(name="planet_albedo_distribution", type=ArgType.MATRIX),
        _p("planet_albedo_interpolate", _LOGICAL, aliases=("interpolate_planet_albedo",)),
        _p("rotate_planet_albedo", _LOGICAL),
        _p("planet_albedo_offset_lat", _REAL),
        _p("planet_albedo_offset_long", _REAL),
        _p("moon_temperature_method", _STRING, "UNIFORM", "MATRIX", "CALCULATED"),
        _p("moon_temperature", _REAL),
        Param(name="moon_temperature_distribution", type=ArgType.MATRIX),
        _p("moon_temperature_interpolate", _LOGICAL),
        _p("moon_temp_offset_lat", _REAL),
        _p("moon_temp_offset_long", _REAL),
        _p("moon_temp_num_lat_steps", _INTEGER),
        _p("moon_temp_num_long_steps", _INTEGER),
        _p("moon_solar_absorptivity", _REAL),
        _p("moon_temperature_minima", ArgType.REALS),
        _p("moon_infra_red_emissivity", _REAL),
        _p("moon_albedo_method", _STRING, "UNIFORM", "MATRIX"),
        _p("moon_albedo", _REAL),
        Param(name="moon_albedo_distribution", type=ArgType.MATRIX),
        _p("moon_albedo_interpolate", _LOGICAL),
        _p("moon_albedo_offset_lat", _REAL),
        _p("moon_albedo_offset_long", _REAL),
        _p("moving_geometry", _LOGICAL, deprecated=True),
        _p("celestial_body_image", _STRING, deprecated=True),
    ),
)

#: What a mission starts from, by argument: the values the source tool stores
#: for a mission defined with its radiative case only.
MISSION_DEFAULTS: Mapping[str, Bound] = MappingProxyType(
    {
        "orbit_centre": "PLANET",
        "celestial_body_positioning": "USER",
        "planet_radius": 6.371e6,
        "sun_distance": 1.4959787e11,
        "sun_radius": 6.9599e8,
        "sun_alpha": 0.0,
        "solar_decln": 0.0,
        "orbital_precession": 0.0,
        "gc": 9.80655,
        "omega": 0.0,
        "incln": 0.0,
        "alpha": 0.0,
        "alt_p": 8.0e5,
        "alt_a": 8.0e5,
        "position_method": "ANGLE",
        "init_time": 0.0,
        "init_anomaly": 0.0,
        "final_anomaly": 360.0,
        "angle_gap": 60.0,
        "eclipse_points": False,
        "eclipse_offset": 0.5,
        "orientation": "PLANET_ORIENTED",
        "primary_vector": (0.0, 0.0, 1.0),
        "primary_direction": "ZENITH",
        "second_vector": (0.0, 1.0, 0.0),
        "second_direction": "NORMAL_TO_ORBIT",
        "primary_gen_vector": (1.0, 0.0, 0.0),
        "second_gen_vector": (0.0, -1.0, 0.0),
        "init_phi": 0.0,
        "init_psi": 0.0,
        "init_omega": 0.0,
        "phi_rot_rate": 0.0,
        "psi_rot_rate": 0.0,
        "omega_rot_rate": 0.0,
        "euler_order": "phi, psi, omega",
        "init_offset": 0.0,
        "rotation_rate": 0.0,
        "spinning_craft": False,
        "spin_orientations": 4,
        "sun_temperature": 5770.0,
        "solar_const_override": 0.0,
        "sun_size_finite": False,
        "sun_distance_override": 0.0,
        "planet_temperature_method": "UNIFORM",
        "planet_temperature": 288.0,
        "planet_temperature_interpolate": False,
        "rotate_planet_temperature": False,
        "planet_temp_offset_lat": 0.0,
        "planet_temp_offset_long": 0.0,
        "planet_num_lat_steps": 37,
        "planet_num_long_steps": 36,
        "planet_solar_absorptivity": 1.0,
        "planet_infra_red_emissivity": 1.0,
        "planet_albedo_method": "UNIFORM",
        "planet_albedo": 0.3,
        "planet_albedo_interpolate": False,
        "rotate_planet_albedo": False,
        "planet_albedo_offset_lat": 0.0,
        "planet_albedo_offset_long": 0.0,
    }
)

#: Attributes of a radiative case that set the mission, and the argument each one is.
MISSION_ATTRIBUTES: Mapping[str, str] = MappingProxyType(
    {
        "ORBIT.ORBIT_CENTRE": "orbit_centre",
        "ORBIT.PLANET_RADIUS": "planet_radius",
        "ORBIT.SUN_RADIUS": "sun_radius",
        "ORBIT.SUN_DISTANCE": "sun_distance",
        "ORBIT.SOLAR_DECLN": "solar_decln",
        "ORBIT.SUN_ALPHA": "sun_alpha",
        "ORBIT.ORBITAL_PRECESSION": "orbital_precession",
        "GC": "gc",
        "POSITION_METHOD": "position_method",
        "ORBIT.OMEGA": "omega",
        "ORBIT.INCLN": "incln",
        "ORBIT.ALPHA": "alpha",
        "ORBIT.ALT_P": "alt_p",
        "ORBIT.ALT_A": "alt_a",
        "ORBIT.INIT_TIME": "init_time",
        "ORBIT.INIT_ANOMALY": "init_anomaly",
        "ORBIT.FINAL_ANOMALY": "final_anomaly",
        "ANGLE_GAP": "angle_gap",
        "ORBIT_ANOMALIES": "orbit_anomalies",
        "TIME_GAP": "time_gap",
        "TIMES": "times",
        "ECLIPSE_POINTS": "eclipse_points",
        "ECLIPSE_OFFSET": "eclipse_offset",
        "EPHEMERIS_DATA": "ephemeris_data",
        "ORBIT.PRIMARY_VECTOR": "primary_vector",
        "ORBIT.PRIMARY_DIRECTION": "primary_direction",
        "ORBIT.SECOND_VECTOR": "second_vector",
        "ORBIT.SECOND_DIRECTION": "second_direction",
        "ORBIT.PRIMARY_GEN_VECTOR": "primary_gen_vector",
        "ORBIT.SECOND_GEN_VECTOR": "second_gen_vector",
        "ORBIT.ORIENTATION": "orientation",
        "ORBIT.INIT_PHI": "init_phi",
        "ORBIT.INIT_PSI": "init_psi",
        "ORBIT.INIT_OMEGA": "init_omega",
        "ORBIT.PHI_ROT_RATE": "phi_rot_rate",
        "ORBIT.PSI_ROT_RATE": "psi_rot_rate",
        "ORBIT.OMEGA_ROT_RATE": "omega_rot_rate",
        "ORBIT.EULER_ANGLES": "euler_order",
        "ORBIT.INIT_OFFSET": "init_offset",
        "ORBIT.ROTATION_RATE": "rotation_rate",
        "SPINNING_CRAFT": "spinning_craft",
        "SPIN_ORIENTATIONS": "spin_orientations",
        "T_SUN": "sun_temperature",
        "SOLAR_CONST_OVERRIDE": "solar_const_override",
        "SUN_SIZE_FINITE": "sun_size_finite",
        "SUN_DISTANCE_OVERRIDE": "sun_distance_override",
        "PLANET_TEMPERATURE_METHOD": "planet_temperature_method",
        "T_PLANET": "planet_temperature",
        "PLANET_TEMPERATURE_DISTRIBUTION": "planet_temperature_distribution",
        "PLANET_NUM_LAT_STEPS": "planet_num_lat_steps",
        "PLANET_NUM_LONG_STEPS": "planet_num_long_steps",
        "PLANET_SOLAR_ABSORPTIVITY": "planet_solar_absorptivity",
        "PLANET_MINIMUM_TEMPERATURES": "planet_minimum_temperatures",
        "INTERPOLATE_TEMPS": "planet_temperature_interpolate",
        "ALBEDO_REFLECT_COEFF": "planet_albedo",
        "PLANET_INFRA_RED_EMISSIVITY": "planet_infra_red_emissivity",
    }
)


@dataclass(frozen=True)
class _Refusal:
    """A mission this module cannot build: the code, the argument and why."""

    code: str
    argument: str
    test: Callable[[Bound | None], bool]
    reason: str
    used_with: tuple[str, str] | None = None
    """The argument, and its value, without which ESATAN-TMS does not look at this one."""

    def met_by(self, attributes: Mapping[str, Bound | None]) -> bool:
        """Whether a mission with these *attributes* is refused."""
        if self.used_with is not None and not _is(self.used_with[1])(
            attributes.get(self.used_with[0])
        ):
            return False
        return self.test(attributes.get(self.argument))

    def looks_at(self, arguments: Collection[str]) -> bool:
        """Whether one of these *arguments* is its own or the one it is used with."""
        return self.argument in arguments or (
            self.used_with is not None and self.used_with[0] in arguments
        )


def _is(*values: str) -> Callable[[Bound | None], bool]:
    return lambda value: isinstance(value, str) and value.upper() in values


def _nonzero(value: Bound | None) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value != 0.0


#: The missions refused, by the argument whose value makes them so.
REFUSALS = (
    _Refusal("ORBIT_CENTRE", "orbit_centre", _is("SUN", "MOON"), "only a planet-centred orbit"),
    _Refusal(
        "BODY_POSITIONING",
        "celestial_body_positioning",
        _is("INTRINSIC"),
        "the Sun is placed from the mission's own values only",
    ),
    _Refusal(
        "POSITION_METHOD",
        "position_method",
        _is("POSITION_ORIENTATION"),
        "positions with orientation angles are not read",
    ),
    _Refusal("ORIENTATION", "orientation", _is("TRANSFER_ORIENTED"), "no transfer orientation"),
    _Refusal(
        "POINTING_DIRECTION",
        "primary_direction",
        _is("CELESTIAL_BODY"),
        "no pointing at a named body",
    ),
    _Refusal(
        "POINTING_DIRECTION",
        "second_direction",
        _is("CELESTIAL_BODY"),
        "no pointing at a named body",
    ),
    _Refusal("SPIN", "spinning_craft", lambda value: value is True, "no spinning craft"),
    _Refusal("SPIN", "rotation_rate", _nonzero, "no rotation about the primary vector"),
    _Refusal("SPIN", "init_offset", _nonzero, "no offset about the primary vector"),
    _Refusal(
        "PLANET_MAP",
        "planet_temperature_method",
        _is("CALCULATED"),
        "the planet's temperature is read as uniform or as a matrix only",
    ),
    _Refusal(
        "ROTATING_MAP",
        "rotate_planet_temperature",
        lambda value: value is True,
        "no map turning with the planet",
        used_with=("planet_temperature_method", "MATRIX"),
    ),
    _Refusal(
        "ROTATING_MAP",
        "rotate_planet_albedo",
        lambda value: value is True,
        "no map turning with the planet",
        used_with=("planet_albedo_method", "MATRIX"),
    ),
)


def refusals(
    attributes: Mapping[str, Bound | None], given: Collection[str] | None = None
) -> list[tuple[str, str, str]]:
    """``(code, argument, reason)`` for every refusal *attributes* meet.

    With *given*, only of the refusals that look at one of those arguments.
    """
    return [
        (refusal.code, refusal.argument, refusal.reason)
        for refusal in REFUSALS
        if refusal.met_by(attributes) and (given is None or refusal.looks_at(given))
    ]


class MissionNotReadError(ValueError):
    """The mission uses something this reader refuses; the message says what and where."""


@dataclass(frozen=True, kw_only=True)
class PositionSpec:
    """Where the case's positions are: anomalies or times on an orbit, or an ephemeris's rows."""

    anomalies: NDArray[np.float64] | None = None
    times: NDArray[np.float64] | None = None
    eclipse_offset: float | None = None

    def timeline(self, mission: orb.Mission) -> orb.Timeline:
        """The mission evaluated at these positions."""
        if self.anomalies is None and self.times is None:
            return mission.timeline()
        return mission.timeline(
            anomalies=self.anomalies, times=self.times, eclipse_offset=self.eclipse_offset
        )


@dataclass(frozen=True, kw_only=True)
class MissionSpec:
    """A mission as its file left it: arguments over the defaults, tables copied at the call."""

    attributes: Mapping[str, AttributeValue]
    """By argument name (``alt_p``), given or defaulted."""
    tables: Mapping[str, PropertySpec] = field(default_factory=dict)
    """The property tables the Euler angles name, as they were at the call."""
    case_init_time: float = 0.0
    """The radiative case's own ``init_time``, used when the mission gives none."""

    def value(self, name: str) -> Bound | None:
        """The value of argument *name*, given or defaulted; None when it has neither."""
        found = self.attributes.get(name)
        return None if found is None else found.value

    def out_of_range(self, arguments: Collection[str]) -> list[tuple[str, float, str]]:
        """``(argument, value, range)`` of the values outside ESATAN-TMS's range.

        Only of those that *arguments* decide: the first anomaly also decides
        the range of the last.  A ``time_gap`` longer than the arc is not
        named: the time of the arc is only known with the whole mission.
        """
        start = self.value("init_anomaly")
        first = start if isinstance(start, float) else 0.0
        slack = 1.0e-9  # -359.8 + 360.0 is a little under 0.2
        ranges: dict[str, tuple[Callable[[float], bool], str]] = {
            "init_anomaly": (lambda value: -360.0 <= value <= 360.0, "-360 to 360"),
            "final_anomaly": (
                lambda value: first - slack <= value <= first + 360.0 + slack,
                f"{first:g} to {first + 360.0:g}",
            ),
            "angle_gap": (lambda value: 0.0 < value <= 360.0, "above 0, up to 360"),
            "time_gap": (lambda value: value > 0.0, "above 0"),
            "planet_albedo": (lambda value: 0.0 <= value <= 1.0, "0 to 1"),
        }
        decided = {*arguments, *(["final_anomaly"] if "init_anomaly" in arguments else [])}
        return [
            (name, value, text)
            for name, (inside, text) in ranges.items()
            if name in decided
            and isinstance(value := self.value(name), float)
            and not inside(value)
        ]

    def refused(self, given: Collection[str] | None = None) -> list[tuple[str, str, str]]:
        """``(code, argument, reason)`` of every refusal this mission meets (:func:`refusals`)."""
        return refusals({name: found.value for name, found in self.attributes.items()}, given)

    def to_mission(
        self, parity: Literal["esatan", "physical"] = "esatan"
    ) -> tuple[orb.Mission, PositionSpec]:
        """The orbit module's mission and the case's positions.

        Raises :class:`MissionNotReadError` naming every refusal (code,
        argument, line) when the mission cannot be built.
        """
        if parity not in ("esatan", "physical"):
            msg = f"parity is 'esatan' or 'physical', got {parity!r}"
            raise ValueError(msg)
        refused = self.refused()
        if refused:
            where = "; ".join(
                f"[ERK_{code}] {argument} at line {self._line(argument)}: {reason}"
                for code, argument, reason in refused
            )
            raise MissionNotReadError(f"the mission is not read: {where}")
        from . import _orbit_bridge  # noqa: PLC0415 -- keeps pycanha.io light

        return _orbit_bridge.build(self, parity)

    def init_time(self) -> float:
        """The time of the first position: the mission's, else the case's."""
        found = self.attributes.get("init_time")
        if found is not None and not found.defaulted and isinstance(found.value, float):
            return found.value
        return self.case_init_time

    def _line(self, argument: str) -> int:
        found = self.attributes.get(argument)
        return 0 if found is None else found.line


def euler_table(
    table: PropertySpec,
) -> NDArray[np.float64] | Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """An Euler angle's table as the orbit module takes it.

    A TIME table, linear, is the (n, 2) rows themselves; a cyclic or step-wise
    table becomes a function of time.
    """
    import numpy as np  # noqa: PLC0415

    rows = np.asarray(table.data.rows(), dtype=np.float64)
    times, values = rows[:, 0], rows[:, 1]
    if table.dependence == "TIME" and table.interpolation == "linear":
        return rows
    # Only a cyclic table repeats: the period of any other is not used.
    period = table.period if table.dependence == "TIME_CYCLIC" else None

    def angle(time: NDArray[np.float64]) -> NDArray[np.float64]:
        t = np.asarray(time, dtype=np.float64)
        if period is not None:
            t = times[0] + np.mod(t - times[0], period)
        if table.interpolation == "step-wise":
            index = np.clip(np.searchsorted(times, t, side="right") - 1, 0, times.size - 1)
            return np.asarray(values[index], dtype=np.float64)
        return np.asarray(np.interp(t, times, values), dtype=np.float64)

    return angle
