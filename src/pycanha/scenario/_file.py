"""Scenarios as JSON text: pycanha's own classes by name, with every field."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from .. import __version__
from .. import orbit as orb
from .calculations import Calculation
from .heaters import Heater, Thermostat
from .modes import ModeChange, OperatingMode

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import UnionType

_FORMAT: Final = "pycanha-scenario"
#: The versions of the format that are read. A file has the second when it has the geometry of its
#: model, which a pycanha that only reads the first would leave out and not say.
_FORMAT_VERSIONS: Final = (1, 2)

#: The classes a file may hold.
_CLASSES: Final[dict[str, type]] = {
    cls.__name__: cls
    for cls in (
        orb.Mission,
        orb.Planet,
        orb.SurfaceMap,
        orb.Sun,
        orb.Keplerian,
        orb.Ephemeris,
        orb.Pointing,
        orb.LocalFrame,
        orb.Euler,
        Heater,
        Thermostat,
        OperatingMode,
        ModeChange,
        Calculation,
    )
}
#: What a file may hold in a field of each of these types.
_PLAIN: Final[dict[str, type | UnionType]] = {"bool": bool, "float": int | float, "str": str}
_ON_ONE_LINE: Final = json.JSONEncoder(allow_nan=False).encode


def write(
    filepath: str | Path, values: Mapping[str, object], model: Mapping[str, Any] | None = None
) -> None:
    """Write ``values`` by name, and ``model``, of numbers, texts, lists and dictionaries."""
    version = _FORMAT_VERSIONS[model is not None and "geometry" in model]
    head = {"format": _FORMAT, "format_version": version, "pycanha_version": __version__}
    saved = head | {name: _encoded(value) for name, value in values.items()}
    if model is not None:
        saved["model"] = model
    text = _text(saved)
    # Beside the file and then in its place, so that one that fails leaves the old file as it was.
    path = Path(filepath).resolve()
    part = path.with_name(f"{path.name}.part")
    try:
        part.write_text(text + "\n", encoding="utf-8")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def _text(value: Any, indent: str = "") -> str:
    """``value`` as JSON: a list of plain values in one line, all else with an item in each."""
    inner = indent + "  "
    if isinstance(value, dict) and value:
        items = [f"{_ON_ONE_LINE(str(name))}: {_text(item, inner)}" for name, item in value.items()]
        first, last = "{}"
    elif isinstance(value, list) and any(isinstance(item, list | dict) for item in value):
        items = [_text(item, inner) for item in value]
        first, last = "[]"
    else:
        return _ON_ONE_LINE(value)
    return f"{first}\n{inner}" + f",\n{inner}".join(items) + f"\n{indent}{last}"


def read(filepath: str | Path, cls: type) -> dict[str, Any]:
    """The values :func:`write` was given, which are fields of ``cls``."""
    saved = _saved(filepath)
    saved.pop("model", None)
    return _checked(cls, {name: _decoded(value) for name, value in saved.items()})


def read_model(filepath: str | Path) -> dict[str, Any]:
    """The model :func:`write` was given."""
    saved = _saved(filepath)
    if "model" not in saved:
        msg = f"{filepath!s} has no thermal model"
        raise ValueError(msg)
    model: dict[str, Any] = saved["model"]
    return model


def _saved(filepath: str | Path) -> dict[str, Any]:
    """What is in the file, without its head."""
    text = Path(filepath).read_text(encoding="utf-8")
    saved = json.loads(text, object_pairs_hook=_without_repeats)
    if not isinstance(saved, dict) or saved.pop("format", None) != _FORMAT:
        msg = f"{filepath!s} is not a pycanha scenario file"
        raise ValueError(msg)
    file_version = saved.pop("format_version", None)
    if file_version not in _FORMAT_VERSIONS:
        known = " and ".join(map(str, _FORMAT_VERSIONS))
        msg = f"{filepath!s} is format version {file_version}; this pycanha reads {known}"
        raise ValueError(msg)
    if file_version == _FORMAT_VERSIONS[1] and "geometry" not in saved.get("model", ()):
        msg = f"{filepath!s} is format version {file_version} and has no geometry in its model"
        raise ValueError(msg)
    saved.pop("pycanha_version", None)
    return saved


def _encoded(value: object) -> Any:
    kind = type(value).__name__
    if _CLASSES.get(kind) is type(value):
        given = {f.name: _encoded(getattr(value, f.name)) for f in fields(cast("Any", value))}
        return {"type": kind, **given}
    if isinstance(value, np.ndarray | np.generic):
        return np.asarray(value).tolist()
    if value is None or isinstance(value, str | int | float):
        return value
    # Not their subclasses, such as a named tuple, which would be read back as plain ones.
    if type(value) is dict:
        return {name: _encoded(item) for name, item in value.items()}
    if type(value) in (list, tuple):
        return [_encoded(item) for item in cast("Sequence[object]", value)]
    msg = f"{value!r} cannot be saved in a scenario: only numbers, tables and pycanha's classes"
    raise TypeError(msg)


def _decoded(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_decoded(item) for item in value)
    if not isinstance(value, dict):
        return value
    given = {name: _decoded(item) for name, item in value.items()}
    # A heater may be called type, and then this is what a mode gives it.
    if not isinstance(given.get("type"), str):
        return given
    kind = given.pop("type")
    if kind not in _CLASSES:
        msg = f"the scenario has a {kind}, which this pycanha does not know"
        raise ValueError(msg)
    return _CLASSES[kind](**_checked(_CLASSES[kind], given))


def _checked(cls: type, given: dict[str, Any]) -> dict[str, Any]:
    """``given``, refused when it is not of ``cls``: a file may have been edited by hand."""
    kinds = {f.name: str(f.type) for f in fields(cls)}
    for name, value in given.items():
        if name not in kinds:
            msg = f"a {cls.__name__} has no {name}; it has {', '.join(kinds)}"
            raise ValueError(msg)
        kind = kinds[name].removesuffix(" | None")
        if value is None and kind != kinds[name]:
            continue
        wanted = _PLAIN.get(kind) or _CLASSES.get(kind)
        if wanted is not None and not (
            # A bool is an int, but no number of a file.
            isinstance(value, wanted) and isinstance(value, bool) == (wanted is bool)
        ):
            msg = f"the {name} of a {cls.__name__} is a {kinds[name]}, got {value!r}"
            raise ValueError(msg)
    return given


def _without_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    given = dict(pairs)
    if len(given) != len(pairs):
        msg = f"a name is repeated in {', '.join(name for name, _ in pairs)}"
        raise ValueError(msg)
    return given
