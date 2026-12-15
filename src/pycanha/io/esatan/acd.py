"""The analysis case definition file (``<MODEL>.acd``) of an ESATAN analysis file.

ESATAN-TMS Workbench can write part of a model to an HDF5 file beside the
analysis file instead of into it, which the ``ACDFILE`` option of the
``$MODEL`` line announces.  The static radiative results are read here: the
radiative conductors and the solar, albedo and planet fluxes of the nodes.
The layout is the one of the files ESATAN-TMS 2026 writes (version 2); each
dataset is allocated in chunks, its ``count`` attribute giving the entries in
use.

::

    /                              versionNumber
    /Mission                       numberOfTimes, numberOfArcs, numberOfWavebands, ...
    /ModelData/ThermalNodeList     node numbers (count): the order of the fluxes
    /ModelData/Static/{Solar,Albedo,Planet}Fluxes        one per listed node (count)
    /ModelData/Static/RadiativeConductors                (count)
        NodePairs   (relativeSubmodelPathI, nodeNumberI, relativeSubmodelPathJ, nodeNumberJ)
        Values
    /ModelData/TimeDependent/...   time-dependent results (count)
    /ModelData/Arrays              deferred arrays (numberOfArrays)
    /Submodels

Anything else -- another layout version, time-dependent or wavelength
results, deferred arrays, submodels, a group or dataset this reader does not
know, lengths that do not agree -- makes :func:`read_acd` raise
:class:`AcdError`, so that a caller never uses part of a file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import h5py
import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["ACD_VERSION", "AcdData", "AcdError", "acd_path", "read_acd"]

#: The layout version this reader knows.
ACD_VERSION: Final[int] = 2

_FLUXES: Final[dict[str, str]] = {
    "SolarFluxes": "QS",
    "AlbedoFluxes": "QA",
    "PlanetFluxes": "QE",
}
_ROOT_GROUPS: Final[frozenset[str]] = frozenset({"Mission", "ModelData", "Submodels"})
_MODEL_GROUPS: Final[frozenset[str]] = frozenset(
    {"ThermalNodeList", "Static", "TimeDependent", "Arrays"}
)
_STATIC_GROUPS: Final[frozenset[str]] = frozenset({*_FLUXES, "RadiativeConductors"})
_PAIR_FIELDS: Final[tuple[str, ...]] = (
    "relativeSubmodelPathI",
    "nodeNumberI",
    "relativeSubmodelPathJ",
    "nodeNumberJ",
)


class AcdError(ValueError):
    """An analysis case definition file holding what this reader does not read."""


@dataclass(frozen=True)
class AcdData:
    """The static radiative results of an analysis case definition file."""

    node_numbers: np.ndarray
    fluxes: dict[str, np.ndarray]
    """Node entity (``"QS"``, ``"QA"``, ``"QE"``) -> one value per ``node_numbers``."""
    gr_pairs: np.ndarray
    """``(n, 2)`` node numbers of the static radiative conductors."""
    gr_values: np.ndarray


def acd_path(deck: Path, model: str) -> Path | None:
    """The analysis case definition file of ``model``, beside ``deck``, or ``None``.

    ESATAN-TMS names it after the model, in upper case; a file differing only
    in case is taken too.
    """
    expected = f"{model.upper()}.acd"
    found = [
        candidate
        for candidate in sorted(deck.parent.glob("*"))
        if candidate.name.lower() == expected.lower() and candidate.is_file()
    ]
    # The exact name first; the name as listed, whatever the file system's case rules.
    found.sort(key=lambda candidate: candidate.name != expected)
    return found[0] if found else None


def read_acd(path: Path) -> AcdData:
    """Read the static radiative results of ``path``; :class:`AcdError` for anything else."""
    with h5py.File(path, "r") as handle:
        _check_contents(handle)
        model: Any = handle.get("ModelData")
        if model is None:
            return AcdData(np.zeros(0, np.int64), {}, np.zeros((0, 2), np.int64), np.zeros(0))
        nodes = _used(model.get("ThermalNodeList"), "ThermalNodeList").astype(np.int64)
        static: Any = model.get("Static")
        fluxes: dict[str, np.ndarray] = {}
        pairs = np.zeros((0, 2), dtype=np.int64)
        values = np.zeros(0)
        if static is not None:
            for dataset, entity in _FLUXES.items():
                if dataset in static:
                    fluxes[entity] = _used(static[dataset], dataset).astype(np.float64)
                    if len(fluxes[entity]) != len(nodes):
                        msg = (
                            f"{dataset} holds {len(fluxes[entity])} values for "
                            f"{len(nodes)} listed nodes"
                        )
                        raise AcdError(msg)
            pairs, values = _conductors(static.get("RadiativeConductors"))
    return AcdData(nodes, fluxes, pairs, values)


def _check_contents(handle: Any) -> None:
    """Raise :class:`AcdError` for whatever the file holds beyond the static results."""
    found: list[str] = []
    version = int(handle.attrs.get("versionNumber", -1))
    if version != ACD_VERSION:
        found.append(f"a layout of version {version} (this reader knows {ACD_VERSION})")
    found.extend(f"the group /{name}" for name in handle if name not in _ROOT_GROUPS)
    mission = handle.get("Mission")
    if mission is not None:
        for attribute, what in (
            ("numberOfTimes", "time points"),
            ("numberOfArcs", "orbit arcs"),
            ("numberOfWavebands", "wavebands"),
        ):
            number = int(mission.attrs.get(attribute, 0))
            if number:
                found.append(f"{number} {what} of the analysis case")
    model = handle.get("ModelData")
    if model is not None:
        found.extend(f"the group ModelData/{name}" for name in model if name not in _MODEL_GROUPS)
        static = model.get("Static")
        if static is not None:
            found.extend(
                f"ModelData/Static/{name}" for name in static if name not in _STATIC_GROUPS
            )
        dependent = model.get("TimeDependent")
        if dependent is not None:
            for name in sorted(dependent):
                count = int(dependent[name].attrs.get("count", len(dependent[name])))
                if count:
                    found.append(f"{count} time-dependent {name}")
        arrays = model.get("Arrays")
        if arrays is not None and int(arrays.attrs.get("numberOfArrays", len(arrays))):
            found.append(f"{int(arrays.attrs.get('numberOfArrays', len(arrays)))} deferred arrays")
    submodels = handle.get("Submodels")
    if submodels is not None and len(submodels):
        found.append(f"{len(submodels)} submodels")
    if found:
        msg = "holds what is not read: " + "; ".join(found)
        raise AcdError(msg)


def _used(dataset: Any, name: str) -> np.ndarray:
    """The entries of a chunked dataset in use (its ``count`` attribute)."""
    if dataset is None:
        return np.zeros(0)
    count = int(dataset.attrs.get("count", dataset.shape[0]))
    if count > dataset.shape[0]:
        msg = f"{name}: count {count} beyond its {dataset.shape[0]} entries"
        raise AcdError(msg)
    return np.asarray(dataset[:count])


def _conductors(group: Any) -> tuple[np.ndarray, np.ndarray]:
    """Node pairs and values of the conductors; :class:`AcdError` for a submodel's."""
    if group is None:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0)
    if "NodePairs" not in group or "Values" not in group:
        msg = "RadiativeConductors without NodePairs and Values"
        raise AcdError(msg)
    count = int(group.attrs.get("count", group["Values"].shape[0]))
    if count > min(group["Values"].shape[0], group["NodePairs"].shape[0]):
        msg = f"RadiativeConductors: count {count} beyond the entries"
        raise AcdError(msg)
    pairs = np.asarray(group["NodePairs"][:count])
    values = np.asarray(group["Values"][:count], dtype=np.float64)
    if tuple(pairs.dtype.names or ()) != _PAIR_FIELDS:
        msg = f"RadiativeConductors/NodePairs has the fields {pairs.dtype.names}"
        raise AcdError(msg)
    submodel = np.zeros(count, dtype=bool)
    for side in ("relativeSubmodelPathI", "relativeSubmodelPathJ"):
        submodel |= np.char.strip(pairs[side].astype("U")) != ""
    if submodel.any():
        msg = f"{int(submodel.sum())} radiative conductors to submodel nodes"
        raise AcdError(msg)
    nodes = np.stack(
        [pairs["nodeNumberI"].astype(np.int64), pairs["nodeNumberJ"].astype(np.int64)], axis=1
    )
    return nodes, values
