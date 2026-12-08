"""Cavities and the faces a radiative case traces.

``DEFINE_CAVITY`` names a set of geometry -- shells, faces, sides, groups --
that only exchange radiation among themselves; a radiative case then traces
the whole model, the geometry in no cavity, or the geometry of one or more
cavities (``DEFINE_RADIATIVE_CASE``'s ``geometry``).  A cavity given by its
element list is read here (:class:`CavitySpec`); one the source tool finds by
tracing rays from a face or a surface needs a visibility pass first and is
refused by name.

:func:`face_selection` turns a case's selection into the references the
thermal-model builder keeps or leaves out (:class:`FaceSelection`), without
tracing anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..lang.signatures import ArgType, Param, Signature

if TYPE_CHECKING:
    from .session import WorkbenchSession
    from .specs import RadiativeCaseSpec

__all__ = ["DEFINE_CAVITY", "CavitySpec", "FaceSelection", "face_selection", "reference_base"]

#: Kinds of symbol a cavity's element may name.
GEOMETRY_REFERENCE_KINDS = frozenset({"GEOMETRY", "SHELL", "ASSEMBLY", "GROUP"})

DEFINE_CAVITY = Signature(
    "DEFINE_CAVITY",
    (
        Param(name="cavity", type=ArgType.SYMBOL, required=True, kinds=("CAVITY",)),
        Param(name="description", type=ArgType.STRING),
        Param(name="from", type=ArgType.STRING),
        Param(name="element_list", type=ArgType.NAMES),
        Param(name="external", type=ArgType.LOGICAL),
        Param(name="number_of_rays", type=ArgType.INTEGER),
        Param(name="configuration", type=ArgType.SYMBOL, kinds=("CONFIGURATION",)),
        Param(name="fromsurface", type=ArgType.STRING, deprecated=True),
    ),
)


@dataclass(frozen=True, kw_only=True)
class CavitySpec:
    """A cavity given by its elements: geometry references (``shell``, ``shell:face3``)."""

    name: str
    elements: tuple[str, ...]
    description: str = ""
    source: str = ""
    line: int = 0


@dataclass(frozen=True, kw_only=True)
class FaceSelection:
    """The geometry a case traces: all but ``exclude``, or only ``include`` when given."""

    include: tuple[str, ...] | None = None
    exclude: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    """Cavities the case names that have no element list (refused or never defined)."""

    @property
    def whole(self) -> bool:
        """The whole model is traced."""
        return self.include is None and not self.exclude


def reference_base(reference: str) -> str:
    """The symbol a geometry reference starts from: ``shell`` of ``shell:face3``."""
    return reference.split(":", 1)[0]


def face_selection(session: WorkbenchSession, case: RadiativeCaseSpec) -> FaceSelection:
    """What *case* traces, from its selection and the session's cavities."""
    method = case.selection.method
    if method == "whole":
        return FaceSelection()
    if method == "cavities":
        found = [
            session.cavities[name] for name in case.selection.cavities if name in session.cavities
        ]
        missing = tuple(name for name in case.selection.cavities if name not in session.cavities)
        elements = tuple(dict.fromkeys(e for cavity in found for e in cavity.elements))
        return FaceSelection(include=elements, missing=missing)
    elements = tuple(
        dict.fromkeys(e for cavity in session.cavities.values() for e in cavity.elements)
    )
    return FaceSelection(exclude=elements)
