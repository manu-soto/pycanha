"""ESATAN radiative- and analysis-case files read onto a model's session.

A model's files are read in the order ESATAN reads them -- the geometry, the
radiative cases, the analysis cases -- onto one :class:`WorkbenchSession`, so
that each file sees what the earlier ones declared::

    session, _ = read_erg_session("model.erg")
    read_esatan_erk("cases.erk", session=session)
    hot = session.radiative_case("HOT")
"""

from __future__ import annotations

from .cavities import CavitySpec, FaceSelection, face_selection
from .erk import read_esatan_erk
from .session import CaseFileRead, ValueStore, WorkbenchSession, read_erg_session
from .specs import (
    AccuracySpec,
    AttributeValue,
    CalculationRequest,
    GeometrySelection,
    PropertySpec,
    RadiativeCaseSpec,
)

__all__ = [
    "AccuracySpec",
    "AttributeValue",
    "CalculationRequest",
    "CaseFileRead",
    "CavitySpec",
    "FaceSelection",
    "GeometrySelection",
    "PropertySpec",
    "RadiativeCaseSpec",
    "ValueStore",
    "WorkbenchSession",
    "face_selection",
    "read_erg_session",
    "read_esatan_erk",
]
