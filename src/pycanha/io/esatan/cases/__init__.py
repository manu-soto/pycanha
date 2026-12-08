"""ESATAN radiative- and analysis-case files read onto a model's session.

A model's files are read in the order ESATAN reads them -- the geometry, the
radiative cases, the analysis cases -- onto one :class:`WorkbenchSession`, so
that each file sees what the earlier ones declared::

    session, _ = read_erg_session("model.erg")
    # the case readers fill session.radiative_cases
    session.radiative_case("HOT")
"""

from __future__ import annotations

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
    "GeometrySelection",
    "PropertySpec",
    "RadiativeCaseSpec",
    "ValueStore",
    "WorkbenchSession",
    "read_erg_session",
]
