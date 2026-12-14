"""ESATAN radiative- and analysis-case files read onto a model's session.

A model's files are read in the order ESATAN reads them -- the geometry, the
radiative cases, the analysis cases -- onto one :class:`WorkbenchSession`, so
that each file sees what the earlier ones declared::

    session, _ = read_erg_session("model.erg")
    read_esatan_erk("cases.erk", session=session)
    hot = session.radiative_case("HOT")
    read_esatan_ere("cases.ere", session=session)
    run = session.analysis_case("HOT_RUN")

or in one call, with the coverage of every file joined in one report::

    case = load_case("model.erg", "cases.erk", "cases.ere", strict=True)
"""

from __future__ import annotations

from .analysis import AnalysisCaseSpec, CaseFile, CaseFiles, RecordedAction
from .cavities import CavitySpec, FaceSelection, face_selection
from .ere import read_esatan_ere
from .erk import read_esatan_erk
from .load import Case, CaseMissionError, CaseSelectionError, load_case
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
    "AnalysisCaseSpec",
    "AttributeValue",
    "CalculationRequest",
    "Case",
    "CaseFile",
    "CaseFileRead",
    "CaseFiles",
    "CaseMissionError",
    "CaseSelectionError",
    "CavitySpec",
    "FaceSelection",
    "GeometrySelection",
    "PropertySpec",
    "RadiativeCaseSpec",
    "RecordedAction",
    "ValueStore",
    "WorkbenchSession",
    "face_selection",
    "load_case",
    "read_erg_session",
    "read_esatan_ere",
    "read_esatan_erk",
]
