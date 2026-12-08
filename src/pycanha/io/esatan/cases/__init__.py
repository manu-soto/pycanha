"""ESATAN radiative- and analysis-case files read onto a model's session.

A model's files are read in the order ESATAN reads them -- the geometry, the
radiative cases, the analysis cases -- onto one :class:`WorkbenchSession`, so
that each file sees what the earlier ones declared.
"""

from __future__ import annotations

from .session import ValueStore, WorkbenchSession, read_erg_session

__all__ = ["ValueStore", "WorkbenchSession", "read_erg_session"]
