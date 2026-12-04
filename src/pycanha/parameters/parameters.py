"""Named parameter storage."""

from __future__ import annotations

import pycanha_core as pcc

# A copy of one table of a Parameters store, as Parameters.table() returns it.
Table = pcc.parameters.Table
TableGeneration = pcc.parameters.TableGeneration
TableRange = pcc.parameters.TableRange


class Parameters(pcc.parameters.Parameters):
    def __init__(self) -> None:
        super().__init__()
