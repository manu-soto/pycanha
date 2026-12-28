"""Named parameter storage."""

from __future__ import annotations

import pycanha_core as pcc

Table = pcc.parameters.Table
TableGeneration = pcc.parameters.TableGeneration
TableRange = pcc.parameters.TableRange


class Parameters(pcc.parameters.Parameters):
    def __init__(self) -> None:
        super().__init__()
