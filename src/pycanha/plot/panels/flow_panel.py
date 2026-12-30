"""The table of the heat between groups of nodes, and which of it is drawn.

One row for each two groups with a conductor between them, as
:class:`pycanha.flows.FlowTable` has them, for the case and the instant of the
results strip. The box chooses the kind of heat the arrows show, and selecting
rows draws those alone.

The panel only writes a :class:`~pycanha.plot.state.FlowDisplay` into the shared
state. Reading the flows out of the model is the window's job, and where the
arrows go is :mod:`pycanha.plot.flows`'.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ... import _tables
from ..flows import KIND_LABELS, MOST_ARROWS
from ..state import Change

if TYPE_CHECKING:
    from ...flows import Flow, FlowTable
    from ..state import ViewState

#: The columns: the heading and the attribute of the flow.
_COLUMNS = (
    ("From", "first"),
    ("To", "second"),
    ("GL [W/K]", "GL"),
    ("GR [m2]", "GR"),
    ("GF [W/K]", "GF"),
    ("Conduction [W]", "conductive"),
    ("Radiation [W]", "radiative"),
    ("One-way [W]", "one_way"),
    ("Total [W]", "total"),
)
#: The columns of the one-way couplings, shown only for a model that has them.
_ONE_WAY = (4, 7)


class _Number(QTableWidgetItem):
    """A cell with a number, which sorts by its value and not by its text."""

    def __init__(self, value: float) -> None:
        super().__init__(_tables.short(value, 4) if value else "-")
        self.value = value
        self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if not isinstance(other, _Number):
            return super().__lt__(other)
        # Not a number is less than any: a sort has to know where to put it.
        return not math.isnan(other.value) and not self.value >= other.value


class FlowPanel(QWidget):
    """The kind of heat to draw, and the flows between groups as a table."""

    def __init__(self, state: ViewState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._syncing = False

        self.kind_combo = QComboBox(self)
        for kind, label in KIND_LABELS.items():
            self.kind_combo.addItem(label, kind)
        self.kind_combo.setToolTip("Which heat the arrows show")
        self.kind_combo.currentIndexChanged.connect(self._on_kind_changed)
        self.message = QLabel("", self)

        self.table = QTableWidget(0, len(_COLUMNS), self)
        self.table.setHorizontalHeaderLabels([heading for heading, _ in _COLUMNS])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        if header is not None:  # In the order of the groups until a heading is clicked.
            header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table.setToolTip("Select rows to draw only those flows")
        self.table.itemSelectionChanged.connect(self._on_rows_selected)

        top = QHBoxLayout()
        top.addWidget(QLabel("Draw", self))
        top.addWidget(self.kind_combo)
        top.addWidget(self.message, stretch=1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(top)
        layout.addWidget(self.table)

        state.subscribe(self._on_state_change)

    def set_table(self, flows: FlowTable | None, message: str = "") -> None:
        """Show the flows the window read, or why there are none."""
        rows = () if flows is None else flows.rows
        said = [message] if message else []
        if len(rows) > MOST_ARROWS:
            said.append(f"The {MOST_ARROWS} largest are drawn; select rows for others")
        if flows is not None and flows.note:
            said.append(flows.note)
        self.message.setText(". ".join(said))
        self._syncing = True
        try:
            # A table that sorts while it is filled moves the row being written.
            self.table.setSortingEnabled(False)
            self.table.setRowCount(len(rows))
            for place, row in enumerate(rows):
                self._fill(place, row)
            for column in _ONE_WAY:
                self.table.setColumnHidden(column, not any(row.GF for row in rows))
            self.table.setSortingEnabled(True)
            self._select(self._state.flows.pairs)
        finally:
            self._syncing = False

    def _fill(self, place: int, row: Flow) -> None:
        for column, (_, attribute) in enumerate(_COLUMNS):
            value = getattr(row, attribute)
            item = QTableWidgetItem(value) if isinstance(value, str) else _Number(value)
            self.table.setItem(place, column, item)

    def _pair(self, place: int) -> tuple[str, str]:
        """The two groups of a row, wherever the sorting has put it."""
        first, second = (self.table.item(place, column) for column in (0, 1))
        return ("" if first is None else first.text(), "" if second is None else second.text())

    def _select(self, pairs: frozenset[tuple[str, str]]) -> None:
        """Select the rows of ``pairs`` and no other."""
        self.table.clearSelection()
        mode = self.table.selectionMode()
        # In the mode for a user, selecting a second row drops the first.
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for place in range(self.table.rowCount()):
            if self._pair(place) in pairs:
                self.table.selectRow(place)
        self.table.setSelectionMode(mode)

    def _on_kind_changed(self, index: int) -> None:
        del index
        if not self._syncing:
            kind = str(self.kind_combo.currentData())
            self._state.flows = replace(self._state.flows, kind=kind)

    def _on_rows_selected(self) -> None:
        if self._syncing:
            return
        places = {index.row() for index in self.table.selectedIndexes()}
        pairs = frozenset(self._pair(place) for place in places)
        self._state.flows = replace(self._state.flows, pairs=pairs)

    def _on_state_change(self, change: Change) -> None:
        """Echo what a reset or a script has set, without coming round as a user choice."""
        if change is not Change.FLOWS or self._syncing:
            return
        display = self._state.flows
        self._syncing = True
        try:
            self.kind_combo.setCurrentIndex(self.kind_combo.findData(display.kind))
            places = {index.row() for index in self.table.selectedIndexes()}
            if display.pairs != {self._pair(place) for place in places}:
                self._select(display.pairs)
        finally:
            self._syncing = False
