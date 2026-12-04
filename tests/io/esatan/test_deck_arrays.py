"""``$ARRAYS`` of a ``.d`` file: arrays of any shape and type."""

from __future__ import annotations

import re

import numpy as np
import pytest

import pycanha as pc
from pycanha.io.esatan import arrays
from pycanha.io.esatan_reader import ESATANReader


@pytest.fixture
def reader() -> ESATANReader:
    return ESATANReader(pc.tmm.ThermalMathematicalModel("arrays"))


class TestDefinitions:
    def test_type_from_definition_section_or_first_value(self) -> None:
        def kind(text: str, section: str | None) -> str:
            parsed = arrays.parse_definition(text, section)
            assert isinstance(parsed, arrays.DeckArray)
            return parsed.type

        assert kind("A(2) = 1, 2", None) == "INTEGER"
        assert kind("A(2) = 1.0, 2", None) == "REAL"
        assert kind("A(2) = 'X', 'Y'", None) == "CHARACTER"
        assert kind("A(2) = 1, 2", "REAL") == "REAL"
        assert kind("INTEGER*A(2) = 1, 2", "REAL") == "INTEGER"

    def test_size_and_undefined_elements(self) -> None:
        parsed = arrays.parse_definition("V(2, 3) /SIZE = 10/ = 1.0, 2.0, 3.0", "REAL")
        assert isinstance(parsed, arrays.DeckArray)
        assert parsed.length == 10
        table = parsed.as_array()
        assert table.shape == (3, 2)
        assert table[1, 0] == 3.0
        assert np.isnan(table[2, 1])

    def test_length_from_size_values_or_dimensions(self) -> None:
        def length(text: str) -> int:
            parsed = arrays.parse_definition(text, "INTEGER")
            assert isinstance(parsed, arrays.DeckArray)
            return parsed.length

        assert length("A = 1, 2, 3") == 3
        assert length("A /SIZE = 5/ = 1, 2, 3") == 5
        assert length("A(100) = 1, 2") == 100
        # More values than the dimension: the array holds them all.
        assert length("A(2) = 1, 2, 3") == 3

    def test_repeats_line_ends_and_quotes(self) -> None:
        parsed = arrays.parse_definition("A(6) = 1.0, 2 @ 5.0\n 3@-1.0", "REAL")
        assert isinstance(parsed, arrays.DeckArray)
        assert parsed.values == (1.0, 5.0, 5.0, -1.0, -1.0, -1.0)
        named = arrays.parse_definition("N(2) = 'IT''S', 'A, B'", "CHARACTER")
        assert isinstance(named, arrays.DeckArray)
        assert named.values == ("IT'S", "A, B")

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("INTEGER*A(2) = 1, 2.5", "'2.5' in an INTEGER array"),
            ("A(2) = 1.0, X", "'X' is not a number"),
            ("A(2) /SIZ = 3/ = 1.0", "cannot read /SIZ = 3/"),
            ("A(2, Q) = 1.0", "dimensions (2, Q) are not integers"),
            ("A(0) = 1.0", "must be positive"),
            ("A(2)", "no values given"),
        ],
    )
    def test_unreadable_definitions(self, text: str, message: str) -> None:
        with pytest.raises(arrays.ArrayDefinitionError, match=re.escape(message)):
            arrays.parse_definition(text, "REAL")

    def test_deferred(self) -> None:
        assert arrays.parse_definition("DF(2, 3) /DEFERRED/", "REAL") == "DF"


class TestReader:
    def test_block_sections_and_lookup_tables(self, reader: ESATANReader) -> None:
        reader.parse_arrays(
            "IMPLIED(2) = 'A', 'B';\n$INTEGER\nIV(3) = 4, 5, 6;\n"
            "$REAL\nVW(2, 4) /SIZE = 10/ = 10.0, 1.0, 20.0, 2.0, 30.0, 3.0;\n"
            "KV(2) = 1.0, 2.0, 3.0;\n"
        )
        assert list(reader.arrays["IMPLIED"]) == ["A", "B"]
        assert reader.arrays["IV"].dtype == np.int64
        assert reader.arrays["VW"].shape == (4, 2)
        assert reader.arrays["KV"].tolist() == [1.0, 2.0, 3.0]
        # Only the complete x, y rows make the lookup table.
        lookup = reader._tmm.thermal_data.tables.get_table("VW")
        assert np.asarray(lookup.x).tolist() == [10.0, 20.0, 30.0]
        assert not reader.diagnostics.codes()

    def test_what_cannot_be_read_is_reported(self, reader: ESATANReader) -> None:
        reader.parse_arrays(
            "$REAL\nDF(2, 3) /DEFERRED/;\nBAD(2) = 1.0, X;\nGOOD(2) = 1.0, 2.0;\n"
            "$TABLE\nTQ(X)\n0.0, 1.0,\n1.0, 2.0;\n"
        )
        assert set(reader.arrays) == {"GOOD"}
        assert reader.diagnostics.counts() == {
            "DECK_ARRAY_DEFERRED": 1,
            "DECK_ARRAY_NOT_READ": 2,
        }
