"""Fixed-form source of the operations blocks: labels, continuations, comments."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.ops import (
    LogicalLine,
    OpsSyntaxError,
    logical_lines,
)

_ = "      "  # columns 1-6 of an unlabelled initial line


def _texts(text: str) -> list[str]:
    return [statement.text for statement in logical_lines(text)]


def test_statements_and_their_lines() -> None:
    text = f"{_}X = 1\n\n{_}Y = 2\n"
    assert logical_lines(text, first_line=10) == [
        LogicalLine("X = 1", 10),
        LogicalLine("Y = 2", 12),
    ]


def test_labels_are_read_from_columns_one_to_five() -> None:
    text = f"   10 CONTINUE\n{_}GOTO 10\n"
    statements = logical_lines(text)
    assert [s.label for s in statements] == [10, None]
    assert statements[0].text == "CONTINUE"


def test_continuation_lines_are_joined() -> None:
    text = f"{_}QI7 = 1.5 *\n     &      2.0\n     1 + 3.0\n"
    assert _texts(text) == ["QI7 = 1.5 *      2.0 + 3.0"]


def test_zero_in_column_six_is_not_a_continuation() -> None:
    text = f"{_}X = 1\n     0Y = 2\n"
    assert _texts(text) == ["X = 1", "Y = 2"]


def test_comment_lines() -> None:
    text = f"C a comment\nc another\n* and another\n  # GENCODE slot\n{_}# hash comment\n{_}X = 1\n"
    assert _texts(text) == ["X = 1"]


def test_hash_ends_the_statement_outside_strings() -> None:
    text = f"{_}NAME = 'A#B' # trailing comment\n{_}Y = 2#3\n"
    assert _texts(text) == ["NAME = 'A#B'", "Y = 2"]


def test_a_string_continued_on_the_next_line_is_refused() -> None:
    # The blanks fixed form pads the first line with would be part of the
    # string; the construct is refused rather than given a guessed value.
    text = f"{_}S = 'AB\n     +CD'\n{_}X = 1\n"
    first, second = logical_lines(text)
    assert first.refused == "character string continued on the next line"
    assert second == LogicalLine("X = 1", 3)


def test_tabs_count_as_eight_spaces() -> None:
    # A tab puts the statement in column 9; nothing lands in the label field.
    assert logical_lines("\tX = 1\n") == [LogicalLine("X = 1", 1)]


def test_continuation_after_a_comment_is_an_error() -> None:
    text = f"{_}X = 1 +\n# comment\n     &2\n"
    with pytest.raises(OpsSyntaxError, match="must follow"):
        logical_lines(text)


def test_continuation_with_nothing_to_continue_is_an_error() -> None:
    with pytest.raises(OpsSyntaxError):
        logical_lines("     &X = 1\n")


def test_text_in_the_label_field_is_refused_by_name() -> None:
    (statement,) = logical_lines("  X = 1\n", first_line=4)
    assert statement == LogicalLine("X = 1", 4, None, "statement before column 7")


def test_a_label_without_a_statement_is_an_error() -> None:
    with pytest.raises(OpsSyntaxError, match="no statement"):
        logical_lines("   20\n")


def test_lines_wider_than_255_columns_are_an_error() -> None:
    with pytest.raises(OpsSyntaxError) as caught:
        logical_lines(_ + "X = " + "1" * 300 + "\n")
    assert caught.value.code == "OPS_LINE_TOO_LONG"
