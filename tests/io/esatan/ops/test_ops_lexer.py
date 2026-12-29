"""Tokens of the operations-block language."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.ops import (
    OpsSyntaxError,
    OpsUnsupportedError,
    TokenKind,
    tokenize,
)


def _kinds(text: str) -> list[tuple[TokenKind, str]]:
    return [(token.kind, token.text) for token in tokenize(text)]


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("7", TokenKind.INTEGER),
        ("7.", TokenKind.REAL),
        ("7.25", TokenKind.REAL),
        (".25", TokenKind.REAL),
        ("7E3", TokenKind.REAL),
        ("7.5e-3", TokenKind.REAL),
        ("7D3", TokenKind.DOUBLE),
        ("7.5d-3", TokenKind.DOUBLE),
    ],
)
def test_number_kinds(text: str, kind: TokenKind) -> None:
    assert _kinds(text) == [(kind, text)]


@pytest.mark.parametrize(
    ("text", "number"),
    [("2 .0D0", "2.0D0"), ("1 2. 5 E- 3", "12.5E-3"), ("0 .5", "0.5"), ("1.0 D0", "1.0D0")],
)
def test_the_blanks_inside_a_number_count_for_nothing(text: str, number: str) -> None:
    assert [token.text for token in tokenize(f"X*{text} + Y")] == ["X", "*", number, "+", "Y"]
    assert [token.text for token in tokenize("K .EQ. 2 .AND. L")][2:4] == ["2", ".AND."]


def test_an_integer_before_a_dotted_operator() -> None:
    assert _kinds("1.EQ.2") == [
        (TokenKind.INTEGER, "1"),
        (TokenKind.OP, ".EQ."),
        (TokenKind.INTEGER, "2"),
    ]
    assert _kinds("3.and..true.") == [
        (TokenKind.INTEGER, "3"),
        (TokenKind.OP, ".AND."),
        (TokenKind.LOGICAL, ".TRUE."),
    ]


def test_relational_symbols_take_the_dotted_spelling() -> None:
    ops = [t.text for t in tokenize("A == B /= C < D <= E > F >= G")]
    assert ops[1::2] == [".EQ.", ".NE.", ".LT.", ".LE.", ".GT.", ".GE."]


def test_two_character_operators() -> None:
    assert _kinds("A**2//B") == [
        (TokenKind.NAME, "A"),
        (TokenKind.OP, "**"),
        (TokenKind.INTEGER, "2"),
        (TokenKind.OP, "//"),
        (TokenKind.NAME, "B"),
    ]


def test_names_keep_their_case_and_blanks_separate_tokens() -> None:
    assert _kinds("Node_Temp = T12 +x") == [
        (TokenKind.NAME, "Node_Temp"),
        (TokenKind.OP, "="),
        (TokenKind.NAME, "T12"),
        (TokenKind.OP, "+"),
        (TokenKind.NAME, "x"),
    ]


def test_strings_with_doubled_quotes() -> None:
    assert _kinds('\'it\'\'s\' "say ""hi"""') == [
        (TokenKind.STRING, "it's"),
        (TokenKind.STRING, 'say "hi"'),
    ]


def test_token_columns() -> None:
    assert [t.column for t in tokenize("X = 10")] == [0, 2, 4]


@pytest.mark.parametrize("text", ["X = 'open", "X = 1 .XOR. 2", "X = 1 $ 2"])
def test_syntax_errors(text: str) -> None:
    with pytest.raises(OpsSyntaxError):
        tokenize(text, line=3)


@pytest.mark.parametrize("text", ["X = 1; Y = 2", "X = 1 + &"])
def test_free_form_separators_are_refused_by_name(text: str) -> None:
    with pytest.raises(OpsUnsupportedError):
        tokenize(text)
