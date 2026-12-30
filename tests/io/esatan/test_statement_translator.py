"""Tests for the imperative-block -> Python translator (v1)."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.statement_translator import translate_block


def _one(line: str) -> str:
    out = translate_block("$INITIAL", line)
    assert len(out) == 1
    return out[0]


class TestAssignments:
    def test_entity_internal_heat(self) -> None:
        assert _one("      QI1060 = 1.0") == "model.nodes.set_qi(1060, 1.0)"

    def test_entity_temperature_uppercase_setter(self) -> None:
        assert _one("      T2000 = -10.0") == "model.nodes.set_T(2000, -10.0)"

    def test_a_temperature_takes_the_offset_to_kelvin(self) -> None:
        block = "      T2000 = 5.0 - 15.0\n      QI3 = 2.0\n      T0 = 1.0\n"
        assert translate_block("$INITIAL", block, tabs=273.15) == [
            "model.nodes.set_T(2000, 5.0 - 15.0 + 273.15)",
            "model.nodes.set_qi(3, 2.0)",
            "model.nodes.set_T(0, 1.0 + 273.15)",
        ]

    def test_entity_capacity_with_entity_ref_rhs(self) -> None:
        # RHS entity references are emitted verbatim (user wires them up).
        assert _one("      C27 = 3.0*C25") == "model.nodes.set_C(27, 3.0*C25)"

    def test_plain_variable_d_notation_normalised(self) -> None:
        assert _one("      STEFAN=5.670374419184429D-8") == ("STEFAN = 5.670374419184429e-8")

    def test_plain_integer_variable(self) -> None:
        assert _one("      NLOOP=1000") == "NLOOP = 1000"

    def test_unknown_attribute_prefix_stays_plain(self) -> None:
        # FY has no node setter mapping here? It does (set_fy) only as an
        # entity LHS; a bare identifier without digits is a plain assignment.
        assert _one("      DAMPT = 0.1") == "DAMPT = 0.1"


class TestCalls:
    def test_call_no_args_commented(self) -> None:
        assert _one("      CALL SLCRNC") == "# CALL SLCRNC"

    def test_call_with_args_commented_verbatim(self) -> None:
        assert _one("      CALL STATST('N2000', 'B')") == ("# CALL STATST('N2000', 'B')")


class TestComments:
    def test_fortran_column_one_comment(self) -> None:
        assert _one("C     SET DISSIPATION") == "# SET DISSIPATION"

    def test_bare_c_comment(self) -> None:
        assert _one("C") == "#"

    def test_star_comment(self) -> None:
        assert _one("* a note") == "# a note"

    def test_hash_comment(self) -> None:
        assert _one("# already python") == "# already python"

    def test_hash_inside_string_is_not_a_comment(self) -> None:
        # Node lists are written '#1-100'.
        assert _one("      CALL SETNDR('#4', 'QI', 2.0D0, CURRENT)  # heaters") == (
            "# CALL SETNDR('#4', 'QI', 2.0D0, CURRENT)"
        )


class TestFallback:
    def test_do_loop_untranslated(self) -> None:
        assert _one("      DO I = 1, 10") == "# UNTRANSLATED: DO I = 1, 10"

    def test_if_then_untranslated(self) -> None:
        assert _one("      IF (NLOOP .GT. 100) THEN") == (
            "# UNTRANSLATED: IF (NLOOP .GT. 100) THEN"
        )


class TestEdges:
    """Where a call, an assignment and the fallback meet."""

    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            # The word CALL makes a call, whatever follows it.
            ("CALL = 5", "# CALL = 5"),
            ("call foo(X = 1)", "# call foo(X = 1)"),
            ("CALL", "# CALL"),
            ("CALLS = 5", "CALLS = 5"),
            ("CALL_X = 5", "CALL_X = 5"),
            ("X = CALL", "X = CALL"),
            # The first '=' ends the name; the rest is copied.
            ("X = Y = 3", "X = Y = 3"),
            ("X=='A=B'", "X = ='A=B'"),
            ("_X\t=\t3", "_X = 3"),
            ("t0012 = 1D0", "model.nodes.set_T(12, 1e0)"),
            ("T12A = 3", "T12A = 3"),
            # Neither form.
            ("X =", "# UNTRANSLATED: X ="),
            ("= 3", "# UNTRANSLATED: = 3"),
            ("X Y = 3", "# UNTRANSLATED: X Y = 3"),
            ("10 X = 3", "# UNTRANSLATED: 10 X = 3"),
            ("GL(1, 2) = 3", "# UNTRANSLATED: GL(1, 2) = 3"),
            ("T:SUB:12 = 3", "# UNTRANSLATED: T:SUB:12 = 3"),
            ("X\u00a0= 3", "# UNTRANSLATED: X\u00a0= 3"),
        ],
    )
    def test_statement(self, line: str, expected: str) -> None:
        assert _one(f"      {line}") == expected


class TestBlockShape:
    def test_blank_lines_preserved_as_empty(self) -> None:
        out = translate_block("$INITIAL", "QI1 = 1.0\n\nQI2 = 2.0\n")
        assert out == [
            "model.nodes.set_qi(1, 1.0)",
            "",
            "model.nodes.set_qi(2, 2.0)",
        ]

    def test_temperatures_are_in_kelvin_on_both_sides(self) -> None:
        block = "      T1 = T2 + 5.0\n      QI1 = 2.0 * t1 + QT1\n      X = 'T1'\n"
        assert translate_block("$INITIAL", block, tabs=273.15) == [
            "model.nodes.set_T(1, (T2 - 273.15) + 5.0 + 273.15)",
            "model.nodes.set_qi(1, 2.0 * (t1 - 273.15) + QT1)",
            "X = 'T1'",
        ]
        assert translate_block("$INITIAL", block)[0] == "model.nodes.set_T(1, T2 + 5.0)"

    def test_a_mark_in_column_6_joins_the_line_before(self) -> None:
        block = (
            "      T1 = 5.0  # first part\n     &  + 3.0\n"
            "      QI2 = 1\n     12.5\n"
            "      QI3 = 1.0 + &\n     & 2.0\n"
            "      QI5 = 1.0 + &\n     2.0\n"
            "\n"
            "      QI4 = 4.0\n"
        )
        assert translate_block("$INITIAL", block) == [
            "model.nodes.set_T(1, 5.0  + 3.0)",
            "model.nodes.set_qi(2, 12.5)",
            "model.nodes.set_qi(3, 1.0 + 2.0)",
            "model.nodes.set_qi(5, 1.0 + 2.0)",
            "",
            "model.nodes.set_qi(4, 4.0)",
        ]

    def test_a_mark_after_nothing_to_go_on_with_is_kept(self) -> None:
        block = "     & + 3.0\nC a comment\n     & + 4.0\n"
        assert translate_block("$INITIAL", block) == [
            "# UNTRANSLATED: & + 3.0",
            "# a comment",
            "# UNTRANSLATED: & + 4.0",
        ]

    def test_continuation_join(self) -> None:
        out = translate_block("$EXECUTION", "STEFAN = 1.0 &\n+ 2.0\n")
        assert out == ["STEFAN = 1.0 + 2.0"]
