"""Tests for the per-block parsers exposed by ESATANReader.

These tests construct a bare :class:`pycanha.tmm.ThermalMathematicalModel`
and pass it to ``ESATANReader``.  ``ESATANReader`` accepts both
``ThermalModel`` (preferred) and ``ThermalMathematicalModel`` (legacy) so we
can exercise the parsers without depending on pycanha's wrappers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest

import pycanha as pc
from pycanha.io.diagnostics import Diagnostic, Severity
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan_reader import ESATANReader, _split_top_level

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan_reader import TemperatureUnits


def _diagnostics(reader: ESATANReader, code: str) -> list[Diagnostic]:
    return [d for d in reader.diagnostics if d.code == code]


@pytest.fixture
def reader() -> ESATANReader:
    tmm = pc.tmm.ThermalMathematicalModel("test")
    return ESATANReader(tmm)


# ---------------------------------------------------------------- $LOCALS


class TestParseLocals:
    def test_real_section(self, reader: ESATANReader) -> None:
        text = "$REAL\n  k = 0.5;  density = 1800.0;\n"
        out = reader.parse_locals(text)
        assert out == {"k": "0.5", "density": "1800.0"}
        assert reader._locals == out

    def test_locals_property_exposes_parsed_dict(self, reader: ESATANReader) -> None:
        reader.parse_locals("$REAL\n  k = 0.5;\n")
        assert reader.locals == {"k": "0.5"}
        # Property returns a copy: mutating it does not corrupt the reader.
        reader.locals["k"] = "999"
        assert reader.locals == {"k": "0.5"}

    def test_multiple_type_sections(self, reader: ESATANReader) -> None:
        text = "$INTEGER\n  N = 32;\n$REAL\n  Cp = 2900.0;\n$CHARACTER\n  CMOD = 'PANEL:1';\n"
        out = reader.parse_locals(text)
        assert out["N"] == "32"
        assert out["Cp"] == "2900.0"
        # $CHARACTER is parsed but type-agnostic for substitution.
        assert "CMOD" in out


# -------------------------------------------------------------- $CONSTANTS


class TestParseConstants:
    def test_simple_real(self, reader: ESATANReader) -> None:
        reader.parse_constants("$REAL\n  k = 0.5;\n  q = 25.0;\n")
        params = reader._tmm.parameters
        assert params.contains("k")
        assert params.get_parameter("k") == pytest.approx(0.5)
        assert params.get_parameter("q") == pytest.approx(25.0)

    def test_with_locals_substitution(self, reader: ESATANReader) -> None:
        reader.parse_locals("$REAL\n  base = 0.5;\n")
        reader.parse_constants("$REAL\n  k = base;\n")
        assert reader._tmm.parameters.get_parameter("k") == pytest.approx(0.5)

    def test_arithmetic_with_existing_parameter(self, reader: ESATANReader) -> None:
        reader.parse_constants("$REAL\n  k = 2.0;\n  k_doubled = k * 2;\n")
        assert reader._tmm.parameters.get_parameter("k_doubled") == pytest.approx(4.0)

    def test_unknown_symbol_skipped(
        self, reader: ESATANReader, caplog: pytest.LogCaptureFixture
    ) -> None:
        reader.parse_constants("$REAL\n  bad = unknown_symbol;\n  good = 1.0;\n")
        params = reader._tmm.parameters
        assert not params.contains("bad")
        assert params.contains("good")

    def test_character_section(self, reader: ESATANReader) -> None:
        reader.parse_constants(
            "$CHARACTER\n  SET_CASE = 'HOT';\n  NOTE = 'A;B';\n  QUOTE = 'IT''S';\n"
            "$REAL\n  k = 2.0;\n"
        )
        params = reader._tmm.parameters
        assert params.get_parameter("SET_CASE") == "HOT"
        assert params.get_parameter("NOTE") == "A;B"
        assert params.get_parameter("QUOTE") == "IT'S"
        # A character constant does not enter the arithmetic of the others.
        reader.parse_constants("$REAL\n  k2 = k * 2;\n")
        assert params.get_parameter("k2") == pytest.approx(4.0)

    def test_own_type_overrides_section(self, reader: ESATANReader) -> None:
        # ESATAN User Manual, $CONSTANTS example.
        reader.parse_constants(
            "INTEGER*ILNRST= 99;REAL*QWERTY= 15.62;\n"
            "REAL*AB23= 4.56E03;CHARACTER*ZPROCESS= 'HELLO';\n"
        )
        params = reader._tmm.parameters
        assert params.get_parameter("ILNRST") == 99
        assert isinstance(params.get_parameter("ILNRST"), int)
        assert params.get_parameter("QWERTY") == pytest.approx(15.62)
        assert params.get_parameter("AB23") == pytest.approx(4.56e03)
        assert params.get_parameter("ZPROCESS") == "HELLO"

    def test_character_constant_must_be_a_literal(self, reader: ESATANReader) -> None:
        reader.parse_constants("$CHARACTER\n  BAD = OTHER;\n")
        assert not reader._tmm.parameters.contains("BAD")


# ----------------------------------------------------------------- $ARRAYS


class TestParseArrays:
    def test_2d_array(self, reader: ESATANReader) -> None:
        reader.parse_arrays("$REAL\nCp(2,2) = 0.0, 1000.0,\n           100.0, 1100.0;\n")
        assert "Cp" in reader._arrays
        table = reader._arrays["Cp"]
        assert table.shape == (2, 2)
        assert table[0, 1] == pytest.approx(1000.0)
        assert table[1, 0] == pytest.approx(100.0)

    def test_d_notation_in_values(self, reader: ESATANReader) -> None:
        reader.parse_arrays("$REAL\nk(2,2) = 0.D0, 1.0D0, 100.0D0, 2.0D0;\n")
        table = reader._arrays["k"]
        assert table[1, 1] == pytest.approx(2.0)

    def test_shorthand_repeat(self, reader: ESATANReader) -> None:
        # m@value shorthand: 2@5.0 expands to two repetitions, so the row
        # ``5.0, 1.0`` plus ``2@7.0`` yields ``5.0, 1.0, 7.0, 7.0``.
        reader.parse_arrays("$REAL\nshort(2,2) = 5.0, 1.0,\n              2@7.0;\n")
        table = reader._arrays["short"]
        assert table.shape == (2, 2)
        assert table[1, 0] == pytest.approx(7.0)
        assert table[1, 1] == pytest.approx(7.0)


# ----------------------------------------------------------------- $NODES


class TestParseNodes:
    def test_diffusive_with_attrs(self, reader: ESATANReader) -> None:
        # The deck's temperatures are in Celsius by default; the model's in kelvin.
        reader.parse_nodes("D1 = 'a', T = 300.0, C = 100.0;\n")
        node = reader._tmm.nodes.get_node_from_node_num(1)
        assert pytest.approx(573.15) == node.T
        assert pytest.approx(100.0) == node.C
        assert node.type == pc.NodeType.DIFFUSIVE

    def test_boundary(self, reader: ESATANReader) -> None:
        reader.parse_nodes("B5 = 'bnd', T = 250.0;\n")
        node = reader._tmm.nodes.get_node_from_node_num(5)
        assert node.type == pc.NodeType.BOUNDARY

    def test_inactive_skipped(self, reader: ESATANReader, caplog: pytest.LogCaptureFixture) -> None:
        reader.parse_nodes("X9 = 'inactive', T = 0.0;\n")
        # X-nodes are skipped: the model contains no node 9.
        assert reader._tmm.nodes.num_nodes == 0

    def test_d_notation_attribute(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D2 = 'b', T = 0.D+00, C = 9.76D-06;\n")
        node = reader._tmm.nodes.get_node_from_node_num(2)
        assert pytest.approx(273.15) == node.T
        assert pytest.approx(9.76e-06) == node.C

    def test_with_locals(self, reader: ESATANReader) -> None:
        reader.parse_locals("$REAL\n  Cp = 2900.0;  Dens = 1400.0;\n")
        reader.parse_nodes("D3 = 'c', T = 25.0, C = 1.0e-7 * Cp * Dens;\n")
        node = reader._tmm.nodes.get_node_from_node_num(3)
        assert pytest.approx(1.0e-7 * 2900.0 * 1400.0) == node.C

    def test_colon_in_label(self, reader: ESATANReader) -> None:
        # A label may name a shell as '<model>:<shell>'.
        reader.parse_nodes("D7 = 'MODEL:SHELL', T = 0.0, C = 1.0;\n")
        node = reader._tmm.nodes.get_node_from_node_num(7)
        assert pytest.approx(1.0) == node.C

    @pytest.mark.parametrize("label", ["PANEL;A", "PANEL(A", "PANEL)A", "PANEL,A", "O''NEIL"])
    def test_separator_or_paren_in_label(self, reader: ESATANReader, label: str) -> None:
        # Neither the node nor the next one may be lost, and the label must
        # not take a position: 1.0 is T and 2.0 is C.
        reader.parse_nodes(f"D7 = '{label}', 1.0, 2.0;\nD8 = 'next', T = 3.0, C = 4.0;\n")
        nodes = reader._tmm.nodes
        assert nodes.num_nodes == 2
        assert pytest.approx(2.0) == nodes.get_node_from_node_num(7).C
        assert pytest.approx(4.0) == nodes.get_node_from_node_num(8).C

    def test_split_ignores_double_quoted_strings(self) -> None:
        text = "D7 = \"a;(b\", T = 1.0; D8 = 'c', T = 2.0;"
        assert _split_top_level(text, ";") == ['D7 = "a;(b", T = 1.0', "D8 = 'c', T = 2.0"]

    def test_supernode_reference_skipped(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D8 = SUB:5 + SUB:12;\n")
        assert reader._tmm.nodes.num_nodes == 0

    def test_entities_by_position(self, reader: ESATANReader) -> None:
        # ESATAN's order: T, C, QA, QE, QI, QS, QR, A, ALP, EPS, ...
        reader.parse_nodes("D4, 15.0, 3.0;\nD5 = 'p', 20.0, 2.0, 0.0, 0.0, 7.5, 0.0, 0.0, 0.25;\n")
        node4 = reader._tmm.nodes.get_node_from_node_num(4)
        assert pytest.approx(288.15) == node4.T
        assert pytest.approx(3.0) == node4.C
        node5 = reader._tmm.nodes.get_node_from_node_num(5)
        assert pytest.approx(7.5) == node5.qi
        assert pytest.approx(0.25) == node5.a

    def test_entities_by_position_then_by_name(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D6 = 'p', 10.0, 4.0, EPS = 0.8, A = 0.5;\n")
        node = reader._tmm.nodes.get_node_from_node_num(6)
        assert pytest.approx(283.15) == node.T
        assert pytest.approx(4.0) == node.C
        assert pytest.approx(0.8) == node.eps
        assert pytest.approx(0.5) == node.a


# ------------------------------------------------------------ $CONDUCTORS


class TestParseConductors:
    def _setup_nodes(self, reader: ESATANReader) -> None:
        for nn in (1, 2, 3):
            n = pc.tmm.Node(nn)
            n.T = 25.0
            reader._tmm.add_node(n)

    def test_pure_numeric_gl(self, reader: ESATANReader) -> None:
        self._setup_nodes(reader)
        reader.parse_conductors("GL(1,2) = 1.5;\n")
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == 1.5

    def test_pure_numeric_gr(self, reader: ESATANReader) -> None:
        self._setup_nodes(reader)
        reader.parse_conductors("GR(1,2) = 0.05D-01;\n")
        assert reader._tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(0.005)

    def test_filter_only_gl(self, reader: ESATANReader) -> None:
        self._setup_nodes(reader)
        reader.parse_conductors(
            "GL(1,2) = 1.5;\nGR(1,2) = 0.5;\n",
            conductor_type="GL",
        )
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == 1.5
        # GR is filtered out: value remains the default (0.0).
        assert reader._tmm.radiative_couplings.get_coupling_value(1, 2) == 0.0

    def test_filter_tuple(self, reader: ESATANReader) -> None:
        self._setup_nodes(reader)
        reader.parse_conductors(
            "GL(1,2) = 1.5;\nGR(1,2) = 0.5;\n",
            conductor_type=("GL",),
        )
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == 1.5
        assert reader._tmm.radiative_couplings.get_coupling_value(1, 2) == 0.0

    def test_gf_is_a_one_way_coupling(self, reader: ESATANReader) -> None:
        self._setup_nodes(reader)
        reader.parse_conductors("GF(1,2) = 1.5;\n")
        # From node 1 to node 2 only; no GL/GR coupling added.
        assert reader._tmm.one_way_couplings.get_coupling_value(1, 2) == 1.5
        assert not reader._tmm.one_way_couplings.coupling_exists(2, 1)
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == 0.0

    def test_param_formula_attached(self, reader: ESATANReader) -> None:
        self._setup_nodes(reader)
        reader.parse_constants("$REAL\n  k = 2.0;\n")
        reader.parse_conductors("GL(1,2) = k;\n")
        # Formulas are deferred until the whole network exists, so nothing is
        # attached yet and the coupling holds its placeholder value.
        assert len(list(reader._tmm.formulas.formulas)) == 0
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == 0.0
        # Once applied, the formula is attached and propagated.
        reader._apply_pending_formulas()
        assert len(list(reader._tmm.formulas.formulas)) == 1
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(2.0)

    def test_expression_formula_attached(self, reader: ESATANReader) -> None:
        self._setup_nodes(reader)
        reader.parse_constants("$REAL\n  k = 2.0;\n")
        reader.parse_conductors("GL(1,2) = k * 7.0 + 5.3;\n")
        reader._apply_pending_formulas()
        assert len(list(reader._tmm.formulas.formulas)) == 1
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(
            2.0 * 7.0 + 5.3
        )

    def test_parallel_numeric_conductors_summed(self, reader: ESATANReader) -> None:
        # Conductors declared more than once for the same pair, in either
        # node order, are added.
        self._setup_nodes(reader)
        reader.parse_conductors(
            "GL(1,2) = 0.5;\nGL(1,2) = 0.3;\nGL(2,3) = 1.0;\nGL(3,2) = 0.4;\n"
            "GR(1,3) = 0.02;\nGR(3,1) = 0.06;\n"
        )
        gl = reader._tmm.conductive_couplings
        assert gl.get_coupling_value(1, 2) == pytest.approx(0.8)
        assert gl.get_coupling_value(2, 3) == pytest.approx(1.4)
        assert reader._tmm.radiative_couplings.get_coupling_value(1, 3) == pytest.approx(0.08)

    def test_parallel_symbolic_conductors_summed(self, reader: ESATANReader) -> None:
        self._setup_nodes(reader)
        reader.parse_constants("$REAL\n  k = 2.0;\n")
        reader.parse_conductors(
            "GL(1,2) = 0.5;\nGL(2,1) = k * 3.0;\nGL(1,2) = 0.25;\n"
            "GL(2,3) = k;\nGL(3,2) = k * 2.0;\n"
        )
        reader._apply_pending_formulas()
        # One formula per pair, which also carries the pair's numeric conductors.
        assert len(list(reader._tmm.formulas.formulas)) == 2
        gl = reader._tmm.conductive_couplings
        assert gl.get_coupling_value(1, 2) == pytest.approx(0.5 + 6.0 + 0.25)
        assert gl.get_coupling_value(2, 3) == pytest.approx(6.0)

    def test_geometric_node_entities_in_expression(self, reader: ESATANReader) -> None:
        # A, ALP, EPS and FX/FY/FZ of a node are fixed data: their value is used.
        for nn, area in ((1, 0.5), (2, 0.25)):
            n = pc.tmm.Node(nn)
            n.T = 25.0
            n.a = area
            n.eps = 0.8
            reader._tmm.add_node(n)
        reader.parse_constants("$REAL\n  KFAC = 4.0;\n")
        reader.parse_conductors("GL(1, 2) = A1 * 2.0;\nGR(1, 2) = A2 * EPS2 * KFAC;\n")
        reader._apply_pending_formulas()
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.0)
        assert reader._tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(0.8)

    def test_user_constant_named_like_a_node_entity(self, reader: ESATANReader) -> None:
        self._setup_nodes(reader)
        reader.parse_constants("$REAL\n  A1 = 3.0;\n")
        reader.parse_conductors("GL(1, 2) = A1 * 2.0;\n")
        reader._apply_pending_formulas()
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(6.0)


# ------------------------------------------------ intrinsics rejected for now


class TestIntrinsicsAsTables:
    """NODFN1 / CNDFN1 become calls of linear tables of the model (formulas of T)."""

    def test_node_capacity_with_nodfn1(self, reader: ESATANReader) -> None:
        reader.parse_arrays("$REAL\nCp_DUT(2,2) = 0.0, 1000.0, 100.0, 1100.0;\n")
        reader.parse_nodes("D1 = 'x', T = 25.0, C = 9.76D-06 * NODFN1(T1, Cp_DUT, 1);\n")
        # Capacity is left at its default until the formulas are attached.
        node = reader._tmm.nodes.get_node_from_node_num(1)
        assert node.C == 0.0
        reader._apply_pending_formulas()
        # Cp at 25 degC: 1025.
        assert reader._tmm.nodes.get_C(1) == pytest.approx(9.76e-6 * 1025.0)
        assert len(list(reader._tmm.formulas.formulas)) == 1

    def _two_nodes(self, reader: ESATANReader) -> None:
        for nn, t in [(1, 25.0), (2, 50.0)]:
            n = pc.tmm.Node(nn)
            n.T = t + 273.15
            reader._tmm.add_node(n)

    def test_conductor_with_cndfn1(self, reader: ESATANReader) -> None:
        reader.parse_arrays("$REAL\nk(2,2) = 0.0, 1.0, 100.0, 2.0;\n")
        self._two_nodes(reader)
        reader.parse_conductors("GL(1,2) = CNDFN1(T1, T2, k, 1) * 9.530846D-03;\n")
        reader._apply_pending_formulas()
        # k at the mean temperature, 37.5 degC: 1.375.
        value = reader._tmm.conductive_couplings.get_coupling_value(1, 2)
        assert value == pytest.approx(1.375 * 9.530846e-3)
        assert len(list(reader._tmm.formulas.formulas)) == 1

    def test_parallel_conductor_with_cndfn1_keeps_numeric_sum(self, reader: ESATANReader) -> None:
        reader.parse_arrays("$REAL\nk(2,2) = 0.0, 1.0, 100.0, 2.0;\n")
        self._two_nodes(reader)
        reader.parse_conductors(
            "GL(1,2) = 0.5;\nGL(1,2) = CNDFN1(T1, T2, k, 1) * 9.530846D-03;\nGL(2,1) = 0.25;\n"
        )
        reader._apply_pending_formulas()
        # One formula for the pair: its numeric conductors and the table call.
        value = reader._tmm.conductive_couplings.get_coupling_value(1, 2)
        assert value == pytest.approx(0.75 + 1.375 * 9.530846e-3)
        assert len(list(reader._tmm.formulas.formulas)) == 1


# ------------------------------------------------------- stage 4 additions


class TestNodeValues:
    def test_empty_position_is_left_unset(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D4, , 3.0;\n")
        node = reader._tmm.nodes.get_node_from_node_num(4)
        # The empty position is T; 3.0 keeps its own position, C.
        assert node.T == 0.0
        assert pytest.approx(3.0) == node.C
        assert reader.diagnostics.codes() == {"DECK_EMPTY_VALUE", "DECK_NODE_WITHOUT_TEMPERATURE"}

    def test_negative_attribute_in_expression(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D1 = 'a', T = 1.0, FX = 0.1;\nD2 = 'b', T = 2.0, FX = -0.5;\n")
        reader.parse_conductors("GL(1,2) = FX2**2;\nGR(1,2) = FX1 - FX2;\n")
        reader._apply_pending_formulas()
        tmm = reader._tmm
        assert tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(0.25)
        assert tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(0.6)


class TestParallelConductorRecord:
    def _nodes(self, reader: ESATANReader) -> None:
        reader.parse_nodes("D1, 1.0;\nD2, 2.0;\nD3, 3.0;\n")

    def test_one_info_record_per_block(self, reader: ESATANReader) -> None:
        self._nodes(reader)
        reader.parse_conductors(
            "GL(1,2) = 0.5; GL(2,1) = 0.3; GL(1,2) = 0.2;\nGR(2,3) = 0.1; GR(2,3) = 0.1;\n"
            "GL(2,3) = 1.0;\n"
        )
        (record,) = _diagnostics(reader, "DECK_PARALLEL_CONDUCTORS")
        assert record.severity is Severity.INFO
        # The pairs and how many conductors each has.
        assert "GL(1,2) x3, GR(2,3) x2" in record.message
        assert reader._tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.0)

    def test_no_record_without_parallel_conductors(self, reader: ESATANReader) -> None:
        self._nodes(reader)
        reader.parse_conductors("GL(1,2) = 0.5; GL(2,3) = 0.3;\n")
        assert not _diagnostics(reader, "DECK_PARALLEL_CONDUCTORS")

    def test_symbolic_parallel_conductor_counted(self, reader: ESATANReader) -> None:
        self._nodes(reader)
        reader.parse_constants("$REAL\n  k = 2.0;\n")
        reader.parse_conductors("GL(1,2) = k; GL(1,2) = 0.5;\n")
        (record,) = _diagnostics(reader, "DECK_PARALLEL_CONDUCTORS")
        assert "GL(1,2) x2" in record.message


class TestOperationsBlocks:
    def test_one_warning_per_block_with_its_count(self, reader: ESATANReader) -> None:
        reader.parse_initial("C a comment\n      T1 = 5.0\n      QI2 = 1.0  # load\n\n")
        reader.parse_variables1("      QR4 = 0.05 * T1\n")
        initial, variables1 = _diagnostics(reader, "DECK_OPERATIONS_NOT_APPLIED")
        assert initial.message.startswith("$INITIAL: 2 statements")
        assert variables1.message.startswith("$VARIABLES1: 1 statement")
        assert initial.severity is Severity.WARNING

    def test_no_warning_for_a_block_of_comments(self, reader: ESATANReader) -> None:
        reader.parse_execution("C nothing here\n# nor here\n")
        assert not reader.diagnostics.codes()


class TestModelHeader:
    _BODY = "$NODES\nD1 = 'a', T = 1.0, C = 1.0;\n"

    def test_submodel_after_the_blocks_raises(self, reader: ESATANReader, tmp_path: Path) -> None:
        # A submodel comes before the blocks of the model that holds it (test_deck_submodels).
        deck = tmp_path / "two.d"
        deck.write_text(
            f"$MODEL MAIN\n{self._BODY}$MODEL SUBA\n{self._BODY}$ENDMODEL SUBA\n$ENDMODEL MAIN\n"
        )
        with pytest.raises(EsatanParseError, match="SUBA comes after the blocks of MAIN"):
            reader.parse_analysis_file(deck)

    @pytest.mark.parametrize(
        ("copy", "keyword"),
        [
            ("$ELEMENT TEMPLATE\n$SUBSTITUTIONS\nA = 1.0;\n", "ELEMENT"),
            ("$EXTERNAL OTHER\n", "EXTERNAL"),
            ("$REPEAT OTHER\n", "REPEAT"),
            ("$VIRTUAL OTHER\n", "VIRTUAL"),
        ],
    )
    def test_model_copied_from_another_raises(
        self, reader: ESATANReader, tmp_path: Path, copy: str, keyword: str
    ) -> None:
        deck = tmp_path / "copy.d"
        deck.write_text(f"$MODEL MAIN\n{copy}$ENDMODEL MAIN\n")
        with pytest.raises(
            EsatanParseError, match=f"\\${keyword} defines the main model as a copy"
        ):
            reader.parse_analysis_file(deck)

    def test_commented_copy_keyword_is_ignored(self, reader: ESATANReader, tmp_path: Path) -> None:
        deck = tmp_path / "one.d"
        deck.write_text(f"$MODEL MAIN\n# $REPEAT OLD\n{self._BODY}$ENDMODEL MAIN\n")
        reader.parse_analysis_file(deck)
        assert reader._tmm.nodes.num_nodes == 1

    def test_commented_second_model_is_ignored(self, reader: ESATANReader, tmp_path: Path) -> None:
        deck = tmp_path / "one.d"
        deck.write_text(f"$MODEL MAIN\n# $MODEL OLD\n{self._BODY}$ENDMODEL MAIN\n")
        reader.parse_analysis_file(deck)
        assert reader._tmm.nodes.num_nodes == 1

    def test_model_options_are_reported(self, reader: ESATANReader, tmp_path: Path) -> None:
        deck = tmp_path / "options.d"
        deck.write_text(f"$MODEL MAIN, GLOBALFILE = lib.gbl\n{self._BODY}$ENDMODEL MAIN\n")
        diagnostics = reader.parse_analysis_file(deck)
        assert diagnostics.codes() == {"DECK_MODEL_OPTION"}
        assert "GLOBALFILE = lib.gbl" in diagnostics.items[0].message


# ------------------------------------------------------ temperature scale


def _read_deck(
    reader: ESATANReader,
    tmp_path: Path,
    body: str,
    header: str = "$MODEL MAIN",
    temperature_units: object = "auto",
) -> ESATANReader:
    deck = tmp_path / "units.d"
    deck.write_text(f"{header}\n{body}$ENDMODEL MAIN\n")
    pc.log.clear_records()
    # Invalid values are passed on purpose, to be refused.
    units = cast("TemperatureUnits", temperature_units)
    reader.parse_analysis_file(deck, temperature_units=units)
    return reader


def _t(reader: ESATANReader, node: int) -> float:
    return float(reader._tmm.nodes.get_T(node))


def _warnings(reader: ESATANReader) -> list[str]:
    return [d.message for d in reader.diagnostics if d.severity is Severity.WARNING]


class TestTemperatureScale:
    _NODES = "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\n"
    _K_DECK = "$EXECUTION\n      TABS = 0.0\n      CALL SOLVFM\n"

    def test_default_scale_is_celsius(self, reader: ESATANReader, tmp_path: Path) -> None:
        _read_deck(reader, tmp_path, self._NODES)
        assert _t(reader, 1) == pytest.approx(293.15)
        assert any(
            "TABS = 273.15" in r.message for r in pc.log.records(200) if r.level is pc.LogLevel.INFO
        )
        assert not reader.diagnostics.codes()

    @pytest.mark.parametrize(
        "setting",
        ["$EXECUTION\n      TABS = 0.0\n", "$CONSTANTS\n$CONTROL\n  TABS = 0.0;\n"],
        ids=["execution", "constants"],
    )
    def test_auto_takes_the_tabs_of_the_deck(
        self, reader: ESATANReader, tmp_path: Path, setting: str
    ) -> None:
        _read_deck(reader, tmp_path, self._NODES + setting)
        assert _t(reader, 1) == pytest.approx(20.0)
        assert reader.tabs == 0.0
        assert [d.severity for d in _diagnostics(reader, "DECK_TABS")] == [Severity.INFO]

    def test_the_tabs_of_the_deck_covers_what_comes_before_it(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        # $ARRAYS and $CONSTANTS are read before the block that sets TABS.
        body = (
            "$CONSTANTS\n  TSINK = 4.0;\n"
            "$ARRAYS\n$REAL\n  CX(2, 2)[K, .] = 200.0, 1.0, 300.0, 2.0;\n"
            "$NODES\nB2 = 'b', T = TSINK;\n"
        )
        _read_deck(reader, tmp_path, body + self._K_DECK)
        assert _t(reader, 2) == pytest.approx(4.0)
        table = reader._tmm.thermal_data.tables.get_table("CX")
        assert list(table.x) == pytest.approx([200.0, 300.0])

    def test_a_read_or_a_comment_is_not_a_setting(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        body = (
            "$EXECUTION\nC     TABS = 0.0\n      X = 200.0 + TABS  # TABS = 0.0\n"
            "      IF (TABS .EQ. 0.0) CALL SOLVFM\n      Y = 'TABS = 0.0'\n"
        )
        _read_deck(reader, tmp_path, self._NODES + body)
        assert _t(reader, 1) == pytest.approx(293.15)

    def test_auto_refuses_tabs_set_twice(self, reader: ESATANReader, tmp_path: Path) -> None:
        body = (
            "$EXECUTION\n      IF (ACASE .EQ. 1) THEN\n       TABS = 0.0\n      ENDIF\n"
            "      IF (ACASE .EQ. 2) THEN\n       TABS = 0.0\n      ENDIF\n"
        )
        with pytest.raises(EsatanParseError, match="TABS is set 2 times"):
            _read_deck(reader, tmp_path, self._NODES + body)

    def test_auto_refuses_a_tabs_in_control_and_in_an_operations_block(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        body = "$CONSTANTS\n$CONTROL\n  TABS = 0.0;\n" + self._NODES + self._K_DECK
        with pytest.raises(EsatanParseError, match=r"\(\$CONSTANTS, \$EXECUTION\)"):
            _read_deck(reader, tmp_path, body)

    def test_auto_refuses_a_tabs_that_is_not_a_number(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        with pytest.raises(EsatanParseError, match="TABS = OFFSET in \\$EXECUTION is not a number"):
            _read_deck(reader, tmp_path, self._NODES + "$EXECUTION\n      TABS = OFFSET\n")

    @pytest.mark.parametrize(
        ("units", "expected"), [("C", 293.15), ("K", 20.0), (100.0, 120.0), (0, 20.0)]
    )
    def test_explicit_scale(
        self, reader: ESATANReader, tmp_path: Path, units: object, expected: float
    ) -> None:
        _read_deck(reader, tmp_path, self._NODES, temperature_units=units)
        assert _t(reader, 1) == pytest.approx(expected)
        assert not reader.diagnostics.codes()

    def test_explicit_scale_wins_over_the_deck(self, reader: ESATANReader, tmp_path: Path) -> None:
        _read_deck(reader, tmp_path, self._NODES + self._K_DECK, temperature_units="C")
        assert _t(reader, 1) == pytest.approx(293.15)
        assert any("TABS = 0.0 in $EXECUTION is not applied" in m for m in _warnings(reader))

    def test_explicit_scale_wins_over_the_tabs_of_control(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        # 200.0 - TABS stays 200 K: TABS is the one the deck is read with.
        body = (
            "$CONSTANTS\n$CONTROL\n  TABS = 0.0;\n"
            "$NODES\nD1 = 'a', T = 20.0;\nD2 = 'b', T = 200.0 - TABS;\nD3 = 'c', T = 72.5[K];\n"
        )
        _read_deck(reader, tmp_path, body, temperature_units="C")
        assert [_t(reader, n) for n in (1, 2, 3)] == pytest.approx([293.15, 200.0, 72.5])
        assert len(_diagnostics(reader, "DECK_TABS_NOT_APPLIED")) == 1
        assert not _diagnostics(reader, "DECK_DESIGNATOR_WITH_TABS")

    def test_explicit_scale_reads_tabs_set_twice(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        body = "$EXECUTION\n      TABS = 0.0\n      TABS = 0.0\n"
        _read_deck(reader, tmp_path, self._NODES + body, temperature_units="K")
        assert _t(reader, 1) == pytest.approx(20.0)
        assert not _warnings(reader)

    @pytest.mark.parametrize("units", ["F", "c", "kelvin", True, float("nan"), None])
    def test_invalid_option(self, reader: ESATANReader, tmp_path: Path, units: object) -> None:
        with pytest.raises(ValueError, match="temperature_units must be"):
            _read_deck(reader, tmp_path, self._NODES, temperature_units=units)

    def test_tabs_in_expressions(self, reader: ESATANReader, tmp_path: Path) -> None:
        # 200.0 - TABS is 200 K in a deck of any scale.
        body = (
            "$CONSTANTS\n  TK = 250.0 - TABS;\n"
            "$NODES\nD1 = 'a', T = 200.0 - TABS;\nD2 = 'b', T = TK;\n"
            "$CONDUCTORS\nGL(1,2) = 0.001 * TABS;\n"
        )
        _read_deck(reader, tmp_path, body)
        assert _t(reader, 1) == pytest.approx(200.0)
        assert _t(reader, 2) == pytest.approx(250.0)
        couplings = reader._tmm.conductive_couplings
        assert couplings.get_coupling_value(1, 2) == pytest.approx(0.27315)

    def test_temperatures_in_formulas(self, reader: ESATANReader, tmp_path: Path) -> None:
        # The deck reads T1 = 20, so GL = 0.2 and T3 = 25 in its scale.
        body = (
            "$CONSTANTS\n  TSINK = -270.0;\n"
            "$NODES\nD1 = 'a', T = 20.0;\nB2 = 'b', T = TSINK;\nD3 = 'c', T = T1 + 5.0;\n"
            "$CONDUCTORS\nGL(1,3) = 0.01 * T1;\n"
        )
        _read_deck(reader, tmp_path, body)
        assert _t(reader, 2) == pytest.approx(3.15)
        assert _t(reader, 3) == pytest.approx(298.15)
        couplings = reader._tmm.conductive_couplings
        assert couplings.get_coupling_value(1, 3) == pytest.approx(0.2)

    def test_temperatures_in_formulas_of_a_kelvin_deck(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        body = (
            "$NODES\nD1 = 'a', T = 20.0;\nD3 = 'c', T = T1 + 5.0;\n"
            "$CONDUCTORS\nGL(1,3) = 0.01 * T1;\n"
        )
        _read_deck(reader, tmp_path, body + self._K_DECK)
        assert _t(reader, 3) == pytest.approx(25.0)
        couplings = reader._tmm.conductive_couplings
        assert couplings.get_coupling_value(1, 3) == pytest.approx(0.2)

    @pytest.mark.parametrize(
        ("deck", "expected"),
        [
            ("", [72.5, 3.15, 293.15]),
            ("$EXECUTION\n      TABS = 0.0\n", [72.5, 3.15, 293.15]),
        ],
        ids=["celsius deck", "kelvin deck"],
    )
    def test_literals_with_a_unit(
        self, reader: ESATANReader, tmp_path: Path, deck: str, expected: list[float]
    ) -> None:
        body = "$NODES\nD1 = 'a', T = 72.5[K];\nD2 = 'b', T = -270.0 [C];\nD3 = 'c', T = 20[c];\n"
        _read_deck(reader, tmp_path, body + deck)
        assert [_t(reader, n) for n in (1, 2, 3)] == pytest.approx(expected)

    def test_a_unit_in_an_expression_keeps_a_binary_minus(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        # Each literal is converted on its own: 26.85 - (-253.15) = 280 in the
        # deck's Celsius, so 553.15 K.
        body = "$NODES\nD1 = 'a', T = 300.0[K] - 20.0[K];\nD2 = 'b', T = 2.0*-20.0[C];\n"
        _read_deck(reader, tmp_path, body)
        assert _t(reader, 1) == pytest.approx(553.15)
        assert _t(reader, 2) == pytest.approx(233.15)

    @pytest.mark.parametrize(("literal", "kelvin"), [("68.0[F]", 293.15), ("540.0[R]", 300.0)])
    @pytest.mark.parametrize("deck", ["", "$EXECUTION\n      TABS = 0.0\n"])
    def test_fahrenheit_and_rankine(
        self, reader: ESATANReader, tmp_path: Path, literal: str, kelvin: float, deck: str
    ) -> None:
        _read_deck(reader, tmp_path, f"$NODES\nD1 = 'a', T = {literal};\n{deck}")
        assert _t(reader, 1) == pytest.approx(kelvin)

    def test_model_temperatures_in_kelvin(self, reader: ESATANReader, tmp_path: Path) -> None:
        # TEMP = K covers the literal temperatures of $NODES, not $CONSTANTS.
        body = (
            "$CONSTANTS\n  TSINK = -270.0;\n"
            "$NODES\nD1 = 'a', T = 300.0;\nB2 = 'b', T = TSINK;\nD3 = 'c', T = 10.0 + TSINK;\n"
            "D4 = 'd', T = 20.0[C];\n"
        )
        _read_deck(reader, tmp_path, body, header="$MODEL MAIN, TEMP = K, GLOBALFILE")
        assert [_t(reader, n) for n in (1, 2, 3, 4)] == pytest.approx([300.0, 3.15, 13.15, 293.15])
        assert "$MODEL MAIN: options 'GLOBALFILE' are not applied" in _warnings(reader)
        expressions = _diagnostics(reader, "DECK_TEMP_OPTION_EXPRESSION")
        assert any(d.message.startswith("T3 = ") for d in expressions)

    def test_model_temperatures_keep_their_unit_in_a_kelvin_deck(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        body = "$NODES\nD1 = 'a', T = 20.0;\nD2 = 'b', T = 300.0[K];\n" + self._K_DECK
        _read_deck(reader, tmp_path, body, header="$MODEL MAIN, TEMP = F")
        assert [_t(reader, n) for n in (1, 2)] == pytest.approx([266.483333333, 300.0])

    def test_model_temperatures_in_celsius(self, reader: ESATANReader, tmp_path: Path) -> None:
        _read_deck(reader, tmp_path, self._NODES, header="$MODEL MAIN, TEMP = C")
        assert _t(reader, 1) == pytest.approx(293.15)
        assert not _warnings(reader)

    def test_a_stefan_assigned_in_an_operations_block_is_a_warning(
        self, reader: ESATANReader, tmp_path: Path
    ) -> None:
        body = (
            "$NODES\nD1 = 'a', T = 20.0;\nB2 = 'b', T = 10.0;\n$CONDUCTORS\nGR(1, 2) = 0.1;\n"
            "$EXECUTION\n      STEFAN = 5.67E-8\n"
        )
        _read_deck(reader, tmp_path, body)
        assert any("STEFAN" in m and "not applied" in m for m in _warnings(reader))
