"""Operations blocks run against a pycanha thermal model."""

from __future__ import annotations

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.attributes import ESATAN_NODE_ATTRS
from pycanha.io.esatan.ops import OpsRuntimeError, OpsUnsupportedError
from pycanha.io.esatan.ops.entities import (
    CONTROL_CONSTANTS,
    CONTROL_DEFAULTS,
    ThermalModelView,
)
from pycanha.io.esatan.ops.ftypes import FType, Value, type_of
from pycanha.io.esatan.ops.nodes import node_values
from pycanha.io.esatan.ops.storage import FArray, Ref
from pycanha.tmm import keys

from .blocks import run_block


@pytest.fixture
def model() -> ThermalModel:
    """Three nodes, two conductors and constants of each type (own numbers)."""
    tm = ThermalModel("ops")
    for number, temperature in ((10, 300.0), (20, 290.0), (30, 280.0)):
        node = pcc.tmm.Node(number)
        node.T = temperature
        node.C = 4.0
        tm.tmm.add_node(node)
    tm.tmm.add_conductive_coupling(10, 20, 0.5)
    tm.tmm.add_radiative_coupling(20, 30, 0.02)
    tm.tmm.parameters.add_parameter("QBase", 2.5)
    tm.tmm.parameters.add_parameter("NPASS", 3)
    tm.tmm.parameters.add_parameter("MODE", "Cold")
    return tm


def test_node_entities_read_and_write(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    run_block(view, "QI10 = QBASE * 2", "C20 = C10 + 1", "QS30 = T10 - T20")
    nodes = model.tmm.nodes
    assert nodes.get_qi(10) == 5.0
    assert nodes.get_C(20) == 5.0
    assert nodes.get_qs(30) == 10.0


def test_temperatures_are_shown_in_the_deck_units(model: ThermalModel) -> None:
    view = ThermalModelView(model, temperature_offset=273.15)
    run_block(view, "QI10 = T10", "T20 = 20.0D0")
    assert model.tmm.nodes.get_qi(10) == pytest.approx(300.0 - 273.15)
    assert model.tmm.nodes.get_T(20) == pytest.approx(293.15)


def test_a_real_literal_reaches_the_model_in_single_precision(model: ThermalModel) -> None:
    run_block(ThermalModelView(model), "QI10 = 0.1", "QI20 = 0.1D0")
    assert model.tmm.nodes.get_qi(10) == 0.10000000149011612
    assert model.tmm.nodes.get_qi(20) == 0.1


def test_conductors_in_either_node_order(model: ThermalModel) -> None:
    run_block(ThermalModelView(model), "GL(20, 10) = GL(10, 20) * 3", "GR(20, 30, 1) = 0.5D0")
    assert model.tmm.conductive_couplings.get_coupling_value(10, 20) == 1.5
    assert model.tmm.radiative_couplings.get_coupling_value(20, 30) == 0.5


def test_entity_subscripts_count_in_ascending_node_numbers(model: ThermalModel) -> None:
    run_block(ThermalModelView(model), "DO I = 0, 2", "QR10(I) = I", "END DO")
    assert [model.tmm.nodes.get_qr(n) for n in (10, 20, 30)] == [0.0, 1.0, 2.0]


def test_user_constants_keep_their_type(model: ThermalModel) -> None:
    run_block(
        ThermalModelView(model),
        "NPASS = NPASS * 2.6",
        "IF (MODE(1:2) .EQ. 'Co') MODE = 'Hot'",
        "QBASE = 7 / 2",
    )
    parameters = model.tmm.parameters
    assert parameters.get_parameter("NPASS") == 7  # 3 * 2.6 is 7.8, truncated
    assert parameters.get_parameter("MODE") == "Hot "
    assert parameters.get_parameter("QBase") == 3.0


def test_control_constants_are_typed_and_kept_in_their_store(model: ThermalModel) -> None:
    control: dict[str, Value] = {"TIMEN": 60.0}
    run_block(
        ThermalModelView(model, control=control),
        "NLOOP = 1000.7",
        "RELXCA = 0.0001",
        "OUTIME = 'NONE'",
        "QI10 = TIMEN",
    )
    assert control["NLOOP"] == 1000
    assert control["RELXCA"] == 9.999999747378752e-05  # the REAL nearest to 1E-4
    assert control["OUTIME"] == "NONE"
    assert model.tmm.nodes.get_qi(10) == 60.0
    with pytest.raises(OpsRuntimeError, match="no value"):
        run_block(ThermalModelView(model), "QI10 = DTIMEU")


def test_arrays_handed_to_the_view(model: ThermalModel) -> None:
    table = FArray("Flux", FType.DOUBLE, [(1, 2), (1, 2)], [0.0, 1.0, 10.0, 3.0])
    run_block(
        ThermalModelView(model, arrays={"Flux": table}), "QI10 = FLUX(2, 2)", "FLUX(1, 1) = -1.0D0"
    )
    assert model.tmm.nodes.get_qi(10) == 3.0
    assert table.values[0] == -1.0


def test_a_local_may_be_declared_with_an_entity_like_name(model: ThermalModel) -> None:
    run_block(ThermalModelView(model), "DOUBLE PRECISION C99", "C99 = 2", "QI10 = C99")
    assert model.tmm.nodes.get_qi(10) == 2.0


@pytest.mark.parametrize(
    ("statement", "code"),
    [
        ("QI10 = T99", "OPS_UNKNOWN_NODE"),
        ("QI10 = T30(1)", "OPS_UNKNOWN_NODE"),
        ("QI10 = GL(10, 30)", "OPS_UNKNOWN_CONDUCTOR"),
        ("QI10 = GL(10.0, 20)", "OPS_TYPE"),
        ("MODE = 1.0", "OPS_TYPE"),
    ],
)
def test_lookup_errors(model: ThermalModel, statement: str, code: str) -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        run_block(ThermalModelView(model), statement)
    assert caught.value.code == code


def test_parallel_conductors_by_sequence_number(model: ThermalModel) -> None:
    # As in ESATAN-TMS: GL(1, 2) is the first conductor of the pair,
    # GL(1, 2, 2) the second, and the solution takes their sum.
    couplings = model.tmm.conductive_couplings
    couplings.set_coupling_value(10, 20, 0.8)
    view = ThermalModelView(model, conductor_parts={("GL", 20, 10): [0.5, 0.3]})
    run_block(
        view,
        "QI10 = GL(20, 10, 2)",
        "GL(10, 20) = 0.85D0",
        "QI20 = GL(10, 20, 1)",
        "GL(20, 10, 2) = 0.55D0",
        "QI30 = GL(10, 20)",
    )
    nodes = model.tmm.nodes
    assert (nodes.get_qi(10), nodes.get_qi(20), nodes.get_qi(30)) == (0.3, 0.85, 0.85)
    assert view.conductor_parts == {("GL", 10, 20): [0.85, 0.55]}
    assert couplings.get_coupling_value(10, 20) == 0.85 + 0.55


@pytest.mark.parametrize(
    ("parts", "held", "statement", "construct"),
    [
        ([0.5, None], 0.8, "QI10 = GL(10, 20, 1)", "parallel conductor given by an expression"),
        ([0.5, None], 0.8, "GL(10, 20, 1) = 1", "parallel conductor given by an expression"),
        ([0.5, 0.3], 2.0, "QI10 = GL(10, 20, 2)", "parallel conductors changed as a whole"),
    ],
)
def test_parallel_conductors_pycanha_cannot_follow_are_refused(
    model: ThermalModel, parts: list[float | None], held: float, statement: str, construct: str
) -> None:
    model.tmm.conductive_couplings.set_coupling_value(10, 20, held)
    view = ThermalModelView(model, conductor_parts={("GL", 10, 20): parts})
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(view, statement)
    assert caught.value.construct == construct


@pytest.mark.parametrize("statement", ["QI10 = GL(10, 20, 3)", "QI10 = GL(10, 20, 0)"])
def test_a_sequence_number_the_pair_does_not_have(model: ThermalModel, statement: str) -> None:
    model.tmm.conductive_couplings.set_coupling_value(10, 20, 0.8)
    view = ThermalModelView(model, conductor_parts={("GL", 10, 20): [0.5, 0.3]})
    with pytest.raises(OpsRuntimeError) as caught:
        run_block(view, statement)
    assert caught.value.code == "OPS_UNKNOWN_CONDUCTOR"


@pytest.mark.parametrize(
    ("statement", "construct"),
    [
        ("QI10 = QAI10", "node entity QAI"),
        ("QI10 = GV(10, 20)", "GV conductor"),
        ("QI10 = GL(10, 20, 2)", "conductor sequence number above 1"),
        ("GL(10, 20) = 1", "parallel conductors"),
    ],
)
def test_forms_pycanha_does_not_hold_are_refused(
    model: ThermalModel, statement: str, construct: str
) -> None:
    view = ThermalModelView(model, parallel=[("GL", 20, 10)])
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(view, statement)
    assert caught.value.construct == construct


def test_a_control_constant_nobody_set_reads_its_default(model: ThermalModel) -> None:
    control: dict[str, Value] = {"INBALA": 5.0}
    view = ThermalModelView(model, control=control)
    names = ("STEFAN", "DAMPT", "INBALA", "WIDTH", "OUTIME")
    refs = [view.lookup(name) for name in names]
    values = [ref.get() for ref in refs if isinstance(ref, Ref)]
    assert values == [5.6686e-8, 1.0, 5.0, 80, "ALL"]
    assert control == {"INBALA": 5.0}  # reading sets nothing


@pytest.mark.parametrize("name", ["NLOOP", "RELXCA", "DTIMEI", "OUTINT"])
def test_a_control_constant_without_a_default_is_undefined(model: ThermalModel, name: str) -> None:
    ref = ThermalModelView(model).lookup(name)
    assert isinstance(ref, Ref)
    with pytest.raises(OpsRuntimeError) as caught:
        ref.get()
    assert caught.value.code == "OPS_UNDEFINED"


def test_every_default_has_the_type_of_its_constant() -> None:
    for name, value in CONTROL_DEFAULTS.items():
        assert type_of(value) is CONTROL_CONSTANTS[name][0], name


def test_the_entity_of_a_name_is_kept_while_the_nodes_are_the_same(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    kept = view.lookup("QI10")
    assert kept is not None
    assert view.lookup("QI10") is kept
    model.tmm.nodes.set_qi(10, 7.0)
    assert isinstance(kept, Ref)
    assert kept.get() == 7.0  # the value is read from the model at every use


def test_a_kept_name_follows_the_nodes_of_the_model(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    run_block(view, "QI20 = 1.0D0")
    with pytest.raises(OpsRuntimeError, match="does not exist"):
        view.lookup("QI40")
    model.tmm.add_node(pcc.tmm.Node(40))
    run_block(view, "QI40 = 2.0D0", "QI20 = 3.0D0")
    assert [model.tmm.nodes.get_qi(n) for n in (20, 40)] == [3.0, 2.0]
    model.tmm.nodes.remove_node(40)
    with pytest.raises(OpsRuntimeError, match="does not exist"):
        view.lookup("QI40")


def test_a_kept_temperature_follows_the_deck_units(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    run_block(view, "QI10 = T10")
    view.temperature_offset = 273.15
    run_block(view, "QI20 = T10")
    assert model.tmm.nodes.get_qi(10) == 300.0
    assert model.tmm.nodes.get_qi(20) == pytest.approx(300.0 - 273.15)


def _by_name(view: ThermalModelView, entity: str, numbers: list[int]) -> list[Value]:
    found = [view.lookup(f"{entity}{number}") for number in numbers]
    return [ref.get() for ref in found if isinstance(ref, Ref)]


@pytest.mark.parametrize("entity", sorted(ESATAN_NODE_ATTRS))
def test_entities_read_together_are_those_read_by_name(model: ThermalModel, entity: str) -> None:
    """In the deck's units, with a deck temperature still held and one that was changed."""
    panel = model.tmm.add_submodel("panel")
    model.tmm.add_node(pcc.tmm.Node(10), submodel=panel)
    everyone = keys.keys(model.tmm)
    for k, number in enumerate(everyone):
        keys.set_value(model.tmm, ESATAN_NODE_ATTRS[entity], number, 298.45 + k / 7)
    deck = {n: keys.get(model.tmm, "T", n) - 273.15 + 1e-14 for n in everyone[1:]}
    view = ThermalModelView(model, temperature_offset=273.15, deck_temperatures=deck)
    keys.set_value(model.tmm, "T", everyone[-1], 300.1)
    for numbers in (everyone, [30, 10, 30], []):
        together = view.node_values(entity, numbers)
        assert together == _by_name(view, entity, numbers)
        assert node_values(view, entity, numbers) == together
    if entity == "T":
        assert view.node_values("T", [everyone[1]]) == [deck[everyone[1]]]


def test_values_the_view_does_not_read_together(model: ThermalModel) -> None:
    """A user entity and a value that is not a number are read by name; so is a missing node."""
    view = ThermalModelView(model, user_node_entities={"TMIN": FType.DOUBLE})
    run_block(view, "TMIN20 = 1.5D0")
    assert view.node_values("TMIN", [10, 20]) is None
    assert node_values(view, "TMIN", [10, 20]) == [0.0, 1.5]
    model.tmm.nodes.set_T(20, float("nan"))
    assert str(node_values(view, "T", [10, 20])) == "[300.0, nan]"
    with pytest.raises(OpsRuntimeError, match="node 25") as error:
        node_values(view, "C", [10, 25])
    assert error.value.code == "OPS_UNKNOWN_NODE"
    with pytest.raises(OpsRuntimeError, match="not a nodal entity") as error:
        node_values(view, "TMAX", [10])
    assert error.value.code == "OPS_UNKNOWN_NAME"


def test_a_view_with_its_own_names_is_read_by_name(model: ThermalModel) -> None:
    class Own(ThermalModelView):
        def lookup(self, name: str) -> Ref | FArray | None:
            return super().lookup("T30" if name == "T10" else name)

    view = Own(model)
    assert view.node_values("T", [10, 20]) is None
    assert node_values(view, "T", [10, 20]) == [280.0, 290.0]


def test_a_kept_identifier_follows_the_nodes_of_the_model(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    found = view.lookup("D20")
    assert isinstance(found, Ref)
    assert found.get() == 2
    assert view.lookup("D20") is found
    model.tmm.add_node(pcc.tmm.Node(15))
    stale = view.lookup("D20")  # The view has not been told yet.
    assert isinstance(stale, Ref)
    assert stale.get() == 2
    view.refresh()
    moved = view.lookup("D20")
    assert isinstance(moved, Ref)
    assert moved.get() == 3


def test_a_label_is_read_when_it_is_asked_for(model: ThermalModel) -> None:
    view = ThermalModelView(model, labels={10: "PLATE"})
    first = view.lookup("L10")
    assert isinstance(first, Ref)
    assert view.labels is not None
    view.labels[10] = "BOX"
    second = view.lookup("L10")
    assert isinstance(second, Ref)
    assert (first.get(), second.get()) == ("PLATE", "BOX")
