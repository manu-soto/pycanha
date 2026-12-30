"""Margins of the temperatures of a model against the limits of its equipment."""

from __future__ import annotations

import csv
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

import pycanha as pc
import pycanha.tmm as pm
from pycanha import margins

from . import submodels

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

ZERO = 273.15
TIMES = [0.0, 100.0, 200.0]


def transient(values: Sequence[Sequence[float]], nodes: Sequence[int] = (1, 2, 3)) -> pm.DataModel:
    """A data model with a row of temperatures [degC] for each of ``TIMES``."""
    data = pm.DataModel(list(nodes))
    data.T.resize(len(values), len(nodes))
    data.T.times[:] = TIMES[: len(values)]
    data.T.values[:] = np.array(values) + ZERO
    return data


HOT = [[50.0, 20.0, 5.0], [30.0, 35.0, 5.0], [25.0, 30.0, 5.0]]
COLD = [[10.0, 5.0, -90.0], [0.0, -5.0, -90.0], [2.0, -3.0, -90.0]]


def test_the_uncertainty_widens_the_range_on_both_sides() -> None:
    battery = margins.Equipment("Battery", [1, 2], ZERO - 10.0, ZERO + 60.0, uncertainty=5.0)
    (row,) = margins.evaluate(transient(HOT), [battery])
    # 20 degC at the coldest and 50 at the hottest, limits -10 and 60.
    assert row.lower == pytest.approx(20.0 - 5.0 - (-10.0))
    assert row.upper == pytest.approx(60.0 - (50.0 + 5.0))
    assert row.within_limits
    assert row.coldest == (pytest.approx(ZERO + 20.0), "2", "", 0.0)
    assert row.hottest == (pytest.approx(ZERO + 50.0), "1", "", 0.0)


def test_the_worst_of_several_cases_and_where_it_is() -> None:
    battery = margins.Equipment("Battery", "1-2", ZERO, ZERO + 60.0)
    table = margins.evaluate({"hot": transient(HOT), "cold": transient(COLD)}, [battery])
    (row,) = table
    assert row.coldest[1:] == ("2", "cold", 100.0)
    assert row.hottest[1:] == ("1", "hot", 0.0)
    assert row.lower == pytest.approx(-5.0)
    assert table.failures == (row,)


def test_the_times_before_the_start_are_left_out() -> None:
    battery = margins.Equipment("Battery", [1], upper=ZERO + 40.0)
    whole = margins.evaluate(transient(HOT), [battery])
    # A time that is a sum of steps, a rounding error below the one asked for.
    settled = margins.evaluate(transient(HOT), [battery], start=100.0 + 1e-10)
    assert [row.upper for row in whole] == [pytest.approx(-10.0)]
    assert [row.upper for row in settled] == [pytest.approx(10.0)]
    assert settled.rows[0].hottest.time == 100.0
    with pytest.raises(ValueError, match="no temperatures from 201 s on"):
        margins.evaluate(transient(HOT), [battery], start=201.0)


def test_a_model_gives_the_temperatures_it_holds_submodels_apart() -> None:
    model = submodels.repeated_numbers()
    # Node n of a submodel is n kelvin above the base temperature of the submodel.
    items = [
        margins.Equipment("Bare", "1-5", 280.0, 300.0),
        margins.Equipment("Panel", "PANEL:1-5 box:9", 280.0, 320.0),
    ]
    for source in (model, model.tmm):
        bare, panel = margins.evaluate(source, items)
        assert (bare.coldest, bare.hottest) == ((291.0, "1", "", None), (292.0, "2", "", None))
        assert (panel.coldest.node, panel.hottest.node) == ("panel:1", "box:9")
        assert panel.upper == pytest.approx(320.0 - 339.0)


def test_one_limit_only() -> None:
    (row,) = margins.evaluate(transient(HOT), [margins.Equipment("Tank", [3], lower=ZERO)])
    assert row.upper is None
    assert row.lower == pytest.approx(5.0)
    assert row.within_limits


@pytest.mark.parametrize("case", ["hot", "broken"])
def test_a_temperature_that_is_not_a_number_is_never_within_limits(case: str) -> None:
    broken = transient([[20.0, math.nan, 5.0]])
    cases = {"hot": transient(HOT), "broken": broken}
    item = margins.Equipment("Battery", [1, 2], ZERO, ZERO + 60.0)
    (row,) = margins.evaluate(dict(sorted(cases.items(), key=lambda one: one[0] != case)), [item])
    assert not row.within_limits
    assert row.hottest.case == "broken"


def test_a_range_with_other_nodes_in_another_case_is_an_error() -> None:
    cases = {"hot": transient(HOT), "cold": transient([[20.0, 20.0]], nodes=[1, 3])}
    with pytest.raises(ValueError, match="only one of the case 'hot' and the case 'cold' has 2"):
        margins.evaluate(cases, [margins.Equipment("Battery", "1-3", lower=ZERO)])


def test_an_interrupted_run_is_an_error() -> None:
    data = transient(COLD)
    data.T.times[2] = 0.0
    data.T.values[2] = 0.0
    for start in (None, 50.0):
        with pytest.raises(ValueError, match="was its run interrupted"):
            margins.evaluate(data, [margins.Equipment("Battery", [1], upper=300.0)], start=start)


def test_a_node_at_its_limit_is_within_it() -> None:
    for tenths in range(-1000, 1500, 7):
        limit = tenths / 10
        data = transient([[limit]], nodes=[-4])
        (row,) = margins.evaluate(data, [margins.Equipment("Unit", "-4", upper=limit + ZERO)])
        assert row.within_limits
        assert str(row.upper) == "0.0"
    data = transient([[20.0]], nodes=[-4])
    (row,) = margins.evaluate(data, [margins.Equipment("Unit", "-5--1", upper=ZERO + 19.999)])
    assert not row.within_limits


def test_a_node_that_a_case_does_not_have_is_an_error() -> None:
    cases = {"hot": transient(HOT), "small": transient([[20.0]], nodes=[1])}
    with pytest.raises(ValueError, match="Battery: the case 'small' has no node 2-3"):
        margins.evaluate(cases, [margins.Equipment("Battery", "1 2-3", lower=ZERO)])
    with pytest.raises(ValueError, match="no temperatures"):
        margins.evaluate(pm.DataModel([1]), [margins.Equipment("Battery", [1], lower=ZERO)])
    with pytest.raises(ValueError, match="no case"):
        margins.evaluate({}, [])


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({}, "give a lower limit"),
        ({"lower": -20.0, "upper": 50.0}, "not temperatures in kelvin"),
        ({"lower": 300.0, "upper": 280.0}, "above the upper"),
        ({"lower": math.nan}, "not temperatures in kelvin"),
        ({"lower": 280.0, "uncertainty": -5.0}, "zero or more"),
    ],
)
def test_limits_that_make_no_sense(limits: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        margins.Equipment("Battery", [1], **limits)


def test_the_printed_table_and_the_csv(tmp_path: Path) -> None:
    items = [
        margins.Equipment("Battery", "1-2", ZERO, ZERO + 60.0, 5.0),
        margins.Equipment("Tank", [3], lower=ZERO - 100.0),
    ]
    table = margins.evaluate({"hot": transient(HOT), "cold": transient(COLD)}, items)
    assert str(table).splitlines() == [
        "Equipment  Uncert.   Lower  Coldest  Margin  Upper  Hottest  Margin",
        "Battery        5.0     0.0     -5.0   -10.0   60.0     50.0     5.0  OUT OF LIMITS",
        "Tank           0.0  -100.0    -90.0    10.0      -      5.0       -",
        "Limits and temperatures in degC, uncertainty and margins in K.",
    ]
    table.to_csv(tmp_path / "margins.csv")
    with (tmp_path / "margins.csv").open(encoding="utf-8") as handle:
        battery, tank = csv.DictReader(handle)
    assert battery["nodes"] == "1-2"
    assert (battery["coldest_node"], battery["coldest_case"], battery["coldest_time_s"]) == (
        *("2", "cold"),
        "100",
    )
    assert (float(battery["lower_margin_K"]), battery["within_limits"]) == (-10.0, "no")
    assert (tank["upper_C"], tank["upper_margin_K"], tank["within_limits"]) == ("", "", "yes")


@pytest.mark.parametrize(
    "text",
    [
        "equipment,nodes,lower_C,upper_C,uncertainty_K,note\n"
        "Battery,1-2 panel:7,-10.5,40,5,inside\n\nTank, 3 ,,50,,\n",
        "\ufeffnodes;equipment;lower_C;upper_C;uncertainty_K\r\n"
        "1-2 panel:7;Battery;-10,5;40;5\r\n;;;;\r\n3;Tank;;50;\r\n",
        "Equipment,Nodes,lower_k,Upper_K,Uncertainty_K\n"
        "Battery,1-2 panel:7,262.65,313.15,5\nTank,3,,323.15,\n",
    ],
    ids=["celsius", "semicolons", "kelvin"],
)
def test_limits_read_from_csv(tmp_path: Path, text: str) -> None:
    path = tmp_path / "limits.csv"
    path.write_text(text, encoding="utf-8", newline="")
    battery, tank = margins.read_equipment(path)
    assert (battery.name, battery.nodes, battery.uncertainty) == ("Battery", "1-2 panel:7", 5.0)
    assert (battery.lower, battery.upper) == (pytest.approx(262.65), pytest.approx(313.15))
    assert (tank.name, tank.nodes, tank.uncertainty) == ("Tank", "3", 0.0)
    assert (tank.lower, tank.upper) == (None, pytest.approx(323.15))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("equipment,nodes,min,max\nBattery,1,0,40\n", "the columns must be"),
        ("equipment,nodes,lower_C,upper_K\nBattery,1,0,313\n", "the columns must be"),
        ("equipment,nodes,lower_C,uncertainty\nBattery,1,0,5\n", "the columns must be"),
        ("equipment,nodes,lower_C\nBattery,1,0,5\n", "line 2: it does not have as many"),
        ("equipment,nodes,lower_C,upper_C\nBattery,1,0\n", "line 2: it does not have as many"),
        ("equipment,nodes,upper_C,upper_C\nBattery,1,40,60\n", "the columns must be"),
        ("equipment,nodes,lower_C\nTank,1,0\nBattery,1,cold\n", "line 3: could not convert"),
        ("equipment,nodes,lower_C\nBattery,1..2,0\n", "line 2: Battery: '1..2' is not a node"),
        ("equipment,nodes,lower_C\nBattery,,0\n", "line 2: Battery: it has no nodes"),
        ("equipment,nodes,lower_C\nBattery,1,\n", "line 2: Battery: give a lower limit"),
    ],
)
def test_a_csv_that_cannot_be_read(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "limits.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        margins.read_equipment(path)


def test_a_csv_in_the_windows_encoding(tmp_path: Path) -> None:
    path = tmp_path / "limits.csv"
    path.write_bytes("equipment;nodes;upper_C\nBatería;1;40,5\n".encode("cp1252"))
    (battery,) = margins.read_equipment(path)
    assert (battery.name, battery.upper) == ("Batería", pytest.approx(ZERO + 40.5))


def test_it_is_reached_from_the_package() -> None:
    assert pc.margins is margins
