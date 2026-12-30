"""The verification cases (verification/), with few rays."""

from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING

import pytest
from verification.__main__ import CASES, main
from verification.checks import Case, Check, converging, run_case

if TYPE_CHECKING:
    from pathlib import Path

from pycanha import radiative

#: Rays per surface. The tolerance of a traced result follows the number.
RAYS = 20_000


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_verification_case(case: Case) -> None:
    if case.needs_gpu and not radiative.is_available():
        pytest.skip("no ray-tracing device")
    checks = case.run(RAYS)
    assert checks
    wrong = [
        f"{check.quantity}: {check.value} for {check.reference} +- {check.tolerance}"
        for check in checks
        if not check.passed
    ]
    assert not wrong


def test_a_result_that_is_not_a_number_does_not_pass() -> None:
    assert not Check("temperature", math.nan, 300.0, 1.0).passed


def test_a_first_order_result_does_not_pass_for_second_order() -> None:
    value, order = converging("temperature", [304.0, 302.0, 301.0], 300.0, "K")
    assert value.passed
    assert order.value == pytest.approx(1.0)
    assert not order.passed


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--case", "nafems_t5"], "no case has nafems_t5"),
        (["--case", "nafems_t2", "--csv", "table.csv"], "without --case"),
    ],
)
def test_a_run_that_would_leave_cases_out_is_refused(
    arguments: list[str],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["verification", *arguments])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 2
    assert message in capsys.readouterr().err


def test_the_table_is_not_written_without_every_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    table = tmp_path / "table.csv"
    case = Case("traced", "", "", lambda _rays: [], needs_gpu=True)
    monkeypatch.setattr("verification.__main__.CASES", (case,))
    monkeypatch.setattr(radiative, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["verification", "--csv", str(table)])
    assert main() == 1
    assert not table.exists()


def test_a_case_that_raises_is_an_error_and_not_a_pass() -> None:
    def broken(_rays: int) -> list[Check]:
        msg = "no convergence"
        raise RuntimeError(msg)

    outcome = run_case(Case("broken", "", "", broken), 1, gpu=True)
    assert outcome.status == "error"
    assert "no convergence" in outcome.error
