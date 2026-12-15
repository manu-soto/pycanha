"""The synthetic benchmarks (benchmarks/run.py) and the comparison of two reports (compare.py).

The suite runs once at the smoke size, in-process: every case must run with its
consistency checks or be skipped with a reason (no ray-tracing device, no
``pycanha.orbit``). The network must be the one pycanha-core's C++ suite draws,
so it is checked against a line-by-line port of that generator. compare.py is
checked on made-up reports; a comparison that could not fail would prove
nothing, so the failing cases come first.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core
import pytest

import pycanha
from pycanha import radiative as rad

if TYPE_CHECKING:
    from types import ModuleType

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
SMOKE_NODES = 4**3 + 1
# Couplings of the 4 x 4 x 4 lattice: 3 * 16 * 3 conductive, 3 * 16 * 2 two cells
# away, 3 * 4 * 9 face diagonals, 56 outer nodes to space.
SMOKE_COUPLINGS = 144 + 96 + 108 + 56
NETWORK_CASES = ("network.build", "network.build_bulk", "network.steady", "network.transient")
SCENE_CASES = ("scene.build", "scene.vf", "scene.exchange_ir", "scene.solar")


def _load(name: str) -> ModuleType:
    """A script of benchmarks/ as a module (registered, so its dataclasses resolve)."""
    module_name = f"_pycanha_benchmarks_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, BENCHMARKS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


bench = _load("run")
compare = _load("compare")


# ---------------------------------------------------------------------------- the network

_MASK = (1 << 64) - 1


class _Sequence:
    """SplitMix64 as pycanha-core's benchmark/network.cpp writes it, one draw at a time."""

    def __init__(self, seed: int) -> None:
        self._state = seed

    def next(self) -> float:
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        z ^= z >> 31
        return (z >> 11) * 2.0**-53


_CORE_OFFSETS = (
    (1, 0, 0, True),
    (0, 1, 0, True),
    (0, 0, 1, True),
    (2, 0, 0, False),
    (0, 2, 0, False),
    (0, 0, 2, False),
    (1, 1, 0, False),
    (1, 0, 1, False),
    (0, 1, 1, False),
)


def _core_nodes(side: int, random: _Sequence) -> list[tuple[float, float, float]]:
    nodes = []
    for k in range(side**3):
        temperature = 270.0 + 20.0 * random.next()
        capacity = 50.0 * math.exp(2.0 * random.next())
        load = 0.25 + 0.5 * random.next()
        nodes.append((temperature, 0.0 if k % 10 == 0 else capacity, load if k % 5 == 1 else 0.0))
    return nodes


def _core_couplings(
    side: int, random: _Sequence
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]:
    conductive: list[tuple[int, int, float]] = []
    radiative: list[tuple[int, int, float]] = []
    last, space = side - 1, side**3 + 1
    for z in range(side):
        for y in range(side):
            for x in range(side):
                node = 1 + x + side * (y + side * z)
                for dx, dy, dz, is_conductive in _CORE_OFFSETS:
                    if x + dx >= side or y + dy >= side or z + dz >= side:
                        continue
                    other = 1 + (x + dx) + side * ((y + dy) + side * (z + dz))
                    if is_conductive:
                        conductive.append((node, other, 0.05 + 0.5 * random.next()))
                    else:
                        radiative.append((node, other, 2e-3 * (0.5 + random.next())))
                if {x, y, z} & {0, last}:
                    radiative.append((node, space, 7.5e-5 * side * (0.5 + random.next())))
    return conductive, radiative


def _assert_couplings(actual: Any, expected: list[tuple[int, int, float]]) -> None:
    first, second, values = (np.array(column) for column in zip(*expected, strict=True))
    np.testing.assert_array_equal(actual.first, first)
    np.testing.assert_array_equal(actual.second, second)
    np.testing.assert_allclose(actual.values, values, rtol=1e-15, atol=0.0)


def test_the_generator_is_splitmix64() -> None:
    # The published first output of SplitMix64 from the seed 0.
    assert bench.splitmix64(0, 1)[0] == (0xE220A8397B1DCDAF >> 11) * 2.0**-53
    random = _Sequence(0x5EED + 7)
    np.testing.assert_array_equal(
        bench.splitmix64(0x5EED + 7, 500), [random.next() for _ in range(500)]
    )


@pytest.mark.parametrize("side", [2, 4, 5])
def test_the_network_is_the_one_of_the_core_suite(side: int) -> None:
    random = _Sequence(0x5EED + side)
    nodes = _core_nodes(side, random)
    conductive, radiative = _core_couplings(side, random)
    data = bench.make_network(side)
    assert data.space == side**3 + 1
    np.testing.assert_array_equal(data.numbers, np.arange(1, side**3 + 1))
    temperature, capacity, load = (np.array(column) for column in zip(*nodes, strict=True))
    np.testing.assert_allclose(data.temperature, temperature, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(data.capacity, capacity, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(data.load, load, rtol=1e-15, atol=0.0)
    _assert_couplings(data.conductive, conductive)
    _assert_couplings(data.radiative, radiative)


# ---------------------------------------------------------------------------- the smoke run


@pytest.fixture(scope="module")
def smoke_report() -> dict[str, Any]:
    report: dict[str, Any] = bench.run_benchmarks("smoke", repeat=1, label="pytest")
    return report


def _cases(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {case["name"]: case for case in report["cases"]}


def test_the_report_has_the_schema_compare_reads(smoke_report: dict[str, Any]) -> None:
    assert smoke_report["schema"] == "pycanha-benchmarks/1"
    assert smoke_report["suite"] == "pycanha"
    assert set(smoke_report["versions"]) == {"pycanha", "pycanha_core"}
    assert smoke_report["versions"]["pycanha_core"] == pycanha_core.__version__
    if Path(pycanha.__file__).resolve().is_relative_to(BENCHMARKS.parent):
        # Imported from this tree: its version, whatever pycanha is installed beside it.
        pyproject = tomllib.loads((BENCHMARKS.parent / "pyproject.toml").read_text("utf-8"))
        assert smoke_report["versions"]["pycanha"] == pyproject["project"]["version"]
    assert smoke_report["repeat"] == 1
    assert smoke_report["sizes"]["name"] == "smoke"
    assert [case["name"] for case in smoke_report["cases"]] == [c.name for c in bench.CASES]
    json.dumps(smoke_report, allow_nan=False)


def test_no_case_failed(smoke_report: dict[str, Any]) -> None:
    failed = {c["name"]: c["note"] for c in smoke_report["cases"] if c["status"] == "failed"}
    assert failed == {}


def test_the_network_cases_ran(smoke_report: dict[str, Any]) -> None:
    cases = _cases(smoke_report)
    for name in NETWORK_CASES:
        case = cases[name]
        assert case["status"] == "ok", (name, case["note"])
        assert len(case["times"]) == 1
        assert case["size"] == SMOKE_NODES
    assert cases["network.build"]["result"] == SMOKE_COUPLINGS
    assert cases["network.build_bulk"]["result"] == SMOKE_COUPLINGS
    for name in ("network.steady", "network.transient"):
        assert 3.0 < cases[name]["result"] < 2000.0


def test_the_radiative_cases_ran_or_were_skipped_for_a_reason(
    smoke_report: dict[str, Any],
) -> None:
    cases = _cases(smoke_report)
    gpu = rad.is_available()
    for name in SCENE_CASES:
        case = cases[name]
        if gpu:
            assert case["status"] == "ok", (name, case["note"])
            assert case["size"] > 0
        else:
            assert (case["status"], case["note"]) == ("skipped", "no ray-tracing device")
    orbit = cases["orbit.loads"]
    reason = bench.orbit_missing()
    if reason is None and gpu:
        assert orbit["status"] == "ok", orbit["note"]
        assert orbit["size"] == 2
        assert orbit["result"] > 0.0
    else:
        assert orbit["status"] == "skipped"
        assert orbit["note"] == (reason or "no ray-tracing device")


# ---------------------------------------------------------------------------- compare.py


def _report(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": "pycanha-benchmarks/1",
        "suite": "test",
        "machine": {"os": "test", "cpu_threads": 1, "device": "test"},
        "cases": cases,
    }


def _case(
    name: str, times: list[float], status: str = "ok", size: float = 100, result: float = 1.0
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "size": size,
        "times": times,
        "result": result,
        "note": "",
    }


def _compare(
    folder: Path,
    capsys: pytest.CaptureFixture[str],
    base: list[dict[str, Any]],
    head: list[dict[str, Any]],
    *extra: str,
) -> tuple[int, str]:
    base_path, head_path = folder / "base.json", folder / "head.json"
    base_path.write_text(json.dumps(_report(base)), encoding="utf-8")
    head_path.write_text(json.dumps(_report(head)), encoding="utf-8")
    code = compare.main([str(base_path), str(head_path), *extra])
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def test_compare_fails_a_case_twice_as_slow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _compare(
        tmp_path,
        capsys,
        [_case("network.transient", [1.0, 1.1])],
        [_case("network.transient", [2.0, 2.2])],
    )
    assert code == 1
    assert "SLOWER" in out


def test_compare_fails_a_case_that_failed_in_head(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _compare(
        tmp_path, capsys, [_case("scene.vf", [0.5])], [_case("scene.vf", [], status="failed")]
    )
    assert code == 1
    assert "FAILED" in out


def test_compare_passes_ten_percent_within_the_default_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _compare(
        tmp_path,
        capsys,
        [_case("network.transient", [1.0])],
        [_case("network.transient", [1.1, 1.05])],
    )
    assert code == 0
    assert "same" in out


def test_compare_with_a_stricter_threshold_catches_ten_percent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = _compare(
        tmp_path,
        capsys,
        [_case("network.transient", [1.0])],
        [_case("network.transient", [1.1])],
        "--threshold",
        "1.05",
    )
    assert code == 1


def test_compare_passes_a_faster_case(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _compare(
        tmp_path, capsys, [_case("network.steady", [2.0])], [_case("network.steady", [0.5])]
    )
    assert code == 0
    assert "faster" in out


def test_compare_does_not_judge_cases_under_the_min_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _compare(
        tmp_path, capsys, [_case("network.build", [0.001])], [_case("network.build", [0.01])]
    )
    assert code == 0
    assert "too short" in out


def test_compare_passes_a_case_skipped_in_head(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _compare(
        tmp_path, capsys, [_case("scene.solar", [1.0])], [_case("scene.solar", [], "skipped")]
    )
    assert code == 0
    assert "skipped" in out


def test_compare_does_not_compare_different_sizes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _compare(
        tmp_path,
        capsys,
        [_case("scene.vf", [1.0], size=100)],
        [_case("scene.vf", [3.0], size=200)],
    )
    assert code == 0
    assert "size differs" in out


def test_compare_reports_a_changed_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _compare(
        tmp_path,
        capsys,
        [_case("orbit.loads", [1.0], result=10.0)],
        [_case("orbit.loads", [1.0], result=12.0)],
    )
    assert code == 0
    assert "result 10 -> 12" in out


def test_compare_writes_a_markdown_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _compare(tmp_path, capsys, [_case("a", [1.0])], [_case("a", [1.0])], "--markdown")
    assert code == 0
    assert out.startswith("| case |")


def test_compare_reads_the_reports_of_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [tmp_path / "base.json", tmp_path / "head.json"]
    for path in paths:
        assert bench.main(["--smoke", "--case", "network.build", "--json", str(path)]) == 0
    capsys.readouterr()
    assert compare.main([str(path) for path in paths]) == 0
    assert "network.build" in capsys.readouterr().out


def test_run_refuses_an_unknown_size() -> None:
    with pytest.raises(SystemExit) as raised:
        bench.parse(["--size", "huge"])
    assert raised.value.code == 2
