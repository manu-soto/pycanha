"""Orbits from two-line elements: the lines, their checks, and the ISS against NASA's own orbit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from pycanha import orbit as orb
from pycanha.orbit._dates import Instant
from pycanha.orbit._frames import to_j2000

#: The public elements of the ISS within the three orbits of the OEM file of ``test_oem``.
LINE_1 = "1 25544U 98067A   26363.44199439  .00005721  00000-0  10797-3 0  9995"
LINE_2 = "2 25544  51.6327  53.6515 0006433 180.3438 179.7547 15.50043346602025"
ISS = Path(__file__).parent / "data" / "iss_2026_12_29.oem"


def with_checksum(line: str) -> str:
    total = sum(int(c) if c.isdigit() else c == "-" for c in line[:68]) % 10
    return line[:68] + str(total)


def test_the_elements_have_a_date_and_a_period() -> None:
    iss = orb.TwoLineElements(LINE_1, LINE_2)
    assert iss.epoch == "2026-12-29T10:36:28.315296Z"  # day 363.44199439 of 2026
    assert iss.period == pytest.approx(86400.0 / 15.50043346)
    for year, whole in (("72", "1972"), ("56", "2056")):
        line = with_checksum(LINE_1.replace(" 26363.", f" {year}  1."))
        assert orb.TwoLineElements(line, LINE_2).epoch.startswith(f"{whole}-01-01T10:36:28")


def test_the_orbit_of_the_iss_is_the_one_nasa_publishes() -> None:
    """Two sources that share neither frame nor theory: elements in TEME and NASA's states in
    EME2000. A frame left unturned would part them by 38 km and a second of time by 7.7 km."""
    pytest.importorskip("sgp4")
    (nasa,) = orb.read_oem(ISS)
    read = orb.TwoLineElements(LINE_1, LINE_2).ephemeris(nasa.time, epoch=nasa.epoch)
    assert read.epoch == nasa.epoch
    assert np.linalg.norm(read.position - nasa.position, axis=1).max() < 1.5e3  # measured 1.1 km
    assert np.linalg.norm(read.velocity - nasa.velocity, axis=1).max() < 1.5


def test_the_frame_is_that_of_each_time() -> None:
    """A month of SGP4's own output, turned time by time."""
    api = pytest.importorskip("sgp4.api")
    iss = orb.TwoLineElements(LINE_1, LINE_2)
    days = np.arange(0.0, 31.0)
    read = iss.ephemeris(86400.0 * days)
    satellite = api.Satrec.twoline2rv(LINE_1, LINE_2)
    _, position, velocity = satellite.sgp4_array(
        satellite.jdsatepoch + days, np.full(31, satellite.jdsatepochF)
    )
    turn = to_j2000("TEME", Instant.from_text(iss.epoch).centuries + days / 36525.0)
    for found, own in ((read.position, position), (read.velocity, velocity)):
        np.testing.assert_allclose(found, 1e3 * np.einsum("nij,nj->ni", turn, own), rtol=1e-8)


def test_the_clock_starts_at_the_elements_by_default() -> None:
    pytest.importorskip("sgp4")
    iss = orb.TwoLineElements(LINE_1, LINE_2)
    own = iss.ephemeris(orb.grid(0.0, iss.period, count=5))
    assert own.epoch == iss.epoch
    # 28.315296 s after 10:36 the clock of the other is at 28.315296
    other = iss.ephemeris(own.time + 28.315296, epoch="2026-12-29T10:36:00")
    np.testing.assert_allclose(other.position, own.position, rtol=0, atol=0.05)
    # one revolution later the craft is back but for the drift of its orbit
    assert np.linalg.norm(own.position[-1] - own.position[0]) < 0.01 * 6.8e6


def test_a_theory_that_breaks_down_says_so() -> None:
    pytest.importorskip("sgp4")
    falling = orb.TwoLineElements(with_checksum(LINE_1.replace(" 10797-3", " 99999-1")), LINE_2)
    with pytest.raises(ValueError, match=r"SGP4 fails at time 5\.184e"):
        falling.ephemeris([0.0, 86400.0, 86400.0 * 60])


def test_without_the_package_the_error_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sgp4.api", None)
    with pytest.raises(ImportError, match=r"pip install pycanha\[tle\]"):
        orb.TwoLineElements(LINE_1, LINE_2).ephemeris([0.0, 60.0])


def test_lines_that_are_refused() -> None:
    wrong = LINE_1[:-1] + "0"
    for first, second, match in (
        (wrong, LINE_2, "checksum 0, not its 5"),
        (LINE_2, LINE_1, "not line 1 of a TLE"),
        (LINE_1[:60], LINE_2, "not line 1 of a TLE"),
        (LINE_1, LINE_2.replace("  51.6327", " 151.63x7"), "not line 2 of a TLE"),
        (LINE_1, with_checksum(LINE_2.replace("25544", "25545")), "different satellites"),
        (with_checksum(LINE_1.replace("26363.", "26367.")), LINE_2, "no day 367 of a year"),
        (LINE_1, with_checksum(LINE_2.replace("15.50043346", "00.00000000")), "or 0 revolutions"),
        (with_checksum(LINE_1.replace("26363.", "65363.")), LINE_2, "from 1972 on"),
    ):
        with pytest.raises(ValueError, match=match):
            orb.TwoLineElements(first, second)


def test_files_with_and_without_names(tmp_path: Path) -> None:
    path = tmp_path / "stations.tle"
    path.write_text(
        f"ISS (ZARYA)   \n{LINE_1}  \n{LINE_2}\n\n{LINE_1}\n{LINE_2}\n0 ISS\n{LINE_1}\n{LINE_2}\n"
    )
    found = orb.read_tle(path)
    assert [tle.name for tle in found] == ["ISS (ZARYA)", "", "ISS"]
    assert {tle.line1 for tle in found} == {LINE_1}
    both = f"{LINE_1}\n{LINE_2}\n"
    for text, match in (
        ("", "no element set"),
        (f"{LINE_1}\n", "no elements after it: '1 25544U"),
        (f"{both}ISS\n", "no elements after it: 'ISS'"),
        (f"{both}{LINE_1[:40]}\n", "no elements after it: '1 25544U"),
        (f"ISS\n{LINE_1}\n{LINE_1}\n", "lines 2 and 3: not line 2"),
        (f"{LINE_1[:55]}\n{LINE_2}\n{both}", "lines 1 and 2: not line 1"),
        (f"ISS\n{LINE_2}\n{both}", "line 2 is a line 2 with no line 1 before it"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=match):
            orb.read_tle(path)
