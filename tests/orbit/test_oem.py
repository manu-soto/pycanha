"""Orbits read from OEM files: a Keplerian orbit written to one, and one of a real mission."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pycanha import log
from pycanha import orbit as orb
from pycanha.orbit._dates import Instant
from pycanha.orbit._frames import to_j2000

EARTH = orb.Planet.earth()
ORBIT = orb.Keplerian(
    perigee_altitude=5.0e5, apogee_altitude=9.0e5, inclination=63.0, raan=40.0, epoch_time=100.0
)
NADIR = orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity"))
ISS = Path(__file__).parent / "data" / "iss_2026_12_29.oem"

META = {
    "OBJECT_NAME": "CRAFT",
    "OBJECT_ID": "2026-001A",
    "CENTER_NAME": "EARTH",
    "REF_FRAME": "EME2000",
    "TIME_SYSTEM": "UTC",
}


def states(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return ORBIT.state(EARTH, ORBIT.anomaly_at(EARTH, times))


def segment(minutes: range, turn: np.ndarray | None = None, /, **meta: str) -> str:
    """A segment with one state per minute of 28 December 2026 from 12:00, in kilometres."""
    times = 60.0 * np.array(minutes)
    dates = [f"2026-12-28T{12 + m // 60:02d}:{m % 60:02d}:00.000" for m in minutes]
    rows = np.stack(states(times), axis=1) / 1e3
    if turn is not None:
        rows = np.einsum("nji,nkj->nki", turn, rows)
    values = META | {"START_TIME": dates[0], "STOP_TIME": dates[-1]} | meta
    lines = ["META_START", *(f"{k} = {v}" for k, v in values.items() if v), "META_STOP", ""]
    lines += [
        " ".join([date, *(repr(float(x)) for x in row)])
        for date, row in zip(dates, rows.reshape(-1, 6), strict=True)
    ]
    return "\n".join(lines) + "\n"


def oem(tmp_path: Path, *segments: str) -> Path:
    path = tmp_path / "craft.oem"
    head = "CCSDS_OEM_VERS = 2.0\nCOMMENT = made up\nCREATION_DATE = 2026-12-28T00:00:00\n\n"
    path.write_text(head + "\n".join(segments), encoding="utf-8")
    return path


def test_a_known_orbit_comes_back(tmp_path: Path) -> None:
    (read,) = orb.read_oem(oem(tmp_path, segment(range(200))))
    np.testing.assert_array_equal(read.time, 60.0 * np.arange(200))
    assert read.epoch == "2026-12-28T12:00:00Z"
    position, velocity = states(read.time)
    np.testing.assert_allclose(read.position, position, rtol=0, atol=1e-6)
    np.testing.assert_allclose(read.velocity, velocity, rtol=0, atol=1e-9)


def test_the_loads_of_a_read_orbit_are_those_of_the_keplerian_one(tmp_path: Path) -> None:
    """Same Sun, shadow events and attitude, at times that are not rows of the file."""
    (read,) = orb.read_oem(oem(tmp_path, segment(range(200))))
    times = orb.grid(30.0, 11000.0, step=97.0)
    both = [
        orb.Mission(
            planet=EARTH,
            sun=orb.Sun(epoch=read.epoch),
            orbit=orbit,
            attitude=NADIR,
            eclipse=orb.EclipseModel.PENUMBRA,
        ).timeline(times=times)
        for orbit in (read, ORBIT)
    ]
    file, kepler = both
    assert np.linalg.norm(file.position - kepler.position, axis=1).max() < 1.0  # metres
    np.testing.assert_allclose(file.sun_direction_body, kepler.sun_direction_body, atol=1e-6)
    np.testing.assert_allclose(file.solar_constant, kepler.solar_constant, rtol=1e-9)
    assert [e.kind for e in file.events] == [e.kind for e in kepler.events]
    assert len(file.events) == 6
    np.testing.assert_allclose(
        [e.time for e in file.events], [e.time for e in kepler.events], atol=0.001
    )


def test_the_sun_and_the_orbit_have_one_epoch(tmp_path: Path) -> None:
    (read,) = orb.read_oem(oem(tmp_path, segment(range(5))))
    log.clear_records()
    for sun in (orb.Sun(epoch="2026-12-28T12:00:00.4"), orb.Sun(right_ascension=90.0)):
        orb.Mission(planet=EARTH, sun=sun, orbit=read, attitude=NADIR)
    assert not log.records(1)
    orb.Mission(planet=EARTH, sun=orb.Sun(), orbit=read, attitude=NADIR)
    (record,) = log.records(10)
    assert 'Sun(epoch="2026-12-28T12:00:00Z")' in record.message
    for epoch in ("2026-12-28T11:00:00", "2026-12-28T13:00:00"):
        with pytest.raises(ValueError, match="is not that of the orbit"):
            orb.Mission(planet=EARTH, sun=orb.Sun(epoch=epoch), orbit=read, attitude=NADIR)


@pytest.mark.parametrize("frame", ["TOD", "TOD_EARTH", "MOD", "MOD_EARTH", "TEME", "TEMEOFDATE"])
def test_frames_of_a_date_are_turned(tmp_path: Path, frame: str) -> None:
    """Written in a frame of its dates, or of one date, the orbit comes back on J2000 axes."""
    kind = frame.removesuffix("_EARTH").removesuffix("OFDATE")
    start = Instant.from_text("2026-12-28T12:00:00").centuries
    of_date = to_j2000(kind, start + np.arange(30) * 60.0 / (36525 * 86400))
    of_epoch = np.broadcast_to(
        to_j2000(kind, np.array([Instant.from_text("2020-01-01T00:00:00").centuries])), (30, 3, 3)
    )
    epoch = "2020-01-01T00:00:00"
    for turn, meta in ((of_date, {}), (of_epoch, {"REF_FRAME_EPOCH": epoch})):
        text = segment(range(30), turn, REF_FRAME=frame, **meta)
        (read,) = orb.read_oem(oem(tmp_path, text))
        position, velocity = states(read.time)
        np.testing.assert_allclose(read.position, position, rtol=0, atol=1e-5)
        np.testing.assert_allclose(read.velocity, velocity, rtol=0, atol=1e-8)
    # and it matters: the equinox has moved a third of a degree since 2000
    untouched = segment(range(30), of_date)
    (read,) = orb.read_oem(oem(tmp_path, untouched))
    assert np.linalg.norm(read.position - states(read.time)[0], axis=1).max() > 2.0e4


@pytest.mark.parametrize("frame", ["J2000", "ICRF", "ICRF3", "GCRF", "gcrf"])
def test_frames_with_the_axes_of_j2000_are_read_as_they_are(tmp_path: Path, frame: str) -> None:
    (read,) = orb.read_oem(oem(tmp_path, segment(range(5), REF_FRAME=frame)))
    np.testing.assert_allclose(read.position, states(read.time)[0], rtol=0, atol=1e-6)


def test_the_clock_starts_at_the_epoch_asked_for(tmp_path: Path) -> None:
    """12:00:00 GPS of the file is 11:59:42 UTC."""
    path = oem(tmp_path, segment(range(30), TIME_SYSTEM="GPS"))
    (own,) = orb.read_oem(path)
    assert (own.time[0], own.epoch) == (0.0, "2026-12-28T11:59:42Z")
    (read,) = orb.read_oem(path, epoch="2026-12-28T11:00:00")
    assert read.epoch == "2026-12-28T11:00:00Z"
    np.testing.assert_array_equal(read.time, 3582.0 + own.time)


def test_a_leap_second_lengthens_the_clock(tmp_path: Path) -> None:
    """The states are 61 s apart where the texts are 60, and would not follow otherwise."""
    times = np.array([0.0, 61.0, 121.0])
    dates = ("2016-12-31T23:59:00", "2017-01-01T00:00:00", "2017-01-01T00:01:00")
    lines = segment(range(3), START_TIME=dates[0], STOP_TIME=dates[-1]).splitlines()[:-3]
    for date, state in zip(dates, np.hstack(states(times)) / 1e3, strict=True):
        lines.append(" ".join([date, *map(repr, state.tolist())]))
    (read,) = orb.read_oem(oem(tmp_path, "\n".join(lines)))
    np.testing.assert_array_equal(read.time, times)


def test_segments_share_the_clock_and_keep_their_useable_span(tmp_path: Path) -> None:
    """The second one starts with two rows for interpolation alone, and between two rows."""
    first = segment(range(31))
    second = segment(range(28, 61), USEABLE_START_TIME="2026-12-28T12:30:20")
    covariance = "COVARIANCE_START\nEPOCH = 2026-12-28T12:00:00\n1.0\n1.0 2.0\nCOVARIANCE_STOP\n"
    one, two = orb.read_oem(oem(tmp_path, first, covariance, second))
    assert (one.time[0], one.time[-1], one.epoch) == (0.0, 1800.0, "2026-12-28T12:00:00Z")
    np.testing.assert_array_equal(two.time, [1820.0, *(60.0 * np.arange(31, 61))])
    assert two.epoch == one.epoch
    np.testing.assert_allclose(two.position, states(two.time)[0], rtol=0, atol=1.0)


def test_accelerations_are_passed_over(tmp_path: Path) -> None:
    lines = segment(range(3)).splitlines()
    with_nine = "\n".join(line + " 0 0 0" if line.startswith("2026") else line for line in lines)
    (read,) = orb.read_oem(oem(tmp_path, with_nine))
    np.testing.assert_allclose(read.position, states(read.time)[0], rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("meta", "match"),
    [
        ({"REF_FRAME": "ITRF2000"}, "REF_FRAME ITRF2000 is not read, only EME2000"),
        ({"REF_FRAME": "TDR"}, "REF_FRAME TDR is not read"),
        ({"REF_FRAME": ""}, "have no REF_FRAME"),
        ({"TIME_SYSTEM": "UT1"}, "TIME_SYSTEM UT1 is not read, only UTC, TAI, GPS, TT, TDB"),
        ({"TIME_SYSTEM": ""}, "have no TIME_SYSTEM"),
        ({"CENTER_NAME": "MARS"}, "CENTER_NAME MARS is not read"),
        ({"START_TIME": "yesterday"}, "START_TIME of the metadata of line 5: a date is"),
        ({"STOP_TIME": "2026-12-28T13:00:00"}, "rows are missing"),
        ({"START_TIME": "2026-12-28T11:00:00"}, "rows are missing"),
        ({"USEABLE_STOP_TIME": "2026-12-28T12:00:00"}, "useable span .* is empty"),
    ],
)
def test_metadata_that_cannot_be_read(tmp_path: Path, meta: dict[str, str], match: str) -> None:
    path = oem(tmp_path, segment(range(5), **meta))
    with pytest.raises(ValueError, match=rf"craft\.oem: .*{match}"):
        orb.read_oem(path)


def test_rows_that_cannot_be_read(tmp_path: Path) -> None:
    text = segment(range(5))
    rows = text.splitlines()[-5:]
    for damaged, match in (
        (text.replace(rows[2], rows[2].rsplit(maxsplit=1)[0]), "line 17: a row is"),
        (text.replace(rows[2], rows[2] + "x"), "line 17: could not convert"),
        (text.replace(rows[2], rows[1]), "line 17: its date is not after"),
        (text.replace(rows[2], rows[2].replace("T", " ")), "line 17: a row is"),
        ("\n".join(text.splitlines()[:-4]), "has 1 rows"),
        (text.replace("META_START", ""), "line 13 is no keyword = value of the header: 'META_STOP"),
        (text.replace("META_START", "META_STAR"), "line 5 is no keyword = value of the header"),
        (text.replace("META_STOP", ""), "line 15 is no keyword = value of the metadata"),
        (text.replace("OBJECT_NAME =", "OBJECT_NAME"), "line 6 is no keyword"),
        ("", "no META_START"),
    ):
        with pytest.raises(ValueError, match=match):
            orb.read_oem(oem(tmp_path, damaged))
    path = tmp_path / "other"
    path.write_text('<?xml version="1.0"?>\n<oem/>\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not an OEM in text form"):
        orb.read_oem(path)


@pytest.mark.parametrize("missing", [slice(10, 18), slice(5, 165), slice(-3, None)])
def test_missing_rows_are_noticed(tmp_path: Path, missing: slice) -> None:
    """A gap of 36 minutes, one of seven orbits, and the end of the file."""
    lines = segment(range(0, 700, 4)).splitlines()
    head, rows = lines[:-175], lines[-175:]
    orb.read_oem(oem(tmp_path, "\n".join(head + rows)))
    del rows[missing]
    with pytest.raises(ValueError, match="rows are missing"):
        orb.read_oem(oem(tmp_path, "\n".join(head + rows)))


def test_a_wrong_number_is_noticed(tmp_path: Path) -> None:
    """A row cut short within its last number, which still reads as one."""
    text = segment(range(5))
    row = text.splitlines()[-1]
    whole = row.split()[-1]
    with pytest.raises(ValueError, match=r"line 19: its state is not that of line 18 60 s later"):
        orb.read_oem(oem(tmp_path, text.replace(whole, whole[: whole.index(".")] + "9")))


def test_the_file_of_the_iss() -> None:
    """Three orbits NASA published: the rows as they are, and the orbit known of the station."""
    (iss,) = orb.read_oem(ISS)
    assert iss.epoch == "2026-12-29T09:03:00Z"
    np.testing.assert_array_equal(iss.time, 240.0 * np.arange(48))
    np.testing.assert_allclose(iss.position[0], [4173680.09393868, 5363543.57207611, -238605.6856])
    normal = np.cross(iss.position, iss.velocity)
    tilt = np.degrees(np.arccos(normal[:, 2] / np.linalg.norm(normal, axis=1)))
    np.testing.assert_allclose(tilt, 51.6, atol=0.2)  # of J2000's equator, not of the date's
    # four minutes apart, the rows still give the path between them: skip every other one
    sparse = orb.Ephemeris(
        time=iss.time[::2], position=iss.position[::2], velocity=iss.velocity[::2]
    )
    skipped, _ = sparse.interpolate(iss.time[1:-1:2])
    error = np.linalg.norm(skipped - iss.position[1:-1:2], axis=1).max()
    assert error / 16.0 < 150.0  # metres; it falls as the fourth power of the step
    tl = orb.Mission(
        planet=EARTH, sun=orb.Sun(epoch=iss.epoch), orbit=iss, attitude=NADIR
    ).timeline()
    assert np.all((tl.altitude > 4.0e5) & (tl.altitude < 4.4e5))
    assert 2 <= sum(e.kind == "eclipse_entry" for e in tl.events) <= 3
