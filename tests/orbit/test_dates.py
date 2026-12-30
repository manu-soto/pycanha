"""Dates in the scales of orbit files, and the Earth frames of a date."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from pycanha import orbit as orb
from pycanha.orbit._dates import Instant
from pycanha.orbit._frames import to_j2000


def test_one_instant_in_every_scale() -> None:
    """2017 began 37 s behind TAI: TT is 32.184 s ahead of TAI and GPS 19 s behind it."""
    start = Instant.from_text("2017-01-01T00:00:00")
    for text, system in (
        ("2017-001T00:00:00Z", "UTC"),
        ("2017-01-01T00:00:37", "TAI"),
        ("2017-01-01T00:00:18.000", "GPS"),
        ("2017-01-01T00:01:09.184", "TT"),
        ("2017-01-01T00:01:09.184", "TDB"),
    ):
        assert Instant.from_text(text, system) == start, system
        assert Instant.from_text(text, system).utc_text() == "2017-01-01T00:00:00Z"
    # GPS time had no difference with UTC when it began
    gps = Instant.from_text("1980-01-06T00:00:00", "GPS")
    assert gps.utc_text() == "1980-01-06T00:00:00Z"
    assert Instant.from_text("2000-01-01T12:00:00", "TT").centuries == 0.0


def test_a_leap_second_counts() -> None:
    before = Instant.from_text("2016-12-31T23:59:50")
    inside = Instant.from_text("2016-12-31T23:59:60.25")
    after = Instant.from_text("2017-01-01T00:00:10")
    assert (inside.seconds_since(before), after.seconds_since(before)) == (10.25, 21.0)
    assert inside.utc_text() == "2016-12-31T23:59:60.25Z"
    with pytest.raises(ValueError, match="no date"):
        Instant.from_text("2016-12-31T23:59:60", "TAI")
    with pytest.raises(ValueError, match="no date"):
        Instant.from_text("2026-12-31T23:59:60")


def test_every_leap_second() -> None:
    """TAI - UTC of the IERS file ``leap-seconds.list``: 10 s and then one more at each of these
    times, in seconds from 1900 as the file gives them."""
    since_1900 = [2272060800, 2287785600, 2303683200, 2335219200, 2366755200, 2398291200]
    since_1900 += [2429913600, 2461449600, 2492985600, 2524521600, 2571782400, 2603318400]
    since_1900 += [2634854400, 2698012800, 2776982400, 2840140800, 2871676800, 2918937600]
    since_1900 += [2950473600, 2982009600, 3029443200, 3076704000, 3124137600, 3345062400]
    since_1900 += [3439756800, 3550089600, 3644697600, 3692217600]
    for ahead, seconds in enumerate(since_1900, start=10):
        day = date(1900, 1, 1) + timedelta(seconds=seconds)
        assert Instant.from_text(f"{day}T00:00:00").second == ahead
        if ahead > 10:
            before = Instant.from_text(f"{day - timedelta(days=1)}T00:00:00")
            assert before.second == ahead - 1


def test_the_text_of_a_date_is_kept_to_the_nanosecond() -> None:
    for text in ("2026-12-28T23:59:59.999999999Z", "2028-02-29T00:00:00.1Z"):
        assert Instant.from_text(text).utc_text() == text
    assert Instant.from_text("2028-366T10:20:30.5").utc_text() == "2028-12-31T10:20:30.5Z"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("2026-12-28", "such as"),
        ("2026-12-28 12:00:00", "such as"),
        ("2026-12-28T12:00:00+01:00", "such as"),
        ("2026-02-30T12:00:00", "no date"),
        ("2026-366T12:00:00", "no date"),
        ("2026-000T12:00:00", "no date"),
        ("2026-12-28T24:00:00", "no date"),
        ("2026-12-28T12:00:60", "no date"),
        ("1969-07-20T20:17:40", "1972"),
    ],
)
def test_what_is_no_date(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Instant.from_text(text)


def test_frames_of_a_date_against_published_vectors() -> None:
    """One position in four frames, 2004-04-06T07:51:28.386009 UTC.

    TOD, MOD and J2000: Vallado, Seago and Seidelmann, "Implementation Issues Surrounding the New
    IAU Reference Systems for Astrodynamics", AAS 06-134. TEME: Vallado, Crawford, Hujsak and
    Kelso, "Revisiting Spacetrack Report #3", AIAA 2006-6753, appendix C.
    """
    centuries = np.array([Instant.from_text("2004-04-06T07:51:28.386009").centuries])
    j2000 = np.array([5102.5096000, 6123.0115200, 6378.1363000])
    for frame, position, metres in (
        ("MOD", (5094.0290167, 6127.8709363, 6380.2478885), 0.001),
        ("TOD", (5094.5147804, 6127.3664612, 6380.3445328), 2.0),
        ("TEME", (5094.18016210, 6127.64465950, 6380.34453270), 2.0),
    ):
        turned = to_j2000(frame, centuries)[0] @ np.array(position)
        assert np.linalg.norm(turned - j2000) * 1e3 < metres, frame


def test_the_sun_of_a_date() -> None:
    """Against the ephemeris of the Earth in the SOFA library, ``eraEpv00`` of ERFA 2.0.1."""
    for epoch, published in (
        ("1980-03-21T00:00:00", (0.9961584, 0.0130172, 0.0056462)),
        ("2006-04-02T00:00:00", (0.9775087, 0.1911638, 0.0828768)),
        ("2026-12-28T00:00:00", (0.1005783, -0.8975652, -0.3890765)),
        ("2050-09-01T00:00:00", (-0.9363731, 0.3457303, 0.1498597)),
    ):
        sun = orb.Sun(epoch=epoch).position(0.0)[0] / orb.ASTRONOMICAL_UNIT
        assert np.linalg.norm(sun) == pytest.approx(np.linalg.norm(published), rel=1e-4)
        off = np.cross(sun, published) / np.linalg.norm(published) ** 2
        assert np.degrees(np.linalg.norm(off)) < 0.015


def test_the_sun_moves_with_the_clock() -> None:
    """From 2 April 2006 to the solstice of June, on the 21st at 12:26 UTC."""
    solstice = Instant.from_text("2006-06-21T12:26:00")
    later = solstice.seconds_since(Instant.from_text("2006-04-02T00:00:00"))
    x, y, z = orb.Sun(epoch="2006-04-02T00:00:00").position([0.0, later])[1]
    assert np.degrees(np.arctan2(z, np.hypot(x, y))) == pytest.approx(23.44, abs=0.01)
    assert np.degrees(np.arctan2(y, x)) == pytest.approx(90.0, abs=0.12)  # the axes are of 2000


def test_an_epoch_places_the_sun_alone() -> None:
    for name in ("right_ascension", "declination", "distance", "precession_rate", "reference_time"):
        given: dict[str, float] = {name: 1.0}
        with pytest.raises(ValueError, match="epoch gives the place"):
            orb.Sun(epoch="2026-12-28T12:00:00", **given)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="such as"):
        orb.Sun(epoch="28/12/2026")
