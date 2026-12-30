"""What the two halves of the library share: the sources and the lookup by name."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from difflib import get_close_matches


@dataclass(frozen=True)
class Source:
    """A public document, and the terms it is published under."""

    title: str
    authors: str
    report: str
    year: int
    url: str
    rights: str

    def __str__(self) -> str:
        return f"{self.authors}, {self.title}, {self.report}, {self.year}. {self.url}"


class Library[Entry](Mapping[str, Entry]):
    """The entries by name; printed, one line for each."""

    def __init__(self, entries: dict[str, Entry]) -> None:
        self._entries = entries

    def __getitem__(self, name: str) -> Entry:
        if name not in self._entries:
            close = get_close_matches(name, self._entries, n=3, cutoff=0.4)
            hint = f"; did you mean {', '.join(close)}?" if close else ""
            raise KeyError(f"the library has no {name!r}{hint}")
        return self._entries[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __str__(self) -> str:
        width = max(map(len, self._entries))
        return "\n".join(f"{name:{width}}  {entry}" for name, entry in self._entries.items())


_NASA = "Work of the US Gov. Public Use Permitted."


def _handbook(alloy: str, report: str, document: str) -> Source:
    """One of the NASA handbooks of an alloy, all by the same authors and of 1972."""
    return Source(
        title=f"Materials Data Handbook: {alloy}",
        authors="R. F. Muraca and J. S. Whittick",
        report=report,
        year=1972,
        url=f"https://ntrs.nasa.gov/citations/{document}",
        rights=_NASA,
    )


AL_2014 = _handbook("Aluminum Alloy 2014", "NASA CR-123779", "19720023885")
AL_6061 = _handbook("Aluminum Alloy 6061", "NASA CR-123772", "19720022808")
AL_7075 = _handbook("Aluminum Alloy 7075", "NASA CR-123773", "19720022809")
INCONEL_718 = _handbook("Inconel Alloy 718", "NASA CR-123774", "19720022810")
STEEL_301 = _handbook("Stainless Steel Type 301", "NASA CR-123780", "19720022812")
TI_6AL_4V = _handbook("Titanium 6Al-4V", "NASA CR-123775", "19720022814")

CRYOGENIC = Source(
    title="Cryogenic Material Properties, index of materials",
    authors="NIST",
    report="NIST cryogenics web pages",
    year=2026,
    url="https://trc.nist.gov/cryogenics/materials/materialproperties.htm",
    rights="NIST: considered public information, may be distributed or copied.",
)
COPPER = Source(
    title="Copper Wire Tables",
    authors="National Bureau of Standards",
    report="NBS Handbook 100",
    year=1966,
    url="https://nvlpubs.nist.gov/nistpubs/Legacy/hb/nbshandbook100.pdf",
    rights="Work of the US Government.",
)
STEELS = Source(
    title="Thermophysical Properties of Stainless Steels",
    authors="C. S. Kim",
    report="ANL-75-55, Argonne National Laboratory",
    year=1975,
    url="https://inldigitallibrary.inl.gov/Reports/ANL-75-55.pdf",
    rights="Prepared for the US Energy Research and Development Administration; "
    "no copyright notice.",
)
POLYMERS = Source(
    title="MISSE 6 Stressed Polymers Experiment Atomic Oxygen Erosion Data",
    authors="K. K. de Groh et al.",
    report="NASA/TM-2013-217847",
    year=2013,
    url="https://ntrs.nasa.gov/citations/20130011518",
    rights="Public Use Permitted.",
)
COATINGS = Source(
    title="Solar Absorptance and Thermal Emittance of Some Common Spacecraft "
    "Thermal-Control Coatings",
    authors="J. H. Henninger",
    report="NASA RP-1121",
    year=1984,
    url="https://ntrs.nasa.gov/citations/19840015630",
    rights=_NASA,
)
MISSE = Source(
    title="Analysis of International Space Station Vehicle Materials Exposed on Materials "
    "International Space Station Experiment From 2001 to 2011",
    authors="M. M. Finckenor, J. L. Golden and M. Kravchenko",
    report="NASA/TP-2013-217498",
    year=2013,
    url="https://ntrs.nasa.gov/citations/20140003183",
    rights="Public Use Permitted.",
)
GEOSTATIONARY = Source(
    title="End-of-Life Optical Property Predictions of White Conductive Thermal Control "
    "Coatings through Analysis of On-Orbit and Ground Based Testing Data",
    authors="M. Hasegawa, S. Freese, L. Kauder and J. Triolo",
    report="NASA GSFC, NTRS 20180000013",
    year=2011,
    url="https://ntrs.nasa.gov/citations/20180000013",
    rights="Public Use Permitted.",
)
