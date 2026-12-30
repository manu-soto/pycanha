"""Run the verification cases: python -m verification [--case TEXT] [--rays N] [--csv FILE]."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pycanha as pc

from . import conduction, orbit, radiation, transient
from .checks import Case, Outcome, report, run_case

CASES: tuple[Case, ...] = (
    *conduction.CASES,
    *transient.CASES,
    *radiation.CASES,
    *orbit.CASES,
)
#: Rays per surface: about two minutes on a processor, seconds on a graphics card.
RAYS = 1_000_000


def write_csv(path: Path, outcomes: list[Outcome]) -> None:
    """One row per check, the table of the documentation."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["Case", "Quantity", "pycanha", "Reference", "Error", "Accepted"])
        for outcome in outcomes:
            for check in outcome.checks:
                unit = f" {check.unit}" if check.unit else ""
                writer.writerow(
                    [
                        f"``{outcome.case.name}``",
                        check.quantity,
                        f"{check.value:.6g}{unit}",
                        f"{check.reference:.6g}{unit}",
                        f"{check.error:+.1e}",
                        f"{check.tolerance:.1e}",
                    ]
                )


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m verification", description=__doc__)
    parser.add_argument("--case", action="append", default=[], help="run the cases with this text")
    parser.add_argument("--rays", type=int, default=RAYS, help="rays per surface (%(default)s)")
    parser.add_argument("--csv", type=Path, help="write the results to this file")
    parser.add_argument("--list", action="store_true", help="list the cases and their sources")
    args = parser.parse_args()
    cases = [case for case in CASES if not args.case or any(t in case.name for t in args.case)]
    if not cases:
        parser.error(f"no case has {' or '.join(args.case)} in its name")
    if args.csv and args.case:
        parser.error("--csv writes the whole table: run it without --case")
    if args.list:
        for case in cases:
            print(f"{case.name}: {case.title}\n    {case.source}")
        return 0
    pc.log.set_file_output(False)
    gpu = pc.radiative.is_available()
    outcomes = []
    for case in cases:
        outcomes.append(run_case(case, args.rays, gpu=gpu))
        print(f"{case.name}: {outcomes[-1].status}", file=sys.stderr)
    print(report(outcomes))
    if args.csv:
        missing = [o.case.name for o in outcomes if not o.checks]
        if missing:
            print(f"{args.csv} not written: no results of {', '.join(missing)}", file=sys.stderr)
            return 1
        write_csv(args.csv, outcomes)
    return 0 if all(o.status in {"passed", "skipped"} for o in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
