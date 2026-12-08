"""The held-out seal (PRD §5.3 invariant 6): the 6 held-out matches are read once, in the final frozen evaluation.

Every harness that turns tracking matches into items calls ``check_matches`` before it opens a tracking file. A list
with a held-out match passes only when the caller sets ``--final-sealed-run`` (``final_sealed_run=True``) and the
environment has ``HALO_FINAL_EVAL=1``; anything else raises ``SealedError`` before any file is read. Dry runs use the
development matches or the calibration matches.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterable

# Standard library only, so the vLLM venv imports it; tests check these against ``tracking_data``.
HELD_OUT = ("2010085", "2011166", "2013725", "2015213", "2016236", "2017461")
DEVELOPMENT = ("2006363", "2007448", "2007721")
CALIBRATION = ("J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9", "1874553", "1886347", "1899585",
               "1925299", "1927964", "1953632", "1959846", "1986691", "1996436", "1996435", "2006229")  # fmt: skip
ENV_FLAG = "HALO_FINAL_EVAL"
CLI_FLAG = "--final-sealed-run"
MATCH_SETS = {"development": DEVELOPMENT, "calibration": CALIBRATION, "held_out": HELD_OUT}


class SealedError(PermissionError):
    """A held-out match was asked for outside the single final frozen evaluation run."""


def final_run_allowed(final_sealed_run: bool, environ: dict | None = None) -> bool:
    env = os.environ if environ is None else environ
    return bool(final_sealed_run) and env.get(ENV_FLAG) == "1"


def check_matches(
    matches: Iterable[str], final_sealed_run: bool = False, environ: dict | None = None
) -> tuple[str, ...]:
    """``matches`` as a tuple, or ``SealedError`` when it holds a held-out match and the final run is not armed."""
    out = tuple(str(m) for m in matches)
    sealed = sorted(set(out) & set(HELD_OUT))
    if sealed and not final_run_allowed(final_sealed_run, environ):
        raise SealedError(
            f"held-out matches {sealed} are sealed until the single final frozen evaluation run: "
            f"pass {CLI_FLAG} and set {ENV_FLAG}=1 (PRD §5.3 invariant 6)"
        )
    return out


def parse_matches(text: str) -> tuple[str, ...]:
    """A comma list of match ids, or the name of a set (``development``, ``calibration``, ``held_out``)."""
    text = text.strip()
    if text in MATCH_SETS:
        return MATCH_SETS[text]
    return tuple(m.strip() for m in text.split(",") if m.strip())


def add_args(ap: argparse.ArgumentParser, default: str = "development") -> None:
    ap.add_argument(
        "--matches",
        default=default,
        help="comma list of match ids or development|calibration|held_out (held_out is sealed)",
    )
    ap.add_argument(CLI_FLAG, dest="final_sealed_run", action="store_true",
                    help=f"the single final frozen evaluation run; also needs {ENV_FLAG}=1")  # fmt: skip


def matches_from_args(args: argparse.Namespace) -> tuple[str, ...]:
    return check_matches(parse_matches(args.matches), args.final_sealed_run)
