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
# The transfer sets (M5 basketball, M8 RoboCup SSL, M10a poker, M10b drone; the ladder's R1 gambles, R3 exam questions
# and the m10a_ladder bet ladder): sealed like the held-out matches. Any path under a directory with one of these names
# inside an ``eval`` directory is refused before it is opened. Development splits (``r1_dev`` ...) are other names.
TRANSFER_SETS = ("m5", "m8", "m10a", "m10b", "r1", "r3", "m10a_ladder")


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


def is_transfer_path(path: str | os.PathLike) -> bool:
    """True when ``path`` lies in a sealed transfer set: ``.../eval/<m5|m8|m10a|m10b>/...`` (case insensitive)."""
    parts = [x.lower() for x in os.path.normpath(os.path.abspath(os.fspath(path))).split(os.sep)]
    return any(parts[i] == "eval" and parts[i + 1] in TRANSFER_SETS for i in range(len(parts) - 1))


def check_transfer_path(
    path: str | os.PathLike, final_sealed_run: bool = False, environ: dict | None = None
) -> str:
    """``path`` as a string, or ``SealedError`` when it is in a sealed transfer set and the final run is not armed.
    Call it BEFORE any open, stat-for-content or hash of the file."""
    if is_transfer_path(path) and not final_run_allowed(final_sealed_run, environ):
        raise SealedError(
            f"{os.fspath(path)} is in a sealed transfer set {TRANSFER_SETS}: it is read once, in the single final "
            f"frozen evaluation run: pass {CLI_FLAG} and set {ENV_FLAG}=1"
        )
    return os.fspath(path)


def refuse_sealed_overwrite(out_dir: str | os.PathLike) -> None:
    """A generator never writes into a sealed transfer set directory (a regeneration would replace the frozen items)."""
    if is_transfer_path(out_dir):
        raise SealedError(f"{os.fspath(out_dir)} is a sealed transfer set: generators write only to a new directory")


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
