"""Stage the data the corpus generator reads for the 18 calibration matches (PRD §6.2), and nothing else.

The generator opens, per calibration match: the parsed tracking cache (``cache/idsse_<m>.npz`` or
``cache/skillcorner_<m>_105x68.npz``), the real pass and shot releases (``generate_dataset.RELEASES/<m>.json``, built
here from the raw event files when missing) and the match metadata (IDSSE ``DFL_02_01_matchinformation_*<m>.xml``, SkillCorner ``matches/<m>/<m>_match.json``). Development and
held-out matches are never staged.

    python -m halo_sport.jobs.corpus_data --out DIR            # hard-link (or copy) the files into DIR, same layout
    python -m halo_sport.jobs.corpus_data --out DIR --check    # then label one moment per match from DIR only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from halo_sport import generate_dataset as gd
from halo_sport import tracking_data as td

CALIBRATION = td.IDSSE_MATCHES + td.SC_CALIBRATION
EXCLUDED = ("2006363", "2007448", "2007721", "2010085", "2011166", "2013725", "2015213", "2016236", "2017461")


def needed_files(data: Path = td.DATA) -> list[Path]:
    """The files under ``data`` that the generator reads for the calibration matches."""
    if set(CALIBRATION) & set(EXCLUDED):
        raise RuntimeError("a development or held-out match is in the calibration list")
    out = []
    for m in CALIBRATION:
        released = gd.RELEASES / f"{m}.json"
        if data == td.DATA and not released.exists():
            gd.real_releases(m)  # reads the raw event files once
        out.append(data / released.relative_to(td.DATA))
        if m in td.IDSSE_MATCHES:
            out.append(data / "cache" / f"idsse_{m}.npz")
            out += sorted((data / "idsse").glob(f"DFL_02_01_matchinformation_*{m}.xml"))
        else:
            out.append(data / "cache" / f"skillcorner_{m}_{td.PITCH_X:g}x{td.PITCH_Y:g}.npz")
            out.append(data / "skillcorner/repo/data/matches" / m / f"{m}_match.json")
    missing = [p for p in out if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing data files: {missing}")
    return out


def stage(out: Path, data: Path = td.DATA) -> tuple[int, int]:
    """Hard-link (copy across devices) every needed file into ``out`` with the same relative path; returns the file
    count and the bytes."""
    size = 0
    files = needed_files(data)
    for src in files:
        dst = out / src.relative_to(data)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        size += src.stat().st_size
    return len(files), size


CHECK = """
from halo_sport import generate_dataset as gd
from halo_sport.decision import PerceptionConstants
found = gd.moments(gd.CALIBRATION)
consts = PerceptionConstants(key_samples=4, antithetic=True)
seen = {}
for k, m in enumerate(found):
    if m.match not in seen:
        seen[m.match] = gd._job((m, k, consts))["moment"]
assert sorted(seen) == sorted(gd.CALIBRATION), sorted(seen)
print(len(found), "moments;", len(seen), "matches labelled")
"""


def check(out: Path) -> None:
    """Label one moment of every calibration match with ``HALO_SPORT_DATA=out``, in a fresh interpreter."""
    root = Path(__file__).resolve().parents[2]
    env = os.environ | {"HALO_SPORT_DATA": str(out), "PYTHONPATH": str(root)}
    subprocess.run([sys.executable, "-c", CHECK], env=env, cwd=root, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    n, size = stage(args.out)
    sys.stdout.write(json.dumps({"files": n, "bytes": size, "out": str(args.out)}) + "\n")
    if args.check:
        check(args.out)


if __name__ == "__main__":
    main()
