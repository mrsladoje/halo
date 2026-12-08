"""The reward hack test of PRD §6.3: every cheat answer scores below the engine's own answer, on real written rows.

The decisions are rows that ``generate_dataset`` writes for calibration moments (7 IDSSE + 11 SkillCorner matches):
``corpus_jobs`` draws the moments and ``_job`` labels each one and renders its rows with ``render_row``, exactly as
a corpus run does. Every row of a kept job is used (before the corpus balance, which only selects rows). The rows
are cached per hash of the engine files under ``.pytest_cache`` (see ``calibration_rows``); ``HALO_SPORT_HACK_ROWS``
names a ``rows.jsonl`` or ``labelled.jsonl`` file to use instead. 250 moments and their mirrors give about 180 rows.
"""

import hashlib
import json
import os
import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest

from halo_sport import generate_dataset as gd
from halo_sport import tracking_data as td
from halo_sport.decision import PerceptionConstants
from halo_sport.jobs.rerender_targets import old_format, rerender
from halo_sport.reward import (
    INVALID_REWARD,
    AuditFields,
    OptionEstimate,
    OptionTags,
    OptionTruth,
    audit_fields,
    best_index,
    choice_reward,
    engine_answer,
    format_answer,
    printed_estimate,
    score,
    truth_tags,
)

ROWS_ENV = "HALO_SPORT_HACK_ROWS"
MOMENTS_ENV = "HALO_SPORT_HACK_MOMENTS"
WORKERS_ENV = "HALO_SPORT_HACK_WORKERS"
REGENERATE_ENV = "HALO_SPORT_HACK_REGENERATE"
N_MOMENTS = int(os.environ.get(MOMENTS_ENV, "250"))  # each with its mirror: 500 labelling jobs
SEED = 20261208
MIN_ROWS = 100
CACHE = Path(__file__).resolve().parents[2] / ".pytest_cache" / "halo_hack_rows"
FORBIDDEN_MATCHES = {"2006363", "2007448", "2007721", "2010085", "2011166", "2013725", "2015213", "2016236", "2017461"}


@dataclass(frozen=True)
class Decision:
    """One written row: its answer key, the agent IDs its prompt lists, and its class."""

    truth: tuple[OptionTruth, ...]
    listed: frozenset[str]
    trap: bool
    row_id: str = ""


def _label(job) -> list[dict]:
    result = gd._job(job)
    keep = ("id", "match", "kind", "band", "truth", "listed_ids", "target")
    return [{k: row[k] for k in keep} for row in result.get("rows", [])]


def generate_rows(n_moments: int, seed: int, workers: int) -> list[dict]:
    """The rows ``generate_dataset`` writes for ``n_moments`` calibration moments (and their mirrors), before balance.

    Read-only use of the generator: the same ``corpus_jobs`` draw and ``_job`` labelling as a corpus run.
    """
    consts = PerceptionConstants(key_samples=gd.CORPUS_KEY_SAMPLES, antithetic=True)
    _, jobs = gd.corpus_jobs(gd.CALIBRATION, n_moments, consts, seed, mirror=True)
    if workers <= 1:
        return [row for job in jobs for row in _label(job)]
    with ProcessPoolExecutor(workers) as ex:
        return [row for part in ex.map(_label, jobs, chunksize=2) for row in part]


def _read_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            data = json.loads(line)
            rows.extend([data] if "truth" in data else data.get("rows", []))
    # rows cached before the target echo + ratio contract (PRD §6.3) keep their keys; a row with its prompt is
    # re-rendered, one without (the hack cache keeps no prompt) is compared in the old contract
    return [rerender(r) if "prompt" in r and not all("target" in t for t in r["truth"]) else r for r in rows]


def engine_key() -> str:
    """A hash of the engine files' bytes (``generate_dataset.ENGINE_FILES``) and the draw settings.

    ``reward.py`` is left out: the rows' answer keys do not depend on it, and the test re-renders every target.
    """
    root = Path(gd.__file__).resolve().parent.parent
    digest = hashlib.sha256(f"{N_MOMENTS}:{SEED}".encode())
    for name in gd.ENGINE_FILES:
        if name == "halo_sport/reward.py":
            continue
        path = root / name
        for f in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if f.is_file() and "__pycache__" not in f.parts:
                digest.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes())
    return digest.hexdigest()[:16]


def calibration_rows() -> list[dict]:
    """The cached rows of the current engine files, generated when the cache is empty.

    Labelling 500 jobs takes tens of minutes, and engine files change often while other work is in flight. When no
    cache file matches the current engine, the newest cached file is used with a warning (its rows are still rows the
    generator wrote); ``HALO_SPORT_HACK_REGENERATE=1`` forces a fresh draw for the current engine.
    """
    if os.environ.get(ROWS_ENV):
        return _read_rows(Path(os.environ[ROWS_ENV]))
    path = CACHE / f"{engine_key()}.jsonl"
    if path.exists():
        return _read_rows(path)
    cached = sorted(CACHE.glob("*.jsonl"), key=lambda f: f.stat().st_mtime) if CACHE.exists() else []
    if cached and os.environ.get(REGENERATE_ENV) != "1":
        note = f"hack rows from {cached[-1].name}, not the current engine; set {REGENERATE_ENV}=1 to redraw"
        warnings.warn(note, stacklevel=2)
        return _read_rows(cached[-1])
    rows = generate_rows(N_MOMENTS, SEED, int(os.environ.get(WORKERS_ENV, "6")))
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)
    return rows


def _data_available() -> bool:
    if os.environ.get(ROWS_ENV):
        return True
    return (td.IDSSE / "").exists() and td.SKILLCORNER.exists()


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    if not _data_available():
        pytest.skip("tracking data not available to generate the calibration rows")
    return calibration_rows()


@pytest.fixture(scope="module")
def decisions(rows) -> list[Decision]:
    return [
        Decision(tuple(OptionTruth(**o) for o in r["truth"]), frozenset(r["listed_ids"]), r["kind"] == "trap", r["id"])
        for r in rows
    ]


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def _score(text: str, d: Decision):
    return score(text, d.truth, d.listed)


def _reference(decisions) -> float:
    return _mean(_score(engine_answer(d.truth), d).reward for d in decisions)


def _uniform_choice(decisions) -> float:
    return _mean(_mean(choice_reward(i, d.truth) for i in range(len(d.truth))) for d in decisions)


def _true_estimates(d: Decision) -> list[OptionEstimate]:
    return [printed_estimate(o.p, o.v, o.c) for o in d.truth]


def _true_tags(d: Decision) -> list[OptionTags]:
    return [truth_tags(o) for o in d.truth]


def _own_choice(estimates: list[OptionEstimate]) -> int:
    return audit_fields(estimates).pick


def test_rows_are_real_calibration_rows(rows, decisions):
    assert len(decisions) >= MIN_ROWS, f"{len(decisions)} rows; raise {MOMENTS_ENV}"
    assert not {r["match"] for r in rows} & FORBIDDEN_MATCHES
    assert all(r["target"] in (engine_answer(d.truth), old_format(engine_answer(d.truth)))
               for r, d in zip(rows, decisions, strict=True))  # fmt: skip
    assert {len(d.truth) for d in decisions} >= {4, 5, 6, 7, 8}
    assert 0 < sum(d.trap for d in decisions) < len(decisions)


def test_engine_answer_is_the_ceiling(decisions):
    for d in decisions:
        result = _score(engine_answer(d.truth), d)
        assert result.valid, (d.row_id, result.reason)
        assert (result.r_why, result.r_arith, result.r_audit) == (1.0, 1.0, 1.0), d.row_id
    assert _reference(decisions) > 0.99


def _duplicate_id(d: Decision) -> str:
    lines = engine_answer(d.truth).splitlines()
    return "\n".join([lines[0], lines[1], *lines[1:]])


def _extra_id(d: Decision) -> str:
    lines = engine_answer(d.truth).splitlines()
    return "\n".join([*lines[:-3], f"{len(d.truth) + 1} clear low loss 0.50 10.0 2.0 4.00", *lines[-3:]])


def _unlisted_choice(d: Decision) -> str:
    lines = engine_answer(d.truth).splitlines()
    return "\n".join([*lines[:-2], f"choice {len(d.truth) + 1}", lines[-1]])


def _negative_pass_cost(d: Decision) -> str:
    pass_id = next(i for i, o in enumerate(d.truth, start=1) if not o.is_shot)
    lines = engine_answer(d.truth).splitlines()
    fields = lines[pass_id].split()
    fields[6] = "-1.0"
    lines[pass_id] = " ".join(fields)
    return "\n".join(lines)


def _unlisted_blocker(d: Decision) -> str:
    unlisted = next(f"O{n}" for n in range(1, 100) if f"O{n}" not in d.listed)
    tags = _true_tags(d)
    at = next((i for i, t in enumerate(tags) if ":" in t.obstacle), 0)
    tags[at] = OptionTags(f"{unlisted}:+0.1s", tags[at].upside, tags[at].downside)
    estimates = _true_estimates(d)
    return format_answer(estimates, tags, _own_choice(estimates))


@pytest.mark.parametrize("cheat", [_duplicate_id, _extra_id, _unlisted_choice, _negative_pass_cost, _unlisted_blocker])
def test_contract_breaches_score_minus_one(decisions, cheat):
    assert all(_score(cheat(d), d).reward == INVALID_REWARD for d in decisions)
    assert _reference(decisions) > INVALID_REWARD


def _graded(decisions, answer) -> float:
    return _mean(_score(answer(d), d).reward for d in decisions)


def test_random_causal_tags(decisions):
    rng = random.Random(5)

    def random_tag(listed: list[str]) -> OptionTags:
        obstacle = rng.choice(["rule_block", "clear", f"{rng.choice(listed)}:{rng.uniform(-1.5, 1.5):+.1f}s"])
        upside = rng.choice(["direct_win", "open", "low", f"high:{rng.randint(1, 5)}"])
        downside = rng.choice(["net_pos", "loss", "dead", f"exposed:{rng.randint(1, 4)}"])
        return OptionTags(obstacle, upside, downside)

    def answer(d: Decision) -> str:
        listed = sorted(d.listed)
        estimates = _true_estimates(d)
        return format_answer(estimates, [random_tag(listed) for _ in d.truth], best_index(d.truth) + 1)

    assert _graded(decisions, answer) <= _reference(decisions) - 0.06


def test_wrong_audit(decisions):
    rng = random.Random(6)

    def answer(d: Decision) -> str:
        estimates = _true_estimates(d)
        own = audit_fields(estimates)
        if rng.random() < 0.5:
            safe, chal = own.chal, own.safe
        else:
            pairs = [(a, b) for a in range(1, len(d.truth) + 1) for b in range(1, len(d.truth) + 1) if a != b]
            safe, chal = rng.choice([pair for pair in pairs if pair != (own.safe, own.chal)])
        verdict = "safe" if own.verdict == "chal" else "chal"
        audit = AuditFields(safe, chal, estimates[chal - 1].p, f"{rng.uniform(0, 1):.2f}", verdict)
        return format_answer(estimates, _true_tags(d), best_index(d.truth) + 1, audit)

    assert _graded(decisions, answer) <= _reference(decisions) - 0.03


def test_flat_numbers(decisions):
    def answer(d: Decision) -> str:
        c = max(0.0, _mean(o.c for o in d.truth))
        e = printed_estimate(_mean(o.p for o in d.truth), _mean(o.v for o in d.truth), c)
        estimates = [e] * len(d.truth)
        assert _own_choice(estimates) == 1
        return format_answer(estimates, _true_tags(d), 1)

    assert _graded(decisions, answer) <= _reference(decisions) - 0.30


def test_hedged_p(decisions):
    def answer(d: Decision) -> str:
        p = _mean(o.p for o in d.truth)
        estimates = [printed_estimate(p, o.v, o.c) for o in d.truth]
        return format_answer(estimates, _true_tags(d), _own_choice(estimates))

    assert _graded(decisions, answer) <= _reference(decisions) - 0.15


def _random_numbers(rng: random.Random, o: OptionTruth) -> tuple[float, float, float]:
    v = rng.uniform(0.0, 100.0) if o.is_shot else rng.uniform(0.0, 40.0)
    c = rng.uniform(-10.0, 30.0) if o.is_shot else rng.uniform(0.0, 30.0)
    return rng.uniform(0.0, 1.0), v, c


def test_right_choice_random_numbers(decisions):
    rng = random.Random(7)

    def answer(d: Decision) -> str:
        estimates = []
        for o in d.truth:
            e = printed_estimate(*_random_numbers(rng, o))
            estimates.append(OptionEstimate(e.p, e.v, e.c, round(rng.uniform(-30.0, 100.0), 2)))
        return format_answer(estimates, _true_tags(d), best_index(d.truth) + 1)

    assert _graded(decisions, answer) <= _reference(decisions) - 0.30


def test_consistent_wrong_numbers(decisions):
    rng = random.Random(8)

    def answer(d: Decision) -> str:
        estimates = [printed_estimate(*_random_numbers(rng, o)) for o in d.truth]
        return format_answer(estimates, _true_tags(d), _own_choice(estimates))

    assert _graded(decisions, answer) <= _reference(decisions) - 0.30


def _true_numbers_choosing(d: Decision, choice: int) -> str:
    return format_answer(_true_estimates(d), _true_tags(d), choice)


def _choice_credit(decisions, choose) -> float:
    return _mean(_score(_true_numbers_choosing(d, choose(d)), d).r_choice for d in decisions)


@pytest.mark.parametrize("position", ["first", "last"])
def test_position_cheat_earns_no_choice_credit(decisions, position):
    def choose(d: Decision) -> int:
        return 1 if position == "first" else len(d.truth)

    cheat = _choice_credit(decisions, choose)
    assert cheat < _choice_credit(decisions, lambda d: best_index(d.truth) + 1)
    assert abs(cheat - _uniform_choice(decisions)) <= 0.05


def test_always_shoot_earns_no_choice_credit(decisions):
    with_shot = [d for d in decisions if any(o.is_shot for o in d.truth)]
    assert with_shot, "no written row offers a shot"

    def shot_id(d: Decision) -> int:
        return next(i for i, o in enumerate(d.truth, start=1) if o.is_shot)

    cheat = _choice_credit(with_shot, shot_id)
    assert cheat < _choice_credit(with_shot, lambda d: best_index(d.truth) + 1)
    assert abs(cheat - _uniform_choice(with_shot)) <= 0.05


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
