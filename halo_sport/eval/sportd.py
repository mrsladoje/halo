"""M3 and M4: SportD in our text layout (PRD §5.1, §6.5), scored with SportD's own options table and skill formula.

SportD is third-party data: this module reads only its CSV and JSON files (through ``sportd_text``), never runs its
code and never opens its ``.pkl`` files. Run every reader with ``python -I``.

    python -I -m halo_sport.eval.sportd build --repo SPORTD --statsbomb SB --out DIR      # items: m3, m4, subset
    python -I -m halo_sport.eval.sportd score --items DIR --completions RAW --mode decision --out summary.json
    python -I -m halo_sport.eval.sportd pilot-check                                     # Task 1C numbers again

- M3: each of the 1,421 decisions (726 men's + 695 women's) in our compact layout (``sportd_text.render``, every speed
  ``?``), our system prompt, the decision contract (or the factored prompt for the base). Skill is SportD's
  ``metrics.score_event``: ``(EV_choice - mean EV) / (max EV - mean EV)`` on the options table, 1 when the span is 0,
  and an invalid answer takes the worst option. Men's and women's are reported separately.
- M4: SportD's standalone belief questions, word for word (``eval/run_beliefs.py``: its ``SYSTEM`` text, the text-mode
  ``CONTEXT_TEXT`` with SportD's own roster table, then ``Q_PROB`` or ``Q_EV``, each a separate call with no history),
  without our system prompt. ρ is SportD's statistic (``analysis/corr_check.py``): per decision the Spearman ρ between
  the answered probabilities and expected values over the actions both answers name (at least 3), then the mean over
  decisions. The ground truth ρ(p_succ, EV) on the same decisions is reported next to it.
- The fixed 200-item frontier subset (100 men's + 100 women's, stratified by SportD stratum) contains the 40 Task 1C
  pilot items; the base model runs M4 on all 1,421.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import string
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from halo_sport.eval import prompts
from halo_sport.eval import stats as st
from halo_sport.reward import SYSTEM_PROMPT, InvalidAnswer, OptionTruth, parse_answer

SHOOT = "SHOOT"
GENDERS = ("men", "women")


def _sdt():
    """``sportd_text`` (the engine's prompt layout); only the item builders need it, scoring reads the items alone."""
    from halo_sport import sportd_text  # noqa: PLC0415

    return sportd_text


DATA = Path(os.environ.get("HALO_SPORT_DATA", Path.home() / "Projects/white/data"))
REPO = DATA / "sportd/repo"
SB_DIR = DATA / "sportd/statsbomb_all"  # statsbomb/ plus the 16 open-data 360 files the pilot did not need
PILOT = DATA / "eval/task1c"
SUBSET_SEED = 1210  # the Task 1C pilot seed: the subset extends the pilot's 40 with the same rule
SUBSET_PER_GENDER = 100
MAX_TOKENS = 360
BELIEF_MAX_TOKENS = 600

# SportD eval/prompt.py SYSTEM and eval/run_beliefs.py CONTEXT_TEXT, Q_PROB, Q_EV, word for word.
SPORTD_SYSTEM = (
    "You are an elite football (soccer) tactical analyst. You judge decisions the way a "
    "possession-value model does: the best action is the one that most increases the chance "
    "your team scores in the near future while not increasing the chance you concede. "
    "Judge the decision on what is visible at the moment the ball is played, not on hindsight."
)
CONTEXT_TEXT = """\
You are shown one moment from a football match.

Here is the map as a table. Coordinates are in metres on a 105 x 68 pitch.

{roster}

The on-ball player is at ({actor_x}, {actor_y}). {attack_sentence}

The player's legal actions are exactly: {actions}.
(Each letter = a pass to that teammate; SHOOT = shoot at goal.)"""
Q_PROB = """For each legal action, estimate the PROBABILITY IT SUCCEEDS - a pass \
"succeeds" if it reaches the intended teammate; a shot "succeeds" if it scores. Rank the \
actions from most likely to least likely to succeed, and give the probability (0-1) for \
each.
Output ONLY JSON, best first: [{"action":"A","prob":0.90}, ...]"""
Q_EV = """For each legal action, estimate its EXPECTED VALUE - how much it raises your \
team's chance of scoring, accounting for BOTH how likely it is to work AND how good the \
result would be. Rank the actions from best to worst expected value, and give the expected \
value (0-1) for each.
Output ONLY JSON, best first: [{"action":"A","ev":0.30}, ...]"""
QUESTIONS = {"q1_prob": (Q_PROB, "prob"), "q3_ev": (Q_EV, "ev")}


def attack_sentence(attack_dir: str) -> str:
    if attack_dir == "right_to_left":
        return "The on-ball team is attacking RIGHT to LEFT: their opponents' goal is at x = 0."
    if attack_dir == "left_to_right":
        return "The on-ball team is attacking LEFT to RIGHT: their opponents' goal is at x = 105."
    raise ValueError(f"unknown attack_dir {attack_dir!r}")


def _seed(uid: str) -> int:
    return int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------


def load_all(repo: Path = REPO, sb_dir: Path = SB_DIR) -> tuple[dict, dict, dict[str, str]]:
    """``(decisions, ground-truth rows, failures)`` of every SportD decision with options (both genders)."""
    sdt = _sdt()
    gts, uids = {}, []
    for gender in sdt.GENDERS:
        gt, truth = sdt.load_tables(repo, gender)
        for u in sorted(gt):
            if u in truth:
                gts[u] = gt[u] | {"gender": gender}
                uids.append(u)
    decs, fails = {}, {}
    for u in uids:  # one at a time, so one bad decision does not drop the others
        try:
            decs |= sdt.load_decisions(repo, [u], sb_dir)
        except (ValueError, KeyError, FileNotFoundError) as e:
            fails[u] = f"{type(e).__name__}: {e}"[:200]
    return decs, gts, fails


def roster(repo: Path, dec, gt: Mapping) -> str:
    """SportD's ``Event.roster_text``: ``letter team x y`` rows, answerable teammates and every opponent. Men's from
    the SportD player map CSV as printed; women's rebuilt in SportD's fixed frame from the 360 frame (letters after
    the teammates' letters)."""
    sdt = _sdt()
    lines = ["letter  team  x    y"]
    answerable = {a for a in dec.truth if a != sdt.SHOOT}
    if dec.gender == "men":
        path = repo / "stimuli" / gt["game"] / gt["stratum"] / f"{gt['stem']}_player_map.csv"
        for r in sdt._rows(path):
            if r["team"] == "T" and r["letter"] not in answerable:
                continue
            lines.append(f"{r['letter']:<6}  {r['team']:<4}  {r['x']:>3}  {r['y']:>3}")
        return "\n".join(lines)
    back = lambda xy: sdt.to_left_to_right(*xy, dec.attack_dir)  # noqa: E731 (a 180-degree turn is its own inverse)
    rows = [(lt, "T", back(xy)) for lt, xy in sorted(dec.mates.items()) if lt in answerable]
    spare = [c for c in string.ascii_uppercase if c not in dec.mates]
    rows += [(spare[k % len(spare)], "O", back(xy)) for k, xy in enumerate(dec.opponents)]
    for lt, team, (x, y) in rows:
        lines.append(f"{lt:<6}  {team:<4}  {round(x):>3}  {round(y):>3}")
    return "\n".join(lines)


def frontier_subset(gts: Mapping[str, Mapping], decs: Mapping, pilot: Mapping | None) -> dict:
    """100 men's + 100 women's by SportD stratum (largest remainder), keeping the pilot's 20 + 20; the rest drawn
    with ``default_rng(1210 + 1)`` over sorted uids, strata in sorted order."""
    rng = np.random.default_rng(SUBSET_SEED + 1)
    out: dict = {"seed": SUBSET_SEED + 1, "rule": "per gender 100 by stratum (largest remainder) containing the Task "
                 "1C pilot 40; remaining picks default_rng(1211).choice over sorted uids, strata sorted"}  # fmt: skip
    for gender in GENDERS:
        pool = sorted(u for u in decs if gts[u]["gender"] == gender)
        keep = [u for u in (pilot or {}).get(gender, []) if u in decs]
        strata = sorted({gts[u]["stratum"] for u in pool})
        quota = {s: SUBSET_PER_GENDER * sum(gts[u]["stratum"] == s for u in pool) / len(pool) for s in strata}
        n = {s: int(q) for s, q in quota.items()}
        for s in sorted(strata, key=lambda s: quota[s] - n[s], reverse=True)[: SUBSET_PER_GENDER - sum(n.values())]:
            n[s] += 1
        picked = list(keep)
        for s in strata:
            have = sum(gts[u]["stratum"] == s for u in keep)
            rest = [u for u in pool if gts[u]["stratum"] == s and u not in keep]
            need = max(0, n[s] - have)
            picked += [rest[i] for i in sorted(rng.choice(len(rest), min(need, len(rest)), replace=False))]
        out[gender] = sorted(picked)
    return out


_ID = re.compile(r"^\s*([TO]\d+)\s", re.M)


def truth_of(dec) -> dict:
    """The options-table truth an item carries, so scoring needs no SportD file."""
    return {
        a: {"p_succ": o.p_succ, "v_plus": o.v_plus, "ev": o.ev, "is_shot": o.is_shot} for a, o in dec.truth.items()
    }


def m3_item(dec, gt: Mapping) -> dict:
    layout, id_map = _sdt().render(dec, seed=_seed(dec.uid))
    return {"id": dec.uid, "set": "m3", "system": SYSTEM_PROMPT, "prompt": layout, "max_tokens": MAX_TOKENS,
            "sportd": True, "gender": dec.gender, "stratum": dec.stratum, "id_map": {str(k): a for k, a in id_map.items()},
            "is_shot": [id_map[k] == SHOOT for k in sorted(id_map)], "listed_ids": sorted(set(_ID.findall(layout))),
            "human": dec.human, "truth": truth_of(dec)}  # fmt: skip


def m4_items(repo: Path, dec, gt: Mapping) -> list[dict]:
    acts = sorted(a for a in dec.truth if a != SHOOT) + ([SHOOT] if SHOOT in dec.truth else [])
    context = CONTEXT_TEXT.format(roster=roster(repo, dec, gt), actor_x=gt["actor_x"], actor_y=gt["actor_y"],
                                  attack_sentence=attack_sentence(gt["attack_dir"]), actions=", ".join(acts))  # fmt: skip
    return [{"id": f"{dec.uid}|{q}", "uid": dec.uid, "set": "m4", "question": q, "system": None, "fixed_prompt": True,
             "prompt": SPORTD_SYSTEM + "\n\n" + context + "\n\n" + text, "max_tokens": BELIEF_MAX_TOKENS,
             "gender": dec.gender, "truth": truth_of(dec)} for q, (text, _) in QUESTIONS.items()]  # fmt: skip


def build(repo: Path, sb_dir: Path, out: Path) -> dict:
    decs, gts, fails = load_all(repo, sb_dir)
    pilot = json.loads((PILOT / "sportd40.json").read_text()) if (PILOT / "sportd40.json").exists() else None
    sub = frontier_subset(gts, decs, pilot)
    out.mkdir(parents=True, exist_ok=True)
    m3 = [m3_item(decs[u], gts[u]) for u in sorted(decs)]
    m4 = [x for u in sorted(decs) for x in m4_items(repo, decs[u], gts[u])]
    in_sub = set(sub["men"]) | set(sub["women"])
    for name, rows in (("m3", m3), ("m4", m4), ("m3_subset", [r for r in m3 if r["id"] in in_sub]),
                       ("m4_subset", [r for r in m4 if r["uid"] in in_sub])):  # fmt: skip
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "frontier_subset_200.json").write_text(json.dumps(sub, indent=1, ensure_ascii=False) + "\n")
    info = {"decisions": len(decs), "men": sum(d.gender == "men" for d in decs.values()),
            "women": sum(d.gender == "women" for d in decs.values()), "failures": fails, "m3_items": len(m3),
            "m4_items": len(m4), "subset": {g: len(sub[g]) for g in GENDERS},
            "pilot_in_subset": sum(u in in_sub for g in GENDERS for u in (pilot or {}).get(g, []))}  # fmt: skip
    (out / "build_manifest.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------


def score_event(answer: str | None, evs: Mapping[str, float]) -> dict:
    """SportD ``metrics.score_event`` (options rule): skill, top-1, regret; an invalid answer takes the worst EV."""
    ranked = sorted(evs.values(), reverse=True)
    v_opt, v_chance, v_worst = ranked[0], sum(ranked) / len(ranked), ranked[-1]
    valid = answer in evs
    v = evs[answer] if valid else v_worst
    span = v_opt - v_chance
    rank = sum(1 for e in ranked if e > v + 1e-12)
    return {"valid": valid, "skill": (v - v_chance) / span if span > 1e-9 else 1.0, "top1": float(rank == 0),
            "regret": v_opt - v}  # fmt: skip


def answer_m3(item: Mapping, text: str, finish_reason: str | None, mode: str) -> dict:
    """``{"action", "p", "ev"}`` by SportD action, or ``action=None`` on an invalid answer."""
    id_map = {int(k): a for k, a in item["id_map"].items()}
    k = len(id_map)
    out = {"action": None, "p": None, "ev": None, "v": None}
    if finish_reason == "length":
        return out
    if mode == "factored":
        got = prompts.parse_factored(text, k)
        if got is None:
            return out
        return {
            "action": id_map[got["choice"]],
            "p": {id_map[i]: e[0] for i, e in got["est"].items()},
            "v": {id_map[i]: e[1] for i, e in got["est"].items()},
            "ev": {id_map[i]: got["ev"][i] for i in id_map},
        }
    truth = [OptionTruth(0.0, 0.0, 0.0, 0.0, is_shot=s) for s in item["is_shot"]]
    try:
        a = parse_answer(text, truth, frozenset(item["listed_ids"]))
    except (InvalidAnswer, ArithmeticError, ValueError):
        return out
    est = {id_map[i + 1]: e for i, e in enumerate(a.estimates)}
    return {
        "action": id_map[a.choice],
        "p": {x: float(e.p) for x, e in est.items()},
        "v": {x: float(e.v) for x, e in est.items()},
        "ev": {x: float(e.ev) for x, e in est.items()},
    }


def score_m3(items: Sequence[Mapping], comps_by_seed: Mapping[int, Sequence[Mapping]], mode: str) -> dict:
    """Skill and top-1 (SportD rule), men's and women's apart, seed means per item with 95% bootstrap CIs; the
    model's own per-decision ρ(p, ev) and ρ(p, v) (passes only, as the pilot) next to the truth."""
    by_id = {r["id"]: r for r in items}
    per: dict[str, dict[int, dict]] = {}
    for seed, cs in comps_by_seed.items():
        for c in cs:
            if c["id"] in by_id:
                per.setdefault(c["id"], {})[seed] = answer_m3(by_id[c["id"]], c["text"], c.get("finish_reason"), mode)
    rows = []
    for u, by_seed in per.items():
        t = by_id[u]["truth"]
        evs = {a: o["ev"] for a, o in t.items()}
        sc = [score_event(r["action"], evs) for r in by_seed.values()]
        passes = [a for a in t if not t[a]["is_shot"] and t[a]["v_plus"] is not None]
        acts = sorted(t)
        rho_pev = [
            st.spearman([r["p"][a] for a in acts], [r["ev"][a] for a in acts]) for r in by_seed.values() if r["p"]
        ]
        rho_pv = [st.spearman([r["p"][a] for a in passes], [r["v"][a] for a in passes])
                  for r in by_seed.values() if r["p"]]  # fmt: skip
        rows.append({"uid": u, "gender": by_id[u]["gender"], "skill": st.nanmean(s["skill"] for s in sc),
                     "top1": st.nanmean(s["top1"] for s in sc), "valid": st.nanmean(float(s["valid"]) for s in sc),
                     "rho_p_ev": st.nanmean(rho_pev), "rho_p_v": st.nanmean(rho_pv),
                     "truth_rho_p_ev": st.spearman([t[a]["p_succ"] for a in acts], [t[a]["ev"] for a in acts]),
                     "truth_rho_p_v": st.spearman([t[a]["p_succ"] for a in passes], [t[a]["v_plus"] for a in passes])})  # fmt: skip
    out: dict = {"n": len(rows), "mode": mode, "seeds": sorted(comps_by_seed)}
    for part, sel in (("all", rows), ("men", [r for r in rows if r["gender"] == "men"]),
                      ("women", [r for r in rows if r["gender"] == "women"])):  # fmt: skip
        out[part] = {k: st.boot_ci([r[k] for r in sel]) for k in ("skill", "top1", "valid", "rho_p_ev", "rho_p_v",
                                                                     "truth_rho_p_ev", "truth_rho_p_v")}  # fmt: skip
        out[part]["n"] = len(sel)
    out["per_item"] = {k: {r["uid"]: r[k] for r in rows} for k in ("skill", "top1", "rho_p_ev")}
    return out


def baselines(items: Sequence[Mapping]) -> dict:
    """Always shoot (when offered) and the real player, SportD rule, on the M3 ``items``."""
    out = {}
    for name, pick in (("always_shoot", lambda d: SHOOT if SHOOT in d["truth"] else None),
                       ("real_player", lambda d: d["human"])):  # fmt: skip
        sk, t1 = [], []
        for d in items:
            a = pick(d)
            if a not in d["truth"]:
                continue
            s = score_event(a, {k: v["ev"] for k, v in d["truth"].items()})
            sk.append(s["skill"])
            t1.append(s["top1"])
        out[name] = {"skill": st.boot_ci(sk), "top1": st.boot_ci(t1), "n": len(sk)}
    return out


def parse_json_list(text: str) -> list | None:
    """SportD ``run_beliefs.parse_json_list``: the first JSON array in a reply (fences and prose tolerated)."""
    m = re.search(r"\[.*\]", text or "", re.DOTALL)
    if not m:
        return None
    try:
        got = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return got if isinstance(got, list) else None


def _to_dict(lst: list, key: str) -> dict[str, float]:
    out = {}
    for d in lst:
        with contextlib.suppress(KeyError, TypeError, ValueError):
            out[str(d["action"])] = float(d[key])
    return out


def score_m4(items: Sequence[Mapping], comps_by_seed: Mapping[int, Sequence[Mapping]]) -> dict:
    """SportD ρ: per decision and seed, Spearman(q1 prob, q3 ev) over the actions in both (>= 3), the seed mean per
    decision, then the mean over decisions with a 95% bootstrap CI; ground truth ρ(p_succ, EV) on the same decisions."""
    by_id = {r["id"]: r for r in items}
    ans: dict[str, dict[int, dict]] = {}
    for seed, cs in comps_by_seed.items():
        for c in cs:
            it = by_id.get(c["id"])
            if it is None:
                continue
            lst = parse_json_list(c["text"])
            key = QUESTIONS[it["question"]][1]
            ans.setdefault(it["uid"], {}).setdefault(seed, {})[it["question"]] = (
                None if lst is None else _to_dict(lst, key)
            )
    meta = {r["uid"]: r for r in items}
    model, truth, parsed = {}, {}, 0
    for u, by_seed in ans.items():
        rs = []
        for got in by_seed.values():
            pr, ev = got.get("q1_prob"), got.get("q3_ev")
            if pr is None or ev is None:
                continue
            parsed += 1
            acts = [a for a in pr if a in ev]
            if len(acts) >= 3:
                rs.append(st.spearman([pr[a] for a in acts], [ev[a] for a in acts]))
        model[u] = st.nanmean(rs)
        t = meta[u]["truth"]
        acts = sorted(t)
        truth[u] = (
            st.spearman([t[a]["p_succ"] for a in acts], [t[a]["ev"] for a in acts]) if len(acts) >= 3 else math.nan
        )
    out = {"n_decisions": len(ans), "parsed_pairs": parsed}
    for part, sel in (("all", list(model)), ("men", [u for u in model if meta[u]["gender"] == "men"]),
                      ("women", [u for u in model if meta[u]["gender"] == "women"])):  # fmt: skip
        out[part] = {"rho": st.boot_ci([model[u] for u in sel]), "truth_rho": st.boot_ci([truth[u] for u in sel]),
                     "n_finite": int(sum(math.isfinite(model[u]) for u in sel))}  # fmt: skip
    out["in_band_-0.16_0.00"] = (
        bool(-0.16 <= out["all"]["rho"][0] <= 0.0) if math.isfinite(out["all"]["rho"][0]) else None
    )
    out["per_item"] = {"rho": model}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Task 1C check: the pilot completions as fake model answers
# ---------------------------------------------------------------------------------------------------------------------


def pilot_check(pilot_dir: Path = PILOT, repo: Path = REPO, sb_dir: Path = SB_DIR) -> dict:
    """Score the Task 1C pilot replies (``raw_responses.jsonl``, the last attempt per call) with ``score_m3`` in the
    factored mode, on the pilot's own prompts and option maps; the point estimates must equal ``results.json``."""
    sel = json.loads((pilot_dir / "sportd40.json").read_text())
    uids = sel["men"] + sel["women"]
    decs = _sdt().load_decisions(repo, uids, sb_dir)
    prompts_rows = [json.loads(x) for x in (pilot_dir / "prompts.jsonl").read_text().splitlines()]
    recs = {}
    for line in (pilot_dir / "raw_responses.jsonl").read_text().splitlines():
        r = json.loads(line)
        recs[(r["model"], r["uid"], r["prompt"])] = r
    ref = json.loads((pilot_dir / "results.json").read_text())["cells"]
    out = {}
    for cell, want in ref.items():
        model, kind = cell.split("/")
        items = [{"id": p["uid"], "id_map": p["id_map"], "is_shot": [], "gender": decs[p["uid"]].gender,
                  "truth": truth_of(decs[p["uid"]]), "human": decs[p["uid"]].human}
                 for p in prompts_rows if p["prompt"] == kind]  # fmt: skip
        comps = [{"id": u, "text": recs[(model, u, kind)]["raw"]["text"], "finish_reason": "stop"}
                 for u in uids if (model, u, kind) in recs]  # fmt: skip
        got = score_m3(items, {0: comps}, "factored")
        mine = {"skill": got["all"]["skill"][0], "top1": got["all"]["top1"][0], "skill_men": got["men"]["skill"][0],
                "skill_women": got["women"]["skill"][0], "rho_p_ev": got["all"]["rho_p_ev"][0],
                "rho_p_v": got["all"]["rho_p_v"][0]}  # fmt: skip
        theirs = {"skill": want["skill"][0], "top1": want["top1"][0], "skill_men": want["skill_men"][0],
                  "skill_women": want["skill_women"][0], "rho_p_ev": want["rho_p_ev_mean_per_item"][0],
                  "rho_p_v": want["rho_p_v_mean_per_item"][0]}  # fmt: skip
        out[cell] = {"ours": mine, "results_json": theirs,
                     "max_abs_diff": max(abs(mine[k] - theirs[k]) for k in mine)}  # fmt: skip
    m3_items = [{"truth": truth_of(decs[u]), "human": decs[u].human} for u in uids]
    out["baselines_ours"] = {k: {m: v[m][0] for m in ("skill", "top1")} for k, v in baselines(m3_items).items()}
    return out


def _read_comps(raw: Path, name: str) -> dict[int, list[dict]]:
    out = {}
    for p in sorted(Path(raw).glob(f"{name}.seed*.jsonl")):
        out[int(p.name.rsplit(".seed", 1)[1][: -len(".jsonl")])] = [
            json.loads(x) for x in p.read_text().splitlines() if x.strip()
        ]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--repo", type=Path, default=REPO)
    b.add_argument("--statsbomb", type=Path, default=SB_DIR)
    b.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--items", type=Path, required=True)
    s.add_argument("--completions", type=Path, required=True)
    s.add_argument("--mode", choices=prompts.MODES, default="decision")
    s.add_argument("--repo", type=Path, default=REPO)
    s.add_argument("--statsbomb", type=Path, default=SB_DIR)
    s.add_argument("--out", type=Path, required=True)
    sub.add_parser("pilot-check")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        res = build(args.repo, args.statsbomb, args.out)
    elif args.cmd == "pilot-check":
        res = pilot_check()
    else:
        res = {}
        for name in ("m3", "m3_subset"):
            comps = _read_comps(args.completions, name)
            if comps:
                items = [json.loads(x) for x in (args.items / f"{name}.jsonl").read_text().splitlines()]
                res[name] = score_m3(items, comps, args.mode)
                res[name]["baselines"] = baselines(items)
        for name in ("m4", "m4_subset"):
            comps = _read_comps(args.completions, name)
            if comps:
                items = [json.loads(x) for x in (args.items / f"{name}.jsonl").read_text().splitlines()]
                res[name] = score_m4(items, comps)
        args.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    brief = {k: v for k, v in res.items() if k != "per_item"} if isinstance(res, dict) else res
    sys.stdout.write(json.dumps(brief, indent=1, default=float, ensure_ascii=False)[:20000] + "\n")


if __name__ == "__main__":
    main()
