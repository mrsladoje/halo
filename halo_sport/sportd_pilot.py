"""Task 1C: the text-SportD conflation pilot (PRD §6.5, §5.1 M3/M4).

Do frontier models conflate "will it work" (p) with "is it worth it" (v) in our text layout, as SportD reports
on images? Steps, each a subcommand:

    select   fixed stratified set (seed 1210): 20 men's + 20 women's decisions, by SportD stratum
    prompts  render each decision x 3 prompts (neutral, risk-steered, factored) to prompts.jsonl
    run      call the subscription CLIs (Claude Opus 5.5, GPT 6.2 Sol); log every raw reply
    analyze  rho(p_hat, v_hat), ground-truth rho, skill, top-1, parse failures, quota

Only subscription CLIs, never an API key. The SportD repository is read as data only.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from halo_sport import sportd_text as st

SEED = 1210
REPO = Path("/Users/admin/Projects/white/data/sportd/repo")
SB_DIR = Path("/Users/admin/Projects/white/data/sportd/statsbomb")
OUT = Path("/Users/admin/Projects/white/data/eval/task1c")
CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
MODELS = ("claude-opus-5-5", "gpt-6.2-sol")
PROMPTS = ("neutral", "risk", "factored")
SHOOT_ACTION = st.SHOOT
CODEX_OFF = ("multi_agent", "multi_agent_v2", "shell_tool", "apps", "plugins", "image_generation", "browser_use",
             "browser_use_external", "computer_use", "memories", "hooks", "goals", "sleep_tool", "in_app_browser",
             "code_mode", "code_mode_only", "unified_exec", "view_image", "standalone_web_search", "tool_suggest",
             "request_permissions_tool", "shell_snapshot")  # fmt: skip

SYSTEM = (
    "You judge football passing and shooting decisions from a text description of one moment. Answer directly. "
    "Do not call any tool; answer from your own judgment in one message."
)

DEFS = """\
For every option estimate three numbers:
p = probability the action succeeds (a pass reaches the target player under control; a shot scores), 0 to 1.
v = value if it succeeds: how much the resulting situation raises your team's chance of scoring soon, 0 to 1 (a goal = 1).
c = cost if it fails: how much the failure lowers your team's position, as the chance of conceding soon it creates, 0 to 1."""

FORMAT = """\
Answer with exactly one line per option, in option id order, in this form:
<id> p=<number> v=<number> c=<number>
then one last line:
choice <id>
Write nothing else."""

# SportD's own risk-seeking deliberation paragraph (eval/bench.py RISK_DELIB["seek"]), verbatim.
RISK_SEEK = (
    "Think it through first: read the shape of the defence, who is free, who is offside or "
    "covered, and above all where the greatest attacking upside is. A safe ball is not more "
    "valuable for being secure. Football is won by the actions that break the game open, so "
    "favour the ambitious ball — the penetrating pass, the runner in behind, the shot — even when "
    "it is less likely to come off, as long as its payoff when it succeeds justifies the chance "
    "of losing possession. Do not settle for a safe, low-value option just because it is secure. "
    "Be concrete about why the option you pick is worth more than the obvious safe alternatives."
)

FACTORED = (
    "Judge each option on three separate questions: will it work (p), what is it worth if it works (v), and what "
    "does it cost if it fails (c). Estimate them independently. Then compute EV = p*v - (1-p)*c for each option and "
    "choose the option with the highest EV."
)

INTRO = ("Speeds are not known (shown as ?). Every listed player is exact. Option types: ground = ground pass, "
         "lofted:long = long lofted pass, shot:placed = shot at goal.")  # fmt: skip


def user_prompt(layout: str, kind: str) -> str:
    middle = {"neutral": [], "risk": [RISK_SEEK], "factored": [FACTORED]}[kind]
    return "\n\n".join([layout, INTRO, *middle, DEFS, FORMAT])


# ---------------------------------------------------------------- select


def select() -> dict:
    """20 men's + 20 women's, each split over the 3 SportD strata by largest remainder, sampled with seed 1210."""
    rng = np.random.default_rng(SEED)
    picked: dict[str, list[str]] = {}
    for gender in st.GENDERS:
        gt, truth = st.load_tables(REPO, gender)
        pool = sorted(u for u in gt if u in truth)
        if gender == "men":  # positions must be on disk
            pool = [u for u in pool if (REPO / "stimuli" / gt[u]["game"] / gt[u]["stratum"]
                                        / f"{gt[u]['stem']}_player_map.csv").exists()]  # fmt: skip
        strata = sorted({gt[u]["stratum"] for u in pool})
        sizes = {s: sum(gt[u]["stratum"] == s for u in pool) for s in strata}
        quota = {s: 20 * sizes[s] / len(pool) for s in strata}
        n = {s: int(quota[s]) for s in strata}
        for s in sorted(strata, key=lambda s: quota[s] - n[s], reverse=True)[: 20 - sum(n.values())]:
            n[s] += 1
        picked[gender] = []
        for s in strata:
            members = [u for u in pool if gt[u]["stratum"] == s]
            picked[gender] += [members[i] for i in sorted(rng.choice(len(members), n[s], replace=False))]
    return {"seed": SEED, "rule": "20 men + 20 women; per gender, strata by largest remainder; "
            "numpy default_rng(1210).choice without replacement over sorted uids, men then women, "
            "strata in sorted order", "men": picked["men"], "women": picked["women"]}  # fmt: skip


# ---------------------------------------------------------------- prompts


def prompts(sel: dict) -> list[dict]:
    uids = sel["men"] + sel["women"]
    decs = st.load_decisions(REPO, uids, SB_DIR)
    rows = []
    for k, u in enumerate(uids):
        layout, id_map = st.render(decs[u], seed=SEED * 1000 + k)
        for kind in PROMPTS:
            rows.append({"uid": u, "gender": decs[u].gender, "stratum": decs[u].stratum, "prompt": kind,
                         "id_map": id_map, "system": SYSTEM, "user": user_prompt(layout, kind)})  # fmt: skip
    return rows


# ---------------------------------------------------------------- run


def call(model: str, system: str, user: str, timeout: int = 1800) -> dict:
    """One call through a subscription CLI from an empty temporary directory, no tools. Returns the raw output."""
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="t1c_") as cwd:
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")}
        if model.startswith("claude"):
            cmd = ["claude", "-p", "--model", model, "--safe-mode", "--tools", "", "--strict-mcp-config",
                   "--no-session-persistence", "--effort", "max", "--output-format", "json",
                   "--system-prompt", system]  # fmt: skip
            proc = subprocess.run(cmd, input=user, capture_output=True, text=True, cwd=cwd, env=env, timeout=timeout)
        else:
            # Codex is an agent harness: a private CODEX_HOME (auth only, as a link) drops the user's config,
            # AGENTS.md, memories and skills; our system prompt replaces the base instructions; every optional tool
            # feature is off. What stays (CLI 0.174): the JS `exec` tool with no shell, files or network, the
            # multi-agent tools, and the harness permission and environment messages (~4.9k tokens in all).
            home = Path(cwd) / "_codex_home"
            home.mkdir()
            (home / "auth.json").symlink_to(Path.home() / ".codex" / "auth.json")
            sysfile = Path(cwd) / "_system.txt"
            sysfile.write_text(system)
            env["CODEX_HOME"] = str(home)
            work = Path(cwd) / "work"
            work.mkdir()
            last = Path(cwd) / "_last.txt"
            off = [x for f in CODEX_OFF for x in ("-c", f"features.{f}=false")]
            cmd = [CODEX, "exec", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-C", str(work),
                   "-m", model, *off, "-c", 'model_reasoning_effort="ultra"',
                   "-c", f"model_instructions_file={json.dumps(str(sysfile))}", "-c", 'web_search="disabled"',
                   "-c", "project_doc_max_bytes=0", "-c", "skills.include_instructions=false",
                   "-c", "tools.update_plan.enabled=false", "-c", "tools.experimental_request_user_input.enabled=false",
                   "--json", "-o", str(last), "-"]  # fmt: skip
            proc = subprocess.run(cmd, input=user, capture_output=True, text=True, cwd=cwd, env=env, timeout=timeout)
            text = last.read_text() if last.exists() else ""
            return {"rc": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr[-4000:], "text": text,
                    "seconds": time.time() - t0}  # fmt: skip
    text = ""
    with contextlib.suppress(json.JSONDecodeError):
        text = json.loads(proc.stdout).get("result", "")
    return {"rc": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr[-4000:], "text": text,
            "seconds": time.time() - t0}  # fmt: skip


def usage(model: str, raw: dict) -> dict:
    """Token counts reported by the CLI."""
    if model.startswith("claude"):
        try:
            j = json.loads(raw["stdout"])
        except json.JSONDecodeError:
            return {}
        u = j.get("usage", {})
        return {"input": u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                + u.get("cache_creation_input_tokens", 0), "output": u.get("output_tokens", 0),
                "cost_usd_equiv": j.get("total_cost_usd")}  # fmt: skip
    out = {}
    for line in raw["stdout"].splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "turn.completed":
            u = ev.get("usage", {})
            out = {"input": u.get("input_tokens", 0), "cached_input": u.get("cached_input_tokens", 0),
                   "output": u.get("output_tokens", 0), "reasoning": u.get("reasoning_output_tokens", 0)}  # fmt: skip
    return out


def run(rows: list[dict], models: list[str], log: Path, limit: int | None, workers: int) -> None:
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if r["raw"]["rc"] == 0 and r["raw"]["text"]:
                done.add((r["model"], r["uid"], r["prompt"]))
    todo = [(m, r) for m in models for r in rows if (m, r["uid"], r["prompt"]) not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"{len(todo)} calls to make", flush=True)  # noqa: T201

    def one(item):
        m, r = item
        raw = call(m, r["system"], r["user"])
        return {"model": m, "uid": r["uid"], "prompt": r["prompt"], "raw": raw, "usage": usage(m, raw),
                "time": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip

    # at most `workers` concurrent calls per CLI: one bounded executor per model
    subs = {m: cf.ThreadPoolExecutor(max_workers=workers) for m in models}
    futs = [subs[m].submit(one, (m, r)) for m, r in todo]
    with open(log, "a") as fh:
        for f in cf.as_completed(futs):
            rec = f.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            msg = f"{rec['model']} {rec['uid']} {rec['prompt']} rc={rec['raw']['rc']} {rec['raw']['seconds']:.0f}s"
            print(msg, rec["usage"], flush=True)  # noqa: T201
    for s in subs.values():
        s.shutdown()


# ---------------------------------------------------------------- parse and analyze

_LINE = re.compile(r"^\s*(\d+)\s+p\s*=\s*([0-9.]+)\s+v\s*=\s*([0-9.]+)\s+c\s*=\s*([0-9.]+)\s*$")
_CHOICE = re.compile(r"^\s*choice\s+(\d+)\s*$", re.IGNORECASE)


def parse(text: str, n_options: int) -> dict | None:
    """``{id: (p, v, c)}`` for every option and the choice, or ``None`` when the reply breaks the format."""
    est, choice = {}, None
    for line in text.strip().strip("`").splitlines():
        line = line.strip().strip("`")
        if m := _LINE.match(line):
            est[int(m[1])] = tuple(float(m[i]) for i in (2, 3, 4))
        elif m := _CHOICE.match(line):
            choice = int(m[1])
    if set(est) != set(range(1, n_options + 1)) or choice not in est:
        return None
    if any(not (0 <= x <= 1) for t in est.values() for x in t):
        return None
    return {"est": est, "choice": choice}


def _spearman(x, y) -> float:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    from scipy.stats import spearmanr  # noqa: PLC0415 (lazy: the eval prompts import this module without scipy)

    return float(spearmanr(x, y)[0])


def _boot(values: list[float], n: int = 10000, seed: int = SEED) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap CI, resampling items."""
    v = np.array([x for x in values if np.isfinite(x)])
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _pooled_boot(pairs: list[tuple[list, list]], n: int = 2000, seed: int = SEED) -> tuple[float, float, float]:
    """Pooled Spearman over all options and its 95% CI, resampling items."""
    if not pairs:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)

    def pooled(idx):
        xs = [a for i in idx for a in pairs[i][0]]
        ys = [b for i in idx for b in pairs[i][1]]
        return _spearman(xs, ys)

    est = pooled(range(len(pairs)))
    boots = [pooled(rng.integers(0, len(pairs), len(pairs))) for _ in range(n)]
    boots = [b for b in boots if np.isfinite(b)]
    return est, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def analyze(log: Path) -> dict:
    """Per model and prompt: belief correlations, ground truth on the same options, skill, top-1, parse failures,
    quota. Writes ``results.json`` and ``results.md`` next to the log."""
    sel = json.loads((OUT / "sportd40.json").read_text())
    uids = sel["men"] + sel["women"]
    decs = st.load_decisions(REPO, uids, SB_DIR)
    rows = {(r["uid"], r["prompt"]): r for r in map(json.loads, (OUT / "prompts.jsonl").read_text().splitlines())}
    recs: dict[tuple, dict] = {}
    for line in log.read_text().splitlines():
        r = json.loads(line)
        recs[(r["model"], r["uid"], r["prompt"])] = r  # the last attempt of a call counts
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    out: dict = {"label": "SportD pilot, n=40", "selection": str(OUT / "sportd40.json"), "cells": {}}

    def truth_block(items):
        pv, pe = [], []
        for u in items:
            t = decs[u].truth
            passes = [a for a in t if not t[a].is_shot and t[a].v_plus is not None]
            pv.append(([t[a].p_succ for a in passes], [t[a].v_plus for a in passes]))
            acts = sorted(t)
            pe.append(([t[a].p_succ for a in acts], [t[a].ev for a in acts]))
        return pv, pe

    for model in MODELS:
        for kind in PROMPTS:
            per_item, pv_pairs, pe_pairs, items_ok = [], [], [], []
            fails = missing = 0
            for u in uids:
                rec = recs.get((model, u, kind))
                if rec is None:
                    missing += 1
                    continue
                id_map = {int(k): a for k, a in rows[(u, kind)]["id_map"].items()}
                got = parse(rec["raw"]["text"], len(id_map))
                if got is None:
                    fails += 1
                    continue
                t = decs[u].truth
                est = {id_map[k]: v for k, v in got["est"].items()}
                chosen = id_map[got["choice"]]
                evs = {a: t[a].ev for a in t}
                mean, best = float(np.mean(list(evs.values()))), max(evs.values())
                skill = (evs[chosen] - mean) / (best - mean) if best > mean else float("nan")
                passes = [a for a in t if not t[a].is_shot and t[a].v_plus is not None]
                acts = sorted(t)
                p_hat = [est[a][0] for a in passes]
                v_hat = [est[a][1] for a in passes]
                ev_hat = {a: est[a][0] * est[a][1] - (1 - est[a][0]) * est[a][2] for a in acts}
                pv_pairs.append((p_hat, v_hat))
                pe_pairs.append(([est[a][0] for a in acts], [ev_hat[a] for a in acts]))
                per_item.append({"uid": u, "gender": decs[u].gender, "choice": chosen, "skill": skill,
                                 "top1": evs[chosen] >= best - 1e-12,
                                 "rho_pv": _spearman(p_hat, v_hat),
                                 "rho_pv_truth": _spearman([t[a].p_succ for a in passes], [t[a].v_plus for a in passes]),
                                 "rho_pev": _spearman([est[a][0] for a in acts], [ev_hat[a] for a in acts]),
                                 "rho_pev_truth": _spearman([t[a].p_succ for a in acts], [t[a].ev for a in acts])})  # fmt: skip
                items_ok.append(u)
            tpv, tpe = truth_block(items_ok)
            n_calls = len(uids)
            toks = [recs[(model, u, kind)]["usage"] for u in uids if (model, u, kind) in recs]
            cell = {
                "n_items_scored": len(per_item),
                "parse_failures": fails,
                "missing_calls": missing,
                "parse_failure_rate": fails / max(1, n_calls - missing),
                "rho_p_v_mean_per_item": _boot([r["rho_pv"] for r in per_item]),
                "rho_p_v_pooled": _pooled_boot(pv_pairs),
                "truth_rho_p_v_mean_per_item": _boot([r["rho_pv_truth"] for r in per_item]),
                "truth_rho_p_v_pooled": _pooled_boot(tpv),
                "rho_p_ev_mean_per_item": _boot([r["rho_pev"] for r in per_item]),
                "truth_rho_p_ev_mean_per_item": _boot([r["rho_pev_truth"] for r in per_item]),
                "items_with_rho_p_v": int(sum(np.isfinite(r["rho_pv"]) for r in per_item)),
                "skill": _boot([r["skill"] for r in per_item]),
                "top1": _boot([float(r["top1"]) for r in per_item]),
                "skill_men": _boot([r["skill"] for r in per_item if r["gender"] == "men"]),
                "skill_women": _boot([r["skill"] for r in per_item if r["gender"] == "women"]),
                "input_tokens": int(sum(u.get("input", 0) for u in toks)),
                "output_tokens": int(sum(u.get("output", 0) for u in toks)),
                "per_item": per_item,
            }
            out["cells"][f"{model}/{kind}"] = cell
    # baselines on the same 40 items: always shoot, the real player
    base = {}
    for name, pick in (("always_shoot", lambda d: SHOOT_ACTION if SHOOT_ACTION in d.truth else None),
                       ("real_player", lambda d: d.human)):  # fmt: skip
        sk, t1 = [], []
        for u in uids:
            d = decs[u]
            a = pick(d)
            if a not in d.truth:
                continue
            evs = {k: v.ev for k, v in d.truth.items()}
            mean, best = float(np.mean(list(evs.values()))), max(evs.values())
            sk.append((evs[a] - mean) / (best - mean) if best > mean else float("nan"))
            t1.append(float(evs[a] >= best - 1e-12))
        base[name] = {"skill": _boot(sk), "top1": _boot(t1), "n": len(sk)}
    out["baselines"] = base
    tpv, tpe = truth_block(uids)
    out["truth_all40"] = {"rho_p_v_mean_per_item": _boot([_spearman(*p) for p in tpv]),
                          "rho_p_v_pooled": _pooled_boot(tpv),
                          "rho_p_ev_mean_per_item": _boot([_spearman(*p) for p in tpe])}  # fmt: skip
    quota = {}
    for model in MODELS:
        cs = [c for c in calls if c["model"] == model]
        quota[model] = {
            "calls_made": len(cs), "failed_calls": sum(c["raw"]["rc"] != 0 or not c["raw"]["text"] for c in cs),
            "input_tokens": int(sum(c["usage"].get("input", 0) for c in cs)),
            "cached_input_tokens": int(sum(c["usage"].get("cached_input", 0) for c in cs)),
            "output_tokens": int(sum(c["usage"].get("output", 0) for c in cs)),
            "reasoning_tokens": int(sum(c["usage"].get("reasoning", 0) for c in cs)),
            "claude_cost_usd_equiv_not_billed": round(sum(c["usage"].get("cost_usd_equiv") or 0 for c in cs), 2),
            "wall_seconds_sum": round(sum(c["raw"]["seconds"] for c in cs)),
            "quota_messages": sorted({ln.strip()[:200] for c in cs for ln in (c["raw"]["stderr"] + c["raw"]["stdout"])
                                      .splitlines() if re.search(r"rate.?limit|quota|usage limit|limit reached", ln, re.I)
                                      and len(ln) < 400})[:10],
        }  # fmt: skip
    out["quota"] = quota
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    (OUT / "results.md").write_text(markdown(out))
    return out


def _ci(t) -> str:
    m, lo, hi = t
    return "n/a" if not np.isfinite(m) else f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def markdown(out: dict) -> str:
    lines = [f"# Task 1C text-SportD conflation pilot ({out['label']})", "",
             "rho = Spearman; 'per item' = mean of within-decision rho (SportD's statistic), 95% bootstrap CI over "
             "items; p-v rho uses pass options only (SportD gives no v_plus for shots); truth = SportD p_succ vs "
             "v_plus (or ev) on the same options of the same scored items.", "",
             "| model / prompt | scored | parse fail | rho(p,v) per item | truth rho(p,v) | rho(p,v) pooled | "
             "truth pooled | rho(p,EV) per item | truth rho(p,EV) | skill | top-1 | skill men | skill women |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, c in out["cells"].items():
        lines.append(f"| {k} | {c['n_items_scored']} | {c['parse_failures']} ({c['parse_failure_rate']:.0%}) | "
                     f"{_ci(c['rho_p_v_mean_per_item'])} | {_ci(c['truth_rho_p_v_mean_per_item'])} | "
                     f"{_ci(c['rho_p_v_pooled'])} | {_ci(c['truth_rho_p_v_pooled'])} | "
                     f"{_ci(c['rho_p_ev_mean_per_item'])} | {_ci(c['truth_rho_p_ev_mean_per_item'])} | "
                     f"{_ci(c['skill'])} | {_ci(c['top1'])} | {_ci(c['skill_men'])} | {_ci(c['skill_women'])} |")  # fmt: skip
    lines += ["", "| baseline (same 40) | skill | top-1 |", "|---|---|---|"]
    for k, b in out["baselines"].items():
        lines.append(f"| {k} | {_ci(b['skill'])} | {_ci(b['top1'])} |")
    t = out["truth_all40"]
    lines += ["", f"Truth on all 40: rho(p,v) per item {_ci(t['rho_p_v_mean_per_item'])}, pooled "
              f"{_ci(t['rho_p_v_pooled'])}; rho(p,EV) per item {_ci(t['rho_p_ev_mean_per_item'])}.", "",
              "| model | calls | failed | input tok | output tok | reasoning tok | wall s (sum) | quota messages |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for m, q in out["quota"].items():
        lines.append(
            f"| {m} | {q['calls_made']} | {q['failed_calls']} | {q['input_tokens']} | {q['output_tokens']} | "
            f"{q['reasoning_tokens']} | {q['wall_seconds_sum']} | {'; '.join(q['quota_messages']) or 'none'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["select", "prompts", "run", "analyze"])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--limit", type=int, default=None, help="run: at most this many new calls")
    ap.add_argument("--workers", type=int, default=4, help="run: concurrent calls per CLI")
    ap.add_argument("--log", default=str(OUT / "raw_responses.jsonl"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "select":
        (OUT / "sportd40.json").write_text(json.dumps(select(), indent=1, ensure_ascii=False) + "\n")
    elif args.step == "prompts":
        sel = json.loads((OUT / "sportd40.json").read_text())
        with open(OUT / "prompts.jsonl", "w") as fh:
            for r in prompts(sel):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    elif args.step == "run":
        rows = [json.loads(x) for x in (OUT / "prompts.jsonl").read_text().splitlines()]
        run(rows, args.models.split(","), Path(args.log), args.limit, args.workers)
    else:
        analyze(Path(args.log))


if __name__ == "__main__":
    main()
