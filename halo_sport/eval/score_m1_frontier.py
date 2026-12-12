"""Frontier models on the stratified 100-item sealed M1 subset, through subscription CLIs only (no API keys), and the
paired comparison with f303, sft-v5g, the GBDT specialist and every Base Gemma 4 prompt mode on the same 100 items.

    # 1. one prompt per item (mode reasoning or gepa: the exact Base Gemma 4 prompt text, system + user in one turn)
    python -m halo_sport.eval.score_m1_frontier batch --mode reasoning --out GF/frontier/batch_reasoning.jsonl
    # 2. run a subscription CLI over a batch (resumable; one raw JSONL line per item)
    python -m halo_sport.eval.score_m1_frontier run --cli codex --batch GF/frontier/batch_reasoning.jsonl \
        --out GF/frontier/raw/codex-gpt-6.2-astra.reasoning.jsonl
    python -m halo_sport.eval.score_m1_frontier run --cli claude --model opus --batch ... --out .../claude-opus.reasoning.jsonl
    # 3. score everything on the 100 items (paired clustered bootstrap, 10,000 draws, vs f303)
    python -m halo_sport.eval.score_m1_frontier score --out GF/frontier/frontier_summary.json --final-sealed-run

Readout: ``transfer_eval.free_choice`` (the last ``choice <id>`` line); invalid = 0 (the sealed M1 rule).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path.home() / "Projects/white/data"
GF = DATA / "gepa_frontier"
SUBSET = GF / "inputs/m1_frontier_100.jsonl"
FE = DATA / "final_sealed_eval/final_eval"
SPEC = DATA / "final_sealed_eval/_work/specialist_summary.json"
CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
CLAUDE = str(Path.home() / ".local/bin/claude")
CLI_TIMEOUT_S = 900


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def batch(mode: str, out: Path, gepa_best: Path | None) -> int:
    from halo_sport.jobs import gepa_frontier as gf  # noqa: PLC0415

    cand = json.loads(gepa_best.read_text()) if gepa_best else None
    rows = []
    for it in _rows(SUBSET):
        msgs, cap = gf.render(it, mode, cand=cand)
        sys_t = next(m["content"] for m in msgs if m["role"] == "system")
        user = next(m["content"] for m in msgs if m["role"] == "user")
        rows.append({"id": it["id"], "mode": mode, "system": sys_t, "user": user, "k": len(it["truth"])})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return len(rows)


def _clean_env() -> dict:
    env = dict(os.environ)
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CODEX_API_KEY"):
        env.pop(k, None)  # subscription login only: a paid key is never used
    return env


def ask_codex(row: Mapping, model: str) -> dict:
    prompt = (f"{row['system']}\n\nDo not run commands or read files; answer from your own judgment.\n\n{row['user']}")
    with tempfile.TemporaryDirectory() as d:
        last = Path(d) / "last.txt"
        cmd = [CODEX, "exec", "-m", model, "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral",
               "--output-last-message", str(last), "-"]  # fmt: skip
        t0 = time.time()
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=CLI_TIMEOUT_S, cwd=d,
                           env=_clean_env())  # fmt: skip
        text = last.read_text() if last.exists() else ""
        return {"text": text, "rc": p.returncode, "wall_s": round(time.time() - t0, 1),
                "stderr_tail": p.stderr[-400:] if not text else ""}  # fmt: skip


def ask_claude(row: Mapping, model: str) -> dict:
    cmd = [CLAUDE, "-p", "--model", model, "--no-session-persistence", "--strict-mcp-config", "--tools", "",
           "--system-prompt", row["system"], "--output-format", "json"]  # fmt: skip
    t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run(cmd, input=row["user"], capture_output=True, text=True, timeout=CLI_TIMEOUT_S, cwd=d,
                           env=_clean_env())  # fmt: skip
    try:
        j = json.loads(p.stdout)
        text, err = ("" if j.get("is_error") else j.get("result", "")), (j.get("result", "") if j.get("is_error") else "")
    except json.JSONDecodeError:
        text, err = "", p.stdout[-400:] + p.stderr[-400:]
    return {"text": text, "rc": p.returncode, "wall_s": round(time.time() - t0, 1), "stderr_tail": err[-400:]}


def run(cli: str, model: str, batch_p: Path, out: Path, workers: int, limit: int) -> dict:
    rows = _rows(batch_p)[: limit or None]
    done = {r["id"] for r in _rows(out) if r.get("text")} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    fn = ask_codex if cli == "codex" else ask_claude
    out.parent.mkdir(parents=True, exist_ok=True)
    fails = 0

    def one(r):
        try:
            res = fn(r, model)
        except subprocess.TimeoutExpired:
            res = {"text": "", "rc": -1, "wall_s": CLI_TIMEOUT_S, "stderr_tail": "timeout"}
        return {"id": r["id"], "mode": r["mode"], "cli": cli, "model": model} | res

    with ThreadPoolExecutor(max_workers=workers) as ex, out.open("a") as fh:
        for k, res in enumerate(ex.map(one, todo), 1):
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
            fails += not res["text"]
            print(f"[{k}/{len(todo)}] {res['id']} rc={res['rc']} {res['wall_s']}s {'EMPTY ' + res['stderr_tail'][-160:] if not res['text'] else ''}", flush=True)  # fmt: skip  # noqa: T201
            if fails >= 5 and fails > k // 2:
                raise SystemExit(f"{fails} empty answers in {k}: stopping (rate limit or sign-in?)")
    return {"todo": len(todo), "empty": fails}


# ------------------------------------------------------------------------------------------------- scoring


def _skill_choice(it: Mapping, c: int | None) -> tuple[float, float]:
    from halo_sport.jobs.gepa_frontier import option_skill  # noqa: PLC0415

    ev = [t["ev"] for t in it["truth"]]
    if not c:
        return 0.0, 0.0
    return option_skill(ev)[c - 1], float(ev[c - 1] >= max(ev) - 1e-12)


def score(final_sealed_run: bool, out: Path, extra_raw: Sequence[Path]) -> dict:
    from halo_sport.eval import sealed  # noqa: PLC0415
    from halo_sport.jobs import gepa_frontier as gf  # noqa: PLC0415
    from halo_sport.jobs.gepa_frontier_score import cluster_boot, paired_cluster  # noqa: PLC0415

    if not sealed.final_run_allowed(final_sealed_run):
        raise sealed.SealedError("frontier score reads sealed results: --final-sealed-run with HALO_FINAL_EVAL=1")
    items = _rows(SUBSET)
    ids = [it["id"] for it in items]
    grp = {it["id"]: it["group"] for it in items}
    rows: dict[str, dict] = {}
    for name in ("f303", "sft-v5g", "soup", "base"):
        m1 = json.loads((FE / name / "summary.json").read_text())["m1m2"]["m1"]["per_item"]
        rows[name if name != "base" else "base_factored"] = {
            "skill": {i: m1["skill"][i] for i in ids}, "top1": {i: m1["top1"][i] for i in ids},
            "coverage": {i: m1["valid"][i] for i in ids}, "source": f"sealed final_eval/{name} (3 seeds)"}  # fmt: skip
    spec = json.loads(SPEC.read_text())["m1"]["per_item"]
    if "skill" in spec:
        rows["gbdt_specialist"] = {"skill": {i: spec["skill"][i] for i in ids},
                                   "top1": {i: spec.get("top1", {}).get(i, float("nan")) for i in ids},
                                   "coverage": dict.fromkeys(ids, 1.0), "source": "specialist_summary.json"}  # fmt: skip
    sealed_raw = GF / "sealed/raw"
    by_id = {it["id"]: it for it in items}
    for mode in ("fewshot8", "reasoning", "gepa"):
        files = sorted(sealed_raw.glob(f"m1.{mode}.seed*.jsonl"))
        if not files:
            continue
        per: dict[str, list] = {i: [] for i in ids}
        for f in files:
            for c in _rows(f):
                if c["id"] in by_id:
                    per[c["id"]].append(gf.grade(by_id[c["id"]], c))
        rows[f"base_{mode}"] = {k: {i: sum(g[f"lenient_{m}"] for g in v) / len(v) for i, v in per.items() if v}
                                for k, m in (("skill", "skill"), ("top1", "top1"), ("coverage", "valid"))} | {
            "source": f"gepa_frontier job 2 ({len(files)} seeds)"}  # fmt: skip
    for f in [*sorted((GF / "frontier/raw").glob("*.jsonl")), *extra_raw]:
        per = {}
        for c in _rows(f):  # the last answered row per item (a resumed run appends after empty rate-limit rows)
            if c["id"] in by_id and c.get("text"):
                ch = gf.free_choice(c["text"], len(by_id[c["id"]]["truth"]))
                s, t = _skill_choice(by_id[c["id"]], ch)
                per[c["id"]] = (s, t, float(ch is not None))
        if len(per) < len(ids):
            print(f"{f.name}: {len(per)}/{len(ids)} items answered; missing items score 0 (chance)")  # noqa: T201
        rows[f.stem] = {"skill": {i: per.get(i, (0.0, 0.0, 0.0))[0] for i in ids},
                        "top1": {i: per.get(i, (0.0, 0.0, 0.0))[1] for i in ids},
                        "coverage": {i: per.get(i, (0.0, 0.0, 0.0))[2] for i in ids},
                        "source": str(f), "answered": len(per), "answered_ids": sorted(per)}  # fmt: skip
    res = {"n": len(ids), "subset_sha256": __import__("hashlib").sha256(SUBSET.read_bytes()).hexdigest(), "rows": {}}
    for name, r in rows.items():
        res["rows"][name] = {"skill": cluster_boot(r["skill"], grp), "top1": cluster_boot(r["top1"], grp),
                             "coverage": sum(r["coverage"].values()) / max(len(r["coverage"]), 1),
                             "source": r["source"]} | ({"answered": r["answered"]} if "answered" in r else {})  # fmt: skip
        if name != "f303":
            res["rows"][name]["vs_f303"] = paired_cluster(r["skill"], rows["f303"]["skill"], grp)
        if r.get("answered", len(ids)) < len(ids):  # partial CLI run: the paired comparison on the answered items only
            ans = r["answered_ids"]
            sub = lambda d, ans=ans: {i: d[i] for i in ans}  # noqa: E731
            res["rows"][name]["answered_only"] = {
                "n": len(ans), "skill": cluster_boot(sub(r["skill"]), grp), "top1": cluster_boot(sub(r["top1"]), grp),
                "vs_f303": paired_cluster(sub(r["skill"]), sub(rows["f303"]["skill"]), grp),
                "others_on_same_items": {o: cluster_boot(sub(rows[o]["skill"]), grp) for o in rows
                                         if o in ("f303", "sft-v5g", "gbdt_specialist", "base_factored", "base_reasoning", "base_gepa")}}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    return res


def main(argv: list[str] | None = None) -> None:
    from halo_sport.eval import sealed  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch")
    b.add_argument("--mode", choices=("reasoning", "gepa"), required=True)
    b.add_argument("--gepa-best", type=Path, default=None)
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--cli", choices=("codex", "claude"), required=True)
    r.add_argument("--model", default="gpt-6.2-astra")
    r.add_argument("--batch", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--raw", type=Path, nargs="*", default=[])
    s.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "batch":
        print(batch(a.mode, a.out, a.gepa_best), "prompts ->", a.out)  # noqa: T201
    elif a.cmd == "run":
        print(run(a.cli, a.model, a.batch, a.out, a.workers, a.limit))  # noqa: T201
    else:
        res = score(a.final_sealed_run, a.out, a.raw)
        for k, v in res["rows"].items():
            vs = v.get("vs_f303")
            print(f"{k:<40} skill {v['skill'][0]:+.3f} [{v['skill'][1]:+.3f},{v['skill'][2]:+.3f}] top1 {v['top1'][0]:.3f}"  # noqa: T201
                  f" cov {v['coverage']:.2f}" + (f"  vs f303 {vs['diff']:+.3f} [{vs['lo']:+.3f},{vs['hi']:+.3f}]" if vs else ""))  # fmt: skip


if __name__ == "__main__":
    main()
