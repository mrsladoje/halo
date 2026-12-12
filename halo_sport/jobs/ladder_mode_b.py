"""Post-hoc exact-prompt symmetry control of the sealed transfer ladder (NOT pre-registered; added Dec 12, 2026 after
unblinding): Mode B (``reasoning``: the neutral transfer prompt + ``REASONING_SUFFIX``, cap 2048, thinking off) on every
ladder model, seeds 42, 43, 44, with the exact render of ``ladder_final`` (``ladder_final.render(item, "reasoning", ())``).

Base already has seed 42 of every set (``ladder_final`` PLAN, Control 2); this job adds seeds 43 and 44 for base and
all three seeds for the trained rows. f303 also runs Mode B and Mode C on its own-candidate R3 stage-2 items (built
from f303's sealed greedy stage-1 letters, the ``r3_s2_own_items.jsonl`` its ladder job wrote).

    # CPU: the job inputs (copies of the ladder inputs + f303's own items) and the prompt digests
    python -m halo_sport.jobs.ladder_mode_b inputs --linputs LIN --f303-raw RAW/f303 --out LBIN --final-sealed-run
    # job (vLLM venv): one model per call, resumable per (set, mode, seed) file
    python -m halo_sport.jobs.ladder_mode_b run --inputs /inputs --model M --name f303 --out RAW --final-sealed-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from halo_sport.eval import ladder_common as lc
from halo_sport.eval import sealed
from halo_sport.jobs import ladder_final as lf

SEEDS = lf.SEEDS
B_SETS = ("r1", "r2", "ladder", "r3_s2_shared")
FILES = {k: lf.FILES[k] for k in B_SETS} | {"r3_s2_own": "eval/r3/r3_s2_own_f303_items.jsonl"}
PLAN = {
    "base": [(s, "reasoning", (43, 44)) for s in B_SETS],  # seed 42: ladder_final base job (Control 2)
    "sft-v5g": [(s, "reasoning", SEEDS) for s in B_SETS],
    "f303": [*((s, "reasoning", SEEDS) for s in B_SETS), ("r3_s2_own", "reasoning", SEEDS), ("r3_s2_own", "C", SEEDS)],
    "c303": [(s, "reasoning", SEEDS) for s in B_SETS],
    "soup": [(s, "reasoning", SEEDS) for s in B_SETS],
}  # fmt: skip


def prompt_digest(items: Sequence[Mapping], mode: str) -> str:
    """SHA-256 over every item's ``(system, user, cap, prefill)`` render, in order (the identity check)."""
    h = hashlib.sha256()
    for it in items:
        s, u, cap, pre = lf.render(it, mode, ())
        h.update(json.dumps([it["id"], s, u, cap, pre], ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def load_sets(inputs: Path, names: Sequence[str]) -> dict[str, list[dict]]:
    return {k: lc.read_sealed(Path(inputs) / FILES[k], True) for k in names if (Path(inputs) / FILES[k]).exists()}


def build_inputs(linputs: Path, f303_raw: Path, out: Path, final_sealed_run: bool) -> dict:
    from halo_sport.eval import ladder_r3 as r3  # noqa: PLC0415
    from halo_sport.jobs.ladder_gate import letters  # noqa: PLC0415

    if not sealed.final_run_allowed(final_sealed_run):
        raise sealed.SealedError("ladder_mode_b inputs reads sealed sets: --final-sealed-run with HALO_FINAL_EVAL=1")
    for k in B_SETS:
        (out / FILES[k]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(linputs) / FILES[k], out / FILES[k])
    shutil.copyfile(Path(linputs) / "fewshot.json", out / "fewshot.json")
    # f303's own-candidate items: the saved file of its ladder job, checked against a rebuild from its stage-1 letters
    saved = Path(f303_raw) / "r3_s2_own_items.jsonl"
    qs = lc.read_sealed(Path(linputs) / lf.FILES["r3_questions"], True)
    rebuilt = lc.jsonl_bytes(r3.stage2_items(qs, letters(Path(f303_raw) / "r3_s1.plain.seed42.jsonl", qs), "own"))
    if rebuilt != saved.read_bytes():
        raise ValueError("f303 r3_s2_own items: rebuild from r3_s1.plain.seed42 differs from the saved file")
    shutil.copyfile(saved, out / FILES["r3_s2_own"])
    sets = load_sets(out, list(FILES))
    res = {"rows": {k: len(v) for k, v in sets.items()},
           "sha256": {k: lc.sha256_bytes((out / FILES[k]).read_bytes()) for k in FILES}
           | {"fewshot.json": lc.sha256_bytes((out / "fewshot.json").read_bytes()),
              "f303_r3_s1.plain.seed42": lc.sha256_bytes((Path(f303_raw) / "r3_s1.plain.seed42.jsonl").read_bytes())},
           "prompt_digest": {f"{k}.{m}": prompt_digest(sets[k], m) for k in FILES
                             for m in (("reasoning", "C") if k == "r3_s2_own" else ("reasoning",))}}  # fmt: skip
    (out / "mode_b_manifest.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def run(args) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo_sport import evaluate as core  # noqa: PLC0415

    if not sealed.final_run_allowed(args.final_sealed_run):
        raise sealed.SealedError("ladder_mode_b run reads sealed sets: pass --final-sealed-run with HALO_FINAL_EVAL=1")
    inputs, raw = Path(args.inputs), Path(args.out) / args.name
    raw.mkdir(parents=True, exist_ok=True)
    man = json.loads((inputs / "mode_b_manifest.json").read_text())
    names = sorted({s for s, _, _ in PLAN[args.name]})
    sets = load_sets(inputs, names)
    times: dict = {"prompt_digest": {}}
    for name, mode, _ in PLAN[args.name]:  # the identity check, before the server starts
        d = prompt_digest(sets[name], mode)
        if d != man["prompt_digest"][f"{name}.{mode}"]:
            raise SystemExit(f"prompt digest {name}.{mode}: {d} != manifest")
        times["prompt_digest"][f"{name}.{mode}"] = d
    sys.stdout.write(f"MODE_B {args.name} prompt digests OK {json.dumps(times['prompt_digest'])}\n")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop = core.stop_ids(tok)
    t0 = time.time()
    try:
        with core.Server(args.model, args.tokenizer, args.serve_args, args.port, None, name="ladder") as srv:
            times["server_start_s"] = round(srv.seconds_start, 1)
            sys.stdout.write(f"MODE_B {args.name} server up {times['server_start_s']} s\n")
            sys.stdout.flush()
            for name, mode, seeds in PLAN[args.name]:
                for seed in seeds:
                    f = raw / f"{name}.{mode}.seed{seed}.jsonl"
                    if lf.complete(f, sets[name]):
                        sys.stdout.write(f"MODE_B {args.name} {name} {mode} seed {seed}: kept (complete)\n")
                        continue
                    comps, tm = lf.sample(srv, tok, stop, sets[name], mode, seed, lf.TEMPERATURE, (), args.concurrency)
                    lf._write(f, comps)
                    times[f"{name}.{mode}.seed{seed}"] = tm
                    sys.stdout.write(f"MODE_B {args.name} {name} {mode} seed {seed}: {tm['n']} in {tm['wall_s']} s, "
                                     f"{tm['completion_tokens']} tok, {tm['tok_per_s']} tok/s, errors {tm['errors']}, "
                                     f"cut {tm['truncated']}\n")  # fmt: skip
                    sys.stdout.flush()
                    if tm["errors"] > 0.2 * tm["n"]:
                        raise RuntimeError(f"{name} {mode} seed {seed}: {tm['errors']} of {tm['n']} requests failed")
    except (Exception, SystemExit) as e:  # noqa: BLE001 (keep the finished files and the timing)
        times["error"] = f"{type(e).__name__}: {e}"
        sys.stdout.write(f"MODE_B {args.name} FAILED: {times['error']}\n")
    times["wall_s"] = round(time.time() - t0, 1)
    (raw / "times.json").write_text(json.dumps(times, indent=1) + "\n")
    if "error" in times:
        raise SystemExit(3)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--linputs", type=Path, required=True)
    i.add_argument("--f303-raw", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    i.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    r.add_argument("--name", choices=sorted(PLAN), required=True)
    r.add_argument("--serve-args", default="--moe-backend triton --max-model-len 8192")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--concurrency", type=int, default=128)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument(sealed.CLI_FLAG, dest="final_sealed_run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "inputs":
        sys.stdout.write(json.dumps(build_inputs(a.linputs, a.f303_raw, a.out, a.final_sealed_run), indent=1) + "\n")
    else:
        run(a)


if __name__ == "__main__":
    main()
