"""Checkpoint/merge identity: next-token log-probabilities of fixed football prompts, from the merged model in
transformers (after merge) and from vLLM (after serving, ``spike run --logit-prompts``), compared token by token.

    python -m halo_sport.jobs.logit_check hf --model DIR --tokenizer ID --prompts P.jsonl --out logits_hf.jsonl
    python -m halo_sport.jobs.logit_check compare --hf logits_hf.jsonl --vllm logits_vllm.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def hf(args) -> None:
    import torch  # noqa: PLC0415
    import transformers as tf  # noqa: PLC0415

    from halo_sport import evaluate as core  # noqa: PLC0415

    tok = tf.AutoTokenizer.from_pretrained(args.tokenizer)
    model = None
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            model = getattr(tf, cls).from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
            break
        except Exception as e:  # noqa: BLE001
            print(f"{cls}: {type(e).__name__}: {str(e)[:200]}")  # noqa: T201
    assert model is not None, "could not load the merged model"
    model.eval()
    out = []
    for line in Path(args.prompts).read_text().splitlines():
        it = json.loads(line)
        msgs = [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["prompt"]}]
        ids = tok(core.render_text(tok, msgs) + it.get("prefill", ""), add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device="cuda")).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        v, i = torch.topk(lp, 20)
        out.append({"id": it["id"], "n_prompt_tokens": len(ids),
                    "top": {tok.decode([int(t)]): float(x) for t, x in zip(i.tolist(), v.tolist(), strict=False)},
                    "top_ids": [int(t) for t in i.tolist()]})  # fmt: skip
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in out))
    sha = hashlib.sha256()
    for f in sorted(Path(args.model).glob("*.safetensors")):
        sha.update(f.name.encode())
        sha.update(str(f.stat().st_size).encode())
    print(json.dumps({"logits_hf": len(out), "merged_files_size_sha": sha.hexdigest()}))  # noqa: T201


def compare(hf_path: Path, vllm_path: Path) -> dict:
    """Per prompt: same top-1 token, and the largest |Δ log p| over the tokens both top-20 lists hold."""
    a = {json.loads(x)["id"]: json.loads(x) for x in hf_path.read_text().splitlines()}
    b = {json.loads(x)["id"]: json.loads(x) for x in vllm_path.read_text().splitlines()}
    rows = []
    for k in sorted(set(a) & set(b)):
        ta, tb = a[k]["top"], b[k]["top"]
        common = set(ta) & set(tb)
        rows.append({"id": k, "same_prompt_len": a[k]["n_prompt_tokens"] == b[k]["n_prompt_tokens"],
                     "same_top1": max(ta, key=ta.get) == max(tb, key=tb.get), "shared_top20": len(common),
                     "max_abs_dlogp": max((abs(ta[t] - tb[t]) for t in common), default=None)})  # fmt: skip
    return {"prompts": len(rows), "all_same_top1": all(r["same_top1"] for r in rows),
            "max_abs_dlogp": max((r["max_abs_dlogp"] or 0) for r in rows) if rows else None, "rows": rows}  # fmt: skip


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hf")
    h.add_argument("--model", required=True)
    h.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    h.add_argument("--prompts", required=True)
    h.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--hf", type=Path, required=True)
    c.add_argument("--vllm", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "hf":
        hf(a)
    else:
        print(json.dumps(compare(a.hf, a.vllm), indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
