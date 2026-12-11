"""Shared parts of the transfer ladder builders (R1, R3, m10a_ladder; design: docs/phase4/eval_ladder_design.md).

Seeded ranking and largest-remainder strata, sealed-safe writes (every hash is taken from the bytes in memory; a sealed
row is never read back or printed), the corpus text scan for contamination, the base prompt modes of a decision table,
and the logistic fit of the risk-attitude readout. Evaluation only: no training code imports this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from halo_sport import transfer_eval as te
from halo_sport.eval import sealed
from halo_sport.reward import SYSTEM_PROMPT

FROZEN_MARKER = "FROZEN"
MODES = ("decision", "factored", "few_shot", "reasoning")
MODE_CAPS = {"decision": 1024, "factored": 1024, "few_shot": 1024, "reasoning": 2048}  # gate redesign D-7
REASONING_SUFFIX = ("\nReason step by step before you answer. You may write as much as you need. End with one last "
                    "line of the form `choice <id>`.")  # fmt: skip
MIN_SENTENCE = 40
_SPLIT = re.compile(r"(?<=[.?!:;])\s+|\n+")
_NON_WORD = re.compile(r"[^a-z0-9]+")


def rank(tag: str, seed: int, key: str) -> str:
    """The seeded rank key of one item: ``sha256(tag:seed:key)`` (hex). Sorting by it is a seeded shuffle."""
    return hashlib.sha256(f"{tag}:{seed}:{key}".encode()).hexdigest()


def largest_remainder(weights: Mapping[str, float], total: int) -> dict[str, int]:
    """Integer counts proportional to ``weights`` that sum to ``total`` (ties: larger remainder, then name)."""
    s = sum(weights.values())
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: int(math.floor(v)) for k, v in raw.items()}
    left = total - sum(out.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:left]:
        out[k] += 1
    return out


def jsonl_bytes(rows: Iterable[Mapping]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_set(out_dir: Path, files: Mapping[str, Sequence[Mapping]], manifest: dict, rebuild: bool = False) -> dict:
    """Write one set: every file's SHA-256 from its bytes in memory, then the files and ``manifest.json`` into a
    temporary sibling directory, then a rename onto ``out_dir``. An existing ``out_dir`` is replaced only with
    ``rebuild`` and only when it holds no ``FROZEN`` marker; its rows are never opened. Returns the manifest."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        if (out_dir / FROZEN_MARKER).exists():
            raise sealed.SealedError(f"{out_dir} is frozen: a builder never replaces a frozen set")
        if not rebuild:
            raise FileExistsError(f"{out_dir} exists: pass --rebuild to replace an unfrozen set")
    blobs = {name: jsonl_bytes(rows) for name, rows in files.items()}
    manifest = dict(manifest) | {"sha256": {name: sha256_bytes(b) for name, b in blobs.items()},
                                 "rows": {name: len(rows) for name, rows in files.items()}}  # fmt: skip
    tmp = out_dir.parent / f".{out_dir.name}.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name, b in blobs.items():
        (tmp / name).write_bytes(b)
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.rename(tmp, out_dir)
    return manifest


def read_dev(path: Path) -> list[dict]:
    """Rows of a development file; refuses a sealed transfer path (``sealed.check_transfer_path``) before opening it."""
    sealed.check_transfer_path(path)
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def read_sealed(path: Path, final_sealed_run: bool) -> list[dict]:
    """Rows of a sealed file, only inside the single final run (``--final-sealed-run`` and ``HALO_FINAL_EVAL=1``)."""
    sealed.check_transfer_path(path, final_sealed_run)
    if sealed.is_transfer_path(path) and not sealed.final_run_allowed(final_sealed_run):
        raise sealed.SealedError(f"{path}: sealed")
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------------- contamination scan


def normalize(text: str) -> str:
    return " ".join(_NON_WORD.sub(" ", text.lower()).split())


def text_keys(text: str, min_len: int = MIN_SENTENCE) -> set[str]:
    """Hashes of the normalized sentences of ``text`` with at least ``min_len`` characters; a text without one gives
    the hash of its whole normalized form (so a short question still has a key)."""
    keys = {sha256_bytes(n.encode())[:24] for s in _SPLIT.split(text) if len(n := normalize(s)) >= min_len}
    if not keys and (n := normalize(text)):
        keys = {sha256_bytes(n.encode())[:24]}
    return keys


def _strings(x) -> Iterable[str]:
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def scan_corpus(paths: Sequence[Path], needles: Mapping[str, set[str]], substrings: Sequence[str] = ()) -> dict:
    """Stream every JSONL row of ``paths``: ``{"hits": {needle id: [file, ...]}, "substring_hits": {s: count},
    "files": n, "rows": n}``. A needle id hits when one of its keys equals a key of any string of a row (both sides
    ``text_keys`` with any length, so short corpus sentences match short questions)."""
    by_key: dict[str, set[str]] = {}
    for nid, keys in needles.items():
        for k in keys:
            by_key.setdefault(k, set()).add(nid)
    hits: dict[str, list[str]] = {}
    sub_hits = dict.fromkeys(substrings, 0)
    n_rows = 0
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                n_rows += 1
                try:
                    texts = list(_strings(json.loads(line)))
                except json.JSONDecodeError:
                    texts = [line]
                for t in texts:
                    for s in substrings:
                        if s in t:
                            sub_hits[s] += 1
                    if by_key:
                        for k in text_keys(t, 1):
                            for nid in by_key.get(k, ()):
                                hits.setdefault(nid, []).append(str(p))
    return {"hits": hits, "substring_hits": sub_hits, "files": len(paths), "rows": n_rows}


def training_corpus(data_root: Path) -> list[Path]:
    """Every training, pool and replay JSONL under ``data_root`` (SFT/GRPO sets of every candidate, pools, replay)."""
    pats = ("final/*/*.jsonl", "pool_*/*.jsonl", "pool_*/*/*.jsonl", "replay/*.jsonl", "sft_*/*.jsonl",
            "gate1d/*.jsonl", "gate1d/*/*.jsonl", "phase4/sft/*/*.jsonl")  # fmt: skip
    out = sorted({p for pat in pats for p in Path(data_root).glob(pat) if p.is_file()})
    return [p for p in out if "raw" not in p.parts]


def m6_mmlu_files(data_root: Path) -> list[Path]:
    """Every M6 MMLU item file under ``data_root`` (all Gate 2 / final-eval copies; the union is excluded)."""
    return sorted(p for p in Path(data_root).rglob("mmlu.jsonl") if not {"base_raw", "cache"} & set(p.parts))


# ------------------------------------------------------------------------------------------------- prompt modes


def render_mode(item: Mapping, mode: str, fewshot: Sequence[tuple[str, str]] = ()) -> tuple[str | None, str, int]:
    """``(system, user, max_tokens)`` of a decision-table item in one model mode: ``decision`` (Halo system prompt,
    trained models), ``factored`` (the registered base path of ``final_eval``: the neutral transfer system prompt),
    ``few_shot`` (Control 1: the same plus the football examples), ``reasoning`` (Control 2: free reasoning, long cap)."""
    if mode == "decision":
        return SYSTEM_PROMPT, item["prompt"], MODE_CAPS[mode]
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    sys_n, user = te.build_baseline_prompt(dict(item), mode="neutral",
                                           few_shot_examples=fewshot if mode == "few_shot" else ())  # fmt: skip
    if mode == "reasoning":
        sys_n += REASONING_SUFFIX
    return sys_n, user, MODE_CAPS[mode]


# ------------------------------------------------------------------------------------------------- risk attitude


def logit(x: np.ndarray, eps: float = 0.01) -> np.ndarray:
    x = np.clip(np.asarray(x, float), eps, 1 - eps)
    return np.log(x / (1 - x))


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iters: int = 100) -> np.ndarray:
    """Weights of ``P(y=1) = sigmoid(w0 + x @ w[1:])`` by IRLS with a small ridge (the intercept is not penalized);
    ``y`` may be a rate in [0, 1] (seeds averaged)."""
    xa = np.column_stack([np.ones(len(x)), np.asarray(x, float)])
    w = np.zeros(xa.shape[1])
    pen = np.full(xa.shape[1], ridge)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-xa @ w))
        s = np.clip(p * (1 - p), 1e-9, None)
        g = xa.T @ (np.asarray(y, float) - p) - pen * w
        h = (xa * s[:, None]).T @ xa + np.diag(pen)
        step = np.linalg.solve(h, g)
        w = w + step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    return w


def risk_attitude(p: Sequence[float], p_star: Sequence[float], risky: Sequence[float]) -> dict:
    """``logit P(risky) = b0 + b1 logit(p) - b2 logit(p*)``. An expected-value chooser: b1 = b2, b0 = 0; cost-blind:
    b2 = 0. Descriptive only."""
    if len(p) < 3:
        return {"n": len(p)}
    w = fit_logistic(np.column_stack([logit(p), -logit(p_star)]), np.asarray(risky, float))
    return {"n": len(p), "b0": round(float(w[0]), 3), "b1_logit_p": round(float(w[1]), 3),
            "b2_logit_pstar": round(float(w[2]), 3)}  # fmt: skip
