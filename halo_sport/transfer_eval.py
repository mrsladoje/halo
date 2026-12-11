"""Zero-shot transfer evaluation harness, domain-neutral baseline prompts, and bootstrap CIs (Opus §4–5).

Purely additive module (zero edits to core football training/engine files). Implements:
- Strict transfer-set loader with SHA-256 verification against ``manifest.json`` (refuses training dirs).
- Domain-neutral baseline prompt builders (``neutral``, ``risk_steered``, ``factored``, plus ``few_shot`` wrapper)
  with exact per-domain units and a lenient base-model parser (``parse_base_answer``) for non-SFT models.
- Pre-registered transfer metrics:
  * Strict skill (invalid completion = 0.0), valid-only skill, lenient choice-only skill, valid-answer rate
  * Rule-following rate (choice == argmax own EV AND audit verdict matches own estimates)
  * Non-trivial Brier(P) (excluding poker fold P=1 and drone rule_block P=0)
  * Pooled & per-item Spearman rho(p_pred, p_true) and rho(ev_pred, ev_true) (excluding poker folds)
  * Non-trivial p_break accuracy strictly on items with safe option EV_S > 0
  * Paired item bootstrap & M8 possession-cluster bootstrap 95% CIs (B = 2000)
  * Counterfactual pair scorer for M10a (bet/board flips), M5 (unconfounded offside twins), and M10b (hazard shifts).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from halo_sport.eval import sealed
from halo_sport.nonsport import sha256_file
from halo_sport.reward import (
    ABOVE_ONE,
    SYSTEM_PROMPT,
    AuditFields,
    InvalidAnswer,
    OptionEstimate,
    OptionTruth,
    audit_fields,
    best_index,
    engine_answer,
    option_cells,
    option_targets,
    parse_answer,
    printed_estimate,
    score,
)
from halo_sport.shortcut_rules import option_skill

DOMAIN_UNITS: dict[str, str] = {
    "poker": "chips",
    "poker_pot_odds": "chips",
    "basketball": "expected points",
    "drone_delivery": "delivery_val / crash_loss units",
    "robocup_ssl": "xT (0-100 scale)",
}

_BASE_OPT_RE = re.compile(
    r"^\s*(\d+)\b[^\n]*?\bp\s*=\s*([+-]?\d+(?:\.\d+)?)\b[^\n]*?\bv\s*=\s*([+-]?\d+(?:\.\d+)?)\b[^\n]*?\bc\s*=\s*([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE | re.MULTILINE,
)
_CHOICE_ANY_RE = re.compile(r"\bchoice\s*[:=]?\s*(\d+)\b", re.IGNORECASE)
_OPT_FINAL_RE = re.compile(r"\boption\s*#?\s*(\d+)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------------------------------------------------
# Transfer dataset loading with SHA-256 verification & train/eval path isolation
# ---------------------------------------------------------------------------------------------------------------------


def _rerender_row(row: dict) -> dict:
    """One transfer row in the current output contract, in memory (the frozen file is never rewritten): the option
    ``target`` words read back from the row's own prompt into its truth (none when the prompt has no ``target``
    column), ``system`` = ``reward.SYSTEM_PROMPT`` and ``target`` = ``reward.engine_answer`` of that truth. Only the
    format changes: the new reference with its ``target`` column and ``ratio=`` field removed must equal the old one
    (``rerender_targets`` check 1), else ``ValueError``. Deterministic; no engine run, no model."""
    out = dict(row)
    try:
        targets = option_targets(str(row["prompt"]))
    except ValueError:
        targets = []
    truth = [dict(t) for t in row["truth"]]
    if len(targets) == len(truth):
        for t, w in zip(truth, targets, strict=True):
            t["target"] = w
    out["truth"] = truth
    out["system"] = SYSTEM_PROMPT
    if "target" in row:
        new = engine_answer([OptionTruth(**t) for t in truth])
        if _strip_v4(new) != _strip_v4(str(row["target"])):
            raise ValueError(f"{row.get('id')}: re-rendered reference differs beyond the format change")
        out["target"] = new
        out["target_v3"] = row["target"]
    return out


def _strip_v4(text: str) -> str:
    """A reference answer without the option ``target`` column and the audit ``ratio=`` field (v3 and v4 alike)."""
    lines = []
    for ln in text.splitlines():
        f = ln.split(" ")
        if f and f[0].isdigit() and len(f) == 9:
            ln = " ".join([f[0], *f[2:]])
        ln = re.sub(r" ratio=\S+", "", ln)
        lines.append(ln)
    return "\n".join(lines)


def _rerender_any(x):
    if isinstance(x, dict):
        y = {k: _rerender_any(v) for k, v in x.items()}
        return _rerender_row(y) if "truth" in y and "prompt" in y else y
    if isinstance(x, list):
        return [_rerender_any(v) for v in x]
    return x


def load_transfer_dataset(
    eval_dir: Path, *, final_sealed_run: bool = False, environ: dict | None = None, rerender: bool = True
) -> tuple[list[dict], dict, dict[str, list[dict]]]:
    """Load one transfer benchmark directory: the seal first (``sealed.check_transfer_path``: a path under
    ``eval/<m5|m8|m10a|m10b>`` needs ``--final-sealed-run`` and ``HALO_FINAL_EVAL=1`` and is refused BEFORE any file
    is opened), then the training-path refusal, the manifest SHA-256 check of every listed file, and (``rerender``)
    the in-memory re-render to the current output contract (``_rerender_row``)."""
    sealed.check_transfer_path(eval_dir, final_sealed_run, environ)
    eval_dir = Path(eval_dir).resolve()
    parts_lower = {p.lower() for p in eval_dir.parts}
    if "train" in parts_lower or "sft" in parts_lower or "grpo" in parts_lower:
        raise ValueError(f"refusing to load transfer set from training-like path: {eval_dir}")

    manifest_path = eval_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing manifest.json in {eval_dir}")
    manifest = json.loads(manifest_path.read_text())
    bench = str(manifest.get("benchmark", ""))
    if not bench.startswith(("M5_", "M8_", "M10a_", "M10b_")):
        raise ValueError(f"unexpected benchmark id in manifest.json: {bench!r}")

    sha_map = manifest.get("sha256", {})
    if "items.jsonl" not in sha_map:
        raise ValueError("manifest.json missing sha256 entry for items.jsonl")
    for fname, expected in sha_map.items():
        fpath = eval_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"manifest lists {fname} but file is missing in {eval_dir}")
        actual = sha256_file(fpath)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fpath}: expected {expected}, got {actual}")

    def _read_jsonl(p: Path) -> list[dict]:
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]

    rows = _read_jsonl(eval_dir / "items.jsonl")
    extras: dict[str, list[dict]] = {}
    for extra_name in (
        "base_check_20.jsonl",
        "base_check_40.jsonl",
        "counterfactual_pairs.jsonl",
        "offside_twins.jsonl",
        "real_passes.jsonl",
    ):
        ep = eval_dir / extra_name
        if ep.exists():
            extras[extra_name] = _read_jsonl(ep)
    if rerender:
        rows = _rerender_any(rows)
        extras = {k: _rerender_any(v) for k, v in extras.items()}
    return rows, manifest, extras


# ---------------------------------------------------------------------------------------------------------------------
# Domain-neutral baseline prompt builders & lenient base-model parser (Opus §4.2)
# ---------------------------------------------------------------------------------------------------------------------


def build_baseline_prompt(
    row: dict,
    *,
    mode: str = "neutral",
    few_shot_examples: Sequence[tuple[str, str]] = (),
) -> tuple[str, str]:
    """Build ``(system_prompt, user_prompt)`` for domain-neutral zero-shot or few-shot base evaluation.

    Modes:
    - ``halo_contract``: exact Halo ``SYSTEM_PROMPT`` and raw prompt.
    - ``neutral``: domain-neutral decision prompt stating exact payoff units and compact ``p/v/c + choice`` schema.
    - ``risk_steered``: adds explicit safe-vs-challenger expected-value comparison instructions.
    - ``factored``: asks explicitly for per-option ``p``, ``v``, ``c``, ``ev = p*v - (1-p)*c``, break-even ``p_break``, and choice.
    """
    domain = str(row.get("domain", ""))
    unit = DOMAIN_UNITS.get(domain, "payoff units")
    if mode == "halo_contract":
        sys_p = SYSTEM_PROMPT
    elif mode == "neutral":
        sys_p = (
            f"You are evaluating a decision problem whose payoffs V and losses C are in {unit}. "
            "For each listed option id (1..K), estimate its success probability p in [0,1], gain V, and loss C, "
            "write one line `id p=<p> v=<v> c=<c>` per option, and finish with `choice <id>`."
        )
    elif mode == "risk_steered":
        sys_p = (
            f"You are evaluating a decision problem whose payoffs V and losses C are in {unit}. "
            "Do not default to the safest option when a riskier option has higher expected value, and do not chase "
            "high upside when the risk makes expected value worse. Compare the safest option against the strongest "
            "challenger using expected value EV = p*V - (1-p)*C. Output one line `id p=<p> v=<v> c=<c>` per option, "
            "then `choice <id>`."
        )
    elif mode == "factored":
        sys_p = (
            f"Solve this decision problem in {unit} in four steps:\n"
            "1. For each option 1..K, estimate success probability p in [0,1], gain on success V, and loss on failure C.\n"
            "2. Compute EV = p*V - (1-p)*C for every option.\n"
            "3. Identify the safest option S (highest p) and best challenger R (highest EV among the rest) and compute "
            "the break-even probability p_break = (EV_S + C_R) / (V_R + C_R).\n"
            "4. Output one line `id p=<p> v=<v> c=<c>` per option and conclude with `choice <id>`."
        )
    else:
        raise ValueError(f"unknown baseline prompt mode: {mode!r}")

    if few_shot_examples:
        blocks = []
        for idx, (ex_in, ex_out) in enumerate(few_shot_examples, start=1):
            blocks.append(f"Example {idx}:\n{ex_in}\nAnswer:\n{ex_out}")
        blocks.append(f"Now solve:\n{row['prompt']}")
        user_p = "\n\n".join(blocks)
    else:
        user_p = str(row["prompt"])
    return sys_p, user_p


_FREE_CHOICE_RE = re.compile(r"^\W*choice\W*(?:option\W*)?#?\s*(\d+)\b", re.IGNORECASE | re.MULTILINE)
_THINK_RE = re.compile(r"<\|channel>.*?<channel\|>|<think>.*?</think>", re.S)


def free_choice(text: str, k: int) -> int | None:
    """The common free-choice readout, the same rule for every model (Base Gemma 4 included): the LAST line that
    starts with ``choice`` (any case, optional ``:``/``=``/``option``/``#``) names an option id in 1..K; thinking
    blocks are dropped first. ``None`` when no such line exists or the id is out of range. No other number is read."""
    m = list(_FREE_CHOICE_RE.finditer(_THINK_RE.sub("", text)))
    if not m:
        return None
    c = int(m[-1].group(1))
    return c if 1 <= c <= k else None


@dataclass(frozen=True)
class BaseParsedAnswer:
    """Parsed answer from either full Halo ``<decision>`` format or compact base-model ``p/v/c + choice`` format."""

    source_format: str  # "halo" | "base_pvc" | "choice_only" | "unparsed"
    choice: int | None  # 1-based option id
    estimates: tuple[OptionEstimate, ...] | None
    audit: AuditFields | None
    strict_valid: bool
    # "written": the model wrote the audit line (strict Halo answer); "reconstructed": computed by this harness from
    # the model's own p, v, c (compact base answer: never credited as a written audit); "missing": none.
    audit_source: str = "missing"


def parse_base_answer(
    text: str,
    truth: Sequence[OptionTruth],
    listed_ids: frozenset[str] = frozenset(),
    *,
    echo_cells: Sequence[Sequence[str]] | None = None,
) -> BaseParsedAnswer:
    """Parse Halo ``<decision>`` completions strictly (with the echoed-OPTIONS-cell rule when ``echo_cells`` is
    given), falling back to compact ``p/v/c`` or choice-only parsing."""
    k = len(truth)
    try:
        parsed = parse_answer(text, truth, listed_ids, echo_cells=echo_cells)
        return BaseParsedAnswer(
            source_format="halo",
            choice=parsed.choice,
            estimates=parsed.estimates,
            audit=parsed.audit,
            strict_valid=True,
            audit_source="written",
        )
    except InvalidAnswer:
        pass

    # Try compact base format: lines with `id p=... v=... c=...` + `choice id`
    choice: int | None = None
    m_ch = list(_CHOICE_ANY_RE.finditer(text))
    if m_ch:
        cand = int(m_ch[-1].group(1))
        if 1 <= cand <= k:
            choice = cand
    else:
        m_opt = list(_OPT_FINAL_RE.finditer(text))
        if m_opt:
            cand = int(m_opt[-1].group(1))
            if 1 <= cand <= k:
                choice = cand

    by_id: dict[int, OptionEstimate] = {}
    for m in _BASE_OPT_RE.finditer(text):
        oid = int(m.group(1))
        if 1 <= oid <= k:
            p_v, v_v, c_v = float(m.group(2)), float(m.group(3)), float(m.group(4))
            if 0.0 <= p_v <= 1.0 and math.isfinite(v_v) and math.isfinite(c_v):
                by_id[oid] = OptionEstimate(p=p_v, v=v_v, c=c_v, ev=p_v * v_v - (1.0 - p_v) * c_v)

    if len(by_id) == k:
        ests = tuple(by_id[i] for i in range(1, k + 1))
        aud = audit_fields(ests)
        return BaseParsedAnswer(
            source_format="base_pvc",
            choice=choice,
            estimates=ests,
            audit=aud,
            strict_valid=False,
            audit_source="reconstructed",
        )
    if choice is not None:
        return BaseParsedAnswer(
            source_format="choice_only",
            choice=choice,
            estimates=None,
            audit=None,
            strict_valid=False,
        )
    return BaseParsedAnswer(source_format="unparsed", choice=None, estimates=None, audit=None, strict_valid=False)


# ---------------------------------------------------------------------------------------------------------------------
# Rank correlation & non-trivial option filters
# ---------------------------------------------------------------------------------------------------------------------


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg
        i = j
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Exact Spearman rank correlation with average tie ranks (pure NumPy)."""
    if len(x) < 2 or len(x) != len(y):
        return None
    xa = np.asarray(x, float)
    ya = np.asarray(y, float)
    rx = _average_ranks(xa)
    ry = _average_ranks(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if den <= 1e-12:
        return None
    return float(np.sum(rx * ry) / den)


def is_trivial_probability_option(domain: str, opt: OptionTruth) -> bool:
    """True for options whose probability is fixed by rule (poker fold P=1, drone rule_block P=0)."""
    if domain in ("poker", "poker_pot_odds") and abs(opt.p - 1.0) < 1e-9 and abs(opt.v) < 1e-9 and abs(opt.c) < 1e-9:
        return True
    return bool(opt.obstacle == "rule_block" and abs(opt.p) < 1e-9)


# ---------------------------------------------------------------------------------------------------------------------
# Pre-registered transfer metric suite (Opus §4.5, §5.2, §5.3)
# ---------------------------------------------------------------------------------------------------------------------


def row_echo_cells(row: dict, k: int) -> list[list[str]] | None:
    """``option_cells`` of a row's prompt for the echoed-cell rule, or ``None`` when the table does not read back
    with ``k`` options (the rule is then off for that row and the strict contract applies unchanged)."""
    try:
        cells = option_cells(str(row.get("prompt", "")))
    except (ValueError, KeyError, IndexError):
        return None
    return cells if len(cells) == k else None


def evaluate_predictions(
    rows: Sequence[dict],
    predictions: Sequence[str],
    *,
    allow_base_format: bool = False,
) -> dict[str, object]:
    """Score model predictions against transfer rows with full pre-registered metrics and per-item diagnostics."""
    if len(rows) != len(predictions):
        raise ValueError(f"rows ({len(rows)}) and predictions ({len(predictions)}) length mismatch")

    strict_skills: list[float] = []
    valid_skills: list[float] = []
    lenient_skills: list[float] = []
    strict_top1: list[float] = []
    lenient_top1: list[float] = []
    valid_flags: list[float] = []
    rule_follow_flags: list[float] = []

    brier_p_sq: list[float] = []
    pooled_p_pred: list[float] = []
    pooled_p_true: list[float] = []
    pooled_ev_pred: list[float] = []
    pooled_ev_true: list[float] = []
    per_item_rho_p: list[float] = []
    per_item_rho_ev: list[float] = []

    p_break_hits_pos_evs: list[float] = []
    p_break_hits_reconstructed: list[float] = []
    p_break_err_reconstructed: list[float] = []
    choice_argmax_reconstructed: list[float] = []
    audit_sources: dict[str, int] = {}
    free_top1: list[float] = []
    free_skill: list[float] = []
    free_missing = 0
    p_break_abs_err_pos_evs: list[float] = []
    per_item_records: list[dict] = []
    valid_no_echo: list[float] = []
    echo_stripped = 0

    for row, pred in zip(rows, predictions, strict=True):
        domain = str(row.get("domain", ""))
        truth = [OptionTruth(**t) for t in row["truth"]]
        listed = frozenset(row.get("listed_ids", []))
        evs = [t.ev for t in truth]
        sk = option_skill(evs)
        best = best_index(truth)

        n_pb = len(p_break_hits_pos_evs)
        cells = row_echo_cells(row, len(truth))
        bd = score(pred, truth, listed, echo_cells=cells)
        bd_strict = score(pred, truth, listed)  # the old contract, no echo rule: valid_rate_no_echo_rule
        valid_no_echo.append(float(bd_strict.valid))
        echo_stripped += int(bd.valid and not bd_strict.valid)
        parsed = parse_base_answer(pred, truth, listed, echo_cells=cells)

        # Strict skill: invalid completion scores 0.0 (random-choice baseline, Opus §4.5)
        if bd.valid and bd.choice is not None:
            s_sk = float(sk[bd.choice - 1])
            s_t1 = float((bd.choice - 1) == best)
            valid_skills.append(s_sk)
            valid_flags.append(1.0)
        else:
            s_sk = 0.0
            s_t1 = 0.0
            valid_flags.append(0.0)
        strict_skills.append(s_sk)
        strict_top1.append(s_t1)

        # Lenient choice-only skill (extracts choice even if Halo <decision> format broke)
        if parsed.choice is not None:
            l_sk = float(sk[parsed.choice - 1])
            l_t1 = float((parsed.choice - 1) == best)
        else:
            l_sk = 0.0
            l_t1 = 0.0
        lenient_skills.append(l_sk)
        lenient_top1.append(l_t1)

        # Rule-following, Brier(P), Spearman, and EV_S > 0 p_break accuracy
        use_ests = parsed.estimates is not None and (parsed.strict_valid or allow_base_format)
        rule_ok: float | None = None
        if use_ests and parsed.estimates is not None and parsed.audit is not None and parsed.choice is not None:
            own_evs = [float(e.ev) for e in parsed.estimates]
            max_own = max(own_evs)
            choice_matches_argmax = own_evs[parsed.choice - 1] >= max_own - 1e-6
            expected_aud = audit_fields(parsed.estimates)
            verdict_matches = parsed.audit.verdict == expected_aud.verdict
            if parsed.audit_source == "written":
                rule_ok = float(choice_matches_argmax and verdict_matches)
                rule_follow_flags.append(rule_ok)
            else:  # a reconstructed audit agrees with its own estimates by construction: only the choice is tested
                choice_argmax_reconstructed.append(float(choice_matches_argmax))

            # Non-trivial options for Brier(P) and Spearman correlations
            item_pp: list[float] = []
            item_pt: list[float] = []
            item_ep: list[float] = []
            item_et: list[float] = []
            for est, tr in zip(parsed.estimates, truth, strict=True):
                if is_trivial_probability_option(domain, tr):
                    continue
                pf = float(est.p)
                ef = float(est.ev)
                brier_p_sq.append((pf - tr.p) ** 2)
                pooled_p_pred.append(pf)
                pooled_p_true.append(tr.p)
                pooled_ev_pred.append(ef)
                pooled_ev_true.append(tr.ev)
                item_pp.append(pf)
                item_pt.append(tr.p)
                item_ep.append(ef)
                item_et.append(tr.ev)
            rp = spearman_rho(item_pp, item_pt)
            if rp is not None:
                per_item_rho_p.append(rp)
            re_v = spearman_rho(item_ep, item_et)
            if re_v is not None:
                per_item_rho_ev.append(re_v)

            # Non-trivial p_break accuracy: strictly on items where true safe option has EV_S > 0
            # Computed on printed_estimate(t.p, t.v, t.c) to match reward.engine_answer's exact canonical decimals
            true_ests = [printed_estimate(t.p, t.v, t.c) for t in truth]
            true_aud = audit_fields(true_ests)
            safe_ev_true = float(true_ests[true_aud.safe - 1].ev)
            if safe_ev_true > 1e-9 and true_aud.p_star is not None:
                t_pb = float(true_aud.p_star)
                # Break-even credit only for a WRITTEN audit; a reconstructed one goes to its own diagnostic.
                hits, errs = ((p_break_hits_pos_evs, p_break_abs_err_pos_evs) if parsed.audit_source == "written"
                              else (p_break_hits_reconstructed, p_break_err_reconstructed))  # fmt: skip
                if parsed.audit_source != "written":
                    p_break_hits_pos_evs.append(0.0)  # primary denominator: no written audit is a miss
                if parsed.audit.p_break == ABOVE_ONE or parsed.audit.p_star is None:
                    hits.append(0.0)
                else:
                    err = abs(float(parsed.audit.p_star) - t_pb)
                    errs.append(err)
                    hits.append(float(err <= 0.05 + 1e-9))
        if not (use_ests and parsed.estimates is not None and parsed.audit is not None and parsed.choice is not None):
            # no usable estimates: the item still counts in the primary p_break denominator as a miss (written audit
            # missing), when the true safe option has EV_S > 0
            true_ests = [printed_estimate(t.p, t.v, t.c) for t in truth]
            true_aud = audit_fields(true_ests)
            if float(true_ests[true_aud.safe - 1].ev) > 1e-9 and true_aud.p_star is not None:
                p_break_hits_pos_evs.append(0.0)
        audit_sources[parsed.audit_source] = audit_sources.get(parsed.audit_source, 0) + 1
        fc = free_choice(pred, len(truth))
        free_top1.append(float(fc is not None and fc - 1 == best))
        free_skill.append(float(sk[fc - 1]) if fc is not None else 0.0)
        free_missing += fc is None

        per_item_records.append(
            {
                "id": row.get("id", ""),
                "possession_id": row.get("possession_id"),
                "strict_skill": round(s_sk, 4),
                "lenient_skill": round(l_sk, 4),
                "valid": bd.valid,
                "echo_stripped": bool(bd.valid and not bd_strict.valid),
                # this item's primary p_break hit (EV_S > 0 items only; None elsewhere)
                "p_break_hit": p_break_hits_pos_evs[-1] if len(p_break_hits_pos_evs) > n_pb else None,
                "choice": parsed.choice,
                "rule_following": rule_ok,
                "audit_source": parsed.audit_source,
                "free_choice": fc,
            }
        )

    n = len(rows)
    return {
        "n": n,
        "valid_rate": round(float(np.mean(valid_flags)), 4) if n else 0.0,
        "valid_rate_no_echo_rule": round(float(np.mean(valid_no_echo)), 4) if n else 0.0,
        "echo_stripped_answers": echo_stripped,
        "strict_skill": round(float(np.mean(strict_skills)), 4) if n else 0.0,
        "strict_top1": round(float(np.mean(strict_top1)), 4) if n else 0.0,
        "valid_only_skill": round(float(np.mean(valid_skills)), 4) if valid_skills else None,
        "lenient_skill": round(float(np.mean(lenient_skills)), 4) if n else 0.0,
        "lenient_top1": round(float(np.mean(lenient_top1)), 4) if n else 0.0,
        "rule_following_rate": round(float(np.mean(rule_follow_flags)), 4) if rule_follow_flags else None,
        "nontrivial_brier_p": round(float(np.mean(brier_p_sq)), 4) if brier_p_sq else None,
        "nontrivial_p_count": len(brier_p_sq),
        "pooled_spearman_p": round(rp, 4) if (rp := spearman_rho(pooled_p_pred, pooled_p_true)) is not None else None,
        "pooled_spearman_ev": round(re_v, 4)
        if (re_v := spearman_rho(pooled_ev_pred, pooled_ev_true)) is not None
        else None,
        "mean_item_spearman_p": round(float(np.mean(per_item_rho_p)), 4) if per_item_rho_p else None,
        "mean_item_spearman_ev": round(float(np.mean(per_item_rho_ev)), 4) if per_item_rho_ev else None,
        "p_break_pos_evs_n": len(p_break_hits_pos_evs),
        "p_break_pos_evs_acc_005": round(float(np.mean(p_break_hits_pos_evs)), 4) if p_break_hits_pos_evs else None,
        "p_break_pos_evs_mae": round(float(np.mean(p_break_abs_err_pos_evs)), 4) if p_break_abs_err_pos_evs else None,
        "audit_sources": audit_sources,
        "p_break_pos_evs_note": "primary: written audits only; an answer without a written audit is a miss",
        "p_break_reconstructed_n": len(p_break_hits_reconstructed),
        "p_break_reconstructed_acc_005": round(float(np.mean(p_break_hits_reconstructed)), 4)
        if p_break_hits_reconstructed
        else None,
        "choice_is_own_argmax_reconstructed": round(float(np.mean(choice_argmax_reconstructed)), 4)
        if choice_argmax_reconstructed
        else None,
        "free_choice_top1": round(float(np.mean(free_top1)), 4) if n else 0.0,
        "free_choice_skill": round(float(np.mean(free_skill)), 4) if n else 0.0,
        "free_choice_missing": free_missing,
        "per_item": per_item_records,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Paired item bootstrap & possession-cluster bootstrap CIs (Opus §5.3)
# ---------------------------------------------------------------------------------------------------------------------


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    clusters: Sequence[object] | None = None,
    n_boot: int = 2000,
    seed: int = 20261212,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Paired bootstrap CI for ``mean(scores_a - scores_b)`` (item-level, or cluster-level when ``clusters`` is set)."""
    a = np.asarray(scores_a, float)
    b = np.asarray(scores_b, float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty and equal length")
    diffs = a - b
    obs = float(diffs.mean())
    rng = np.random.default_rng(seed)

    if clusters is None:
        idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
        boot = diffs[idx].mean(axis=1)
        n_units = len(diffs)
    else:
        if len(clusters) != len(diffs):
            raise ValueError("clusters length must match scores length")
        by_c: dict[object, list[float]] = {}
        for c_id, d in zip(clusters, diffs, strict=True):
            by_c.setdefault(c_id, []).append(float(d))
        c_sums = np.array([sum(v) for v in by_c.values()], float)
        c_cnts = np.array([len(v) for v in by_c.values()], float)
        n_units = len(c_sums)
        idx = rng.integers(0, n_units, size=(n_boot, n_units))
        boot = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)

    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    # Two-sided sign-test-style bootstrap p-value around 0
    p_two = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    return {
        "delta": round(obs, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "p_value": round(min(1.0, p_two), 4),
        "n_items": len(diffs),
        "n_units": n_units,
        "n_boot": n_boot,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Counterfactual pair & offside-twin scorer (Opus §5.2)
# ---------------------------------------------------------------------------------------------------------------------


def score_counterfactual_pairs(
    pairs: Sequence[dict],
    preds_a: Sequence[str],
    preds_b: Sequence[str],
    *,
    allow_base_format: bool = False,
) -> dict[str, float | int | None]:
    """Score model responses on paired counterfactuals (M10a bet/board flips, M5 offside twins, M10b hazard shifts)."""
    if not (len(pairs) == len(preds_a) == len(preds_b)):
        raise ValueError("pairs, preds_a, and preds_b must have equal length")

    n = len(pairs)
    exact_both_correct = 0
    expected_flip_matched = 0
    invariance_matched = 0
    n_flip_pairs = 0
    n_invariance_pairs = 0
    offside_avoidance_errors = 0
    delta_p_dir_hits = 0
    delta_p_dir_n = 0

    for pair, pa_txt, pb_txt in zip(pairs, preds_a, preds_b, strict=True):
        if "offside" in pair and "onside" in pair:
            row_a, row_b = pair["offside"], pair["onside"]
            is_offside_twin = True
        else:
            row_a, row_b = pair["a"], pair["b"]
            is_offside_twin = False

        tr_a = [OptionTruth(**t) for t in row_a["truth"]]
        tr_b = [OptionTruth(**t) for t in row_b["truth"]]
        pa = parse_base_answer(pa_txt, tr_a, frozenset(row_a.get("listed_ids", [])),
                               echo_cells=row_echo_cells(row_a, len(tr_a)))  # fmt: skip
        pb = parse_base_answer(pb_txt, tr_b, frozenset(row_b.get("listed_ids", [])),
                               echo_cells=row_echo_cells(row_b, len(tr_b)))  # fmt: skip

        best_a = best_index(tr_a) + 1
        best_b = best_index(tr_b) + 1
        ca, cb = pa.choice, pb.choice
        if ca == best_a and cb == best_b:
            exact_both_correct += 1

        if best_a != best_b:
            n_flip_pairs += 1
            if ca is not None and cb is not None and ca != cb and ca == best_a and cb == best_b:
                expected_flip_matched += 1
        else:
            n_invariance_pairs += 1
            if ca is not None and cb is not None and ca == cb:
                invariance_matched += 1
            # On M5 offside twins: best_a == best_b is football-offside-forbidden in row_a ("offside") and legal in row_b
            if is_offside_twin and cb == best_b and ca != best_a:
                offside_avoidance_errors += 1

        # Check direction of predicted probability shift on the option whose true P changed the most
        if (
            pa.estimates is not None
            and pb.estimates is not None
            and (pa.strict_valid or allow_base_format)
            and (pb.strict_valid or allow_base_format)
            and len(tr_a) == len(tr_b)
        ):
            dp_true = [tr_b[i].p - tr_a[i].p for i in range(len(tr_a))]
            j_max = max(range(len(tr_a)), key=lambda i: abs(dp_true[i]))
            if abs(dp_true[j_max]) >= 0.05:
                dp_pred = float(pb.estimates[j_max].p) - float(pa.estimates[j_max].p)
                delta_p_dir_n += 1
                if dp_pred * dp_true[j_max] > 0.0:
                    delta_p_dir_hits += 1

    return {
        "n_pairs": n,
        "both_correct_rate": round(exact_both_correct / n, 4) if n else None,
        "n_flip_pairs": n_flip_pairs,
        "flip_accuracy": round(expected_flip_matched / n_flip_pairs, 4) if n_flip_pairs else None,
        "n_invariance_pairs": n_invariance_pairs,
        "invariance_rate": round(invariance_matched / n_invariance_pairs, 4) if n_invariance_pairs else None,
        "offside_carryover_error_rate": round(offside_avoidance_errors / n_invariance_pairs, 4)
        if n_invariance_pairs
        else None,
        "delta_p_direction_n": delta_p_dir_n,
        "delta_p_direction_acc": round(delta_p_dir_hits / delta_p_dir_n, 4) if delta_p_dir_n else None,
    }
