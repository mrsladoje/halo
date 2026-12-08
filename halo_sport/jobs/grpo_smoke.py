"""GRPO phase 1 phase-time smoke (lead plan Dec 9, step 1): the run configs and their CPU check.

    python -m halo_sport.jobs.grpo_smoke config --run A --out /tmp/run/cfg.yaml          # in the trainer job
    python -m halo_sport.jobs.grpo_smoke check --rows /data/grpo.jsonl                    # CPU job, halo image

Every run starts from ``grpo_phase1_gemma4.yaml`` with the smoke settings (full reward, phase times on, constant
lr 3e-6, no held-out split, no checkpoint) and its own step geometry. ``check`` parses each config with the
environmental script's own parser and runs the checks the script and trainer run before any model load, then
compares the spike's render (``evaluate.prompt_ids``) with the trainer's (``render_generation_prompt``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

BASE = Path(__file__).with_name("grpo_phase1_gemma4.yaml")
COMMON = {
    "log_phase_times": True,
    "lr_scheduler_type": "constant",  # a 20-step cosine ends at 0
    "learning_rate": 3.0e-6,
    "save_strategy": "no",
    "per_device_train_batch_size": 1,
}
DROP = ("test_size", "save_steps", "save_only_model")
# rows per optimizer step = gradient_accumulation_steps (batch 1, one rank); decisions per step = rows / G.
RUNS = {
    # C: the better of A and B with rollout_actor_budget / max_concurrent_rollouts 32, set by --extra.
    "C": {"max_steps": 4, "wall_min": 8},
    "A": {"num_generations": 16, "gradient_accumulation_steps": 64, "max_steps": 20, "wall_min": 25},
    "B": {"num_generations": 8, "gradient_accumulation_steps": 128, "scale_rewards": "batch",
          "scale_rewards_std_floor": 0.2, "max_steps": 5, "wall_min": 12},
}  # fmt: skip


def run_values(run: str, extra: dict | None = None) -> dict:
    """The run's settings (``extra`` adds or replaces keys, run C); ``wall_min`` is the launcher's, not a config key."""
    return RUNS[run] | (extra or {})


def build_config(run: str, base: Path = BASE, extra: dict | None = None) -> dict:
    cfg = yaml.safe_load(base.read_text())
    for k in DROP:
        cfg.pop(k, None)
    vals = {k: v for k, v in run_values(run, extra).items() if k != "wall_min"}
    cfg.update(COMMON | vals)
    rows = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
    if rows % cfg["num_generations"]:
        raise ValueError(f"run {run}: {rows} rows per step do not divide into groups of {cfg['num_generations']}")
    return cfg


def _config_cli(args) -> None:
    extra = json.loads(args.extra) if args.extra else None
    cfg = build_config(args.run, Path(args.base), extra)
    args.out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    sys.stdout.write(f"SMOKE_CONFIG {args.run}: {json.dumps(cfg)}\n")


def _check_cli(args) -> None:
    """In the halo image: parse each run's config as the environmental script does and run its pre-load checks."""
    import transformers.training_args  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.data.chat_render import render_generation_prompt, tokenize_rendered  # noqa: PLC0415
    from halo.environments.registry import build_environment  # noqa: PLC0415
    from halo.trainers.grpo.grpo_rules import reject_conflicting_maxrl, reject_inert_std_floor  # noqa: PLC0415
    from halo_sport import evaluate as ev  # noqa: PLC0415
    from halo_sport.env import register  # noqa: PLC0415
    from halo_sport.reward import SYSTEM_PROMPT  # noqa: PLC0415
    from scripts.training.grpo import environmental as script  # noqa: PLC0415

    register()
    # TrainingArguments checks bf16 against a GPU; report one, as Halo's own config test does on CPU.
    transformers.training_args.is_torch_bf16_gpu_available = lambda: True
    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415

    parser = HaloArgumentParser((script.EnvironmentalGRPOScriptArguments, script.EnvironmentConfig,
                                 script.AsyncRolloutConfig, script.GRPOConfig, script.ModelArguments,
                                 script.ParallelismArguments))  # fmt: skip
    extra = json.loads(args.extra) if args.extra else {}
    bad = 0
    for run in args.runs.split(","):
        cfg = build_config(run, BASE, extra.get(run))
        path = Path(f"/tmp/smoke_{run}.yaml")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        try:
            values = parser.load_values([str(path), "--model_name_or_path=/tmp/run/sft-merged",
                                         "--model_name=google/gemma-4-26B-A4B-it", "--output_dir=/tmp/run/grpo"])
            parsed = parser.parse_dict(values)
            a, env_cfg, async_cfg, grpo = parsed[:4]

            def field(name, parsed=parsed):
                return next(getattr(o, name) for o in parsed if hasattr(o, name))

            script.reject_unsupported_score_centering(async_cfg)
            probe = build_environment(env_cfg.environment_type, env_cfg.to_env_config())
            if not async_cfg.rollout_thinking:
                probe.reject_settings_without_thinking()
            script.reject_whole_trajectory_render_of_rewritten_view(probe, async_cfg.train_on_sampled_tokens)
            floor = field("scale_rewards_std_floor")
            if field("use_maxrl"):
                reject_conflicting_maxrl(grpo.scale_rewards, floor)
            reject_inert_std_floor(grpo.scale_rewards, floor)
            rows = grpo.per_device_train_batch_size * grpo.gradient_accumulation_steps
            assert rows % grpo.num_generations == 0, (rows, grpo.num_generations)
            sys.stdout.write(f"CHECK OK run {run}: G={grpo.num_generations} rows/step={rows} "
                             f"scale_rewards={grpo.scale_rewards} floor={floor} loss={grpo.loss_type} "
                             f"beta={grpo.beta} lr={grpo.learning_rate} {grpo.lr_scheduler_type} "
                             f"test_size={field('test_size')} phase_times={field('log_phase_times')} "
                             f"save={grpo.save_strategy} model_name={field('model_name')}\n")  # fmt: skip
        except Exception as e:  # noqa: BLE001 (report every run)
            bad = 1
            sys.stdout.write(f"CHECK FAILED run {run}: {type(e).__name__}: {e}\n")
    # Render parity: the spike's prompt ids against the trainer's generation prompt (thinking off).
    tok = AutoTokenizer.from_pretrained(args.tokenizer)  # the hub template: evaluate.prompt_ids renders with it
    trainer_tok = AutoTokenizer.from_pretrained(args.tokenizer)
    trainer_tok.chat_template = Path(args.template).read_text()
    rows = [json.loads(x) for x in Path(args.rows).read_text().splitlines()[:5]]
    for r in rows:
        mine = ev.prompt_ids(tok, {"system": SYSTEM_PROMPT, "prompt": r["prompt"]})
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["prompt"]}]
        text = render_generation_prompt(trainer_tok, msgs, enable_thinking=False)
        theirs = list(tokenize_rendered(trainer_tok, text, for_generation=True, padding=False, truncation=False)["input_ids"])
        same = mine == theirs
        bad |= not same
        if not same:
            k = next((i for i, (x, y) in enumerate(zip(mine, theirs, strict=False)) if x != y), min(len(mine), len(theirs)))
            sys.stdout.write(f"RENDER DIFF at token {k}: spike {tok.decode(mine[max(0, k - 8):k + 8])!r} | "
                             f"trainer {tok.decode(theirs[max(0, k - 8):k + 8])!r} ids {mine[k:k + 4]} {theirs[k:k + 4]}\n")  # fmt: skip
        sys.stdout.write(f"RENDER {'SAME' if same else 'DIFFERENT'} {r['id']}: {len(mine)} vs {len(theirs)} tokens; "
                         f"tails {tok.decode(mine[-12:])!r} | {tok.decode(theirs[-12:])!r}\n")  # fmt: skip
    sys.exit(bad)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--run", choices=sorted(RUNS), required=True)
    c.add_argument("--base", default=str(BASE))
    c.add_argument("--extra", default="", help="JSON of keys added to the run (run C)")
    c.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("wall", help="print the run's training wall limit in minutes")
    w.add_argument("--run", choices=sorted(RUNS), required=True)
    w.add_argument("--extra", default="")
    k = sub.add_parser("check")
    k.add_argument("--runs", default="A,B")
    k.add_argument("--extra", default="", help='JSON {"A": {...}} of keys added per run')
    k.add_argument("--rows", required=True)
    k.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    k.add_argument("--template", default="jinja-templates/gemma4/gemma4-reasoning-effort.jinja")
    args = ap.parse_args(argv)
    if args.cmd == "wall":
        sys.stdout.write(f"{run_values(args.run, json.loads(args.extra) if args.extra else None)['wall_min']}\n")
        return
    {"config": _config_cli, "check": _check_cli}[args.cmd](args)


if __name__ == "__main__":
    main()
