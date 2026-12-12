# halo_sport

`halo_sport` post-trains `google/gemma-4-26B-A4B-it` with Halo to pick the best pass or shot in a real football
moment given as text: the positions and speeds of all 22 players and the ball, and a list of options. A physics
simulator labels every option with a success chance p, a gain v, a cost c and EV = p*v - (1-p)*c. Two SFT stages
teach a decision format (p, v, c and EV per option, an audit line, the choice). Environment GRPO then rewards the
choice and the written numbers against the simulator. The submitted model is
[Halo-Sport Gemma 4 (Full-EV GRPO)](https://huggingface.co/mrsladoje/halo-sport-gemma4-ev-grpo), called EV-GRPO below.

## Where things are

| Component | Path |
|---|---|
| Physics simulator (labels p, v, c, EV for one decision) | [`kscev.py`](kscev.py), fitted constants in [`fitted/`](fitted/) |
| Output contract and reward | [`reward.py`](reward.py) |
| GRPO environment (`kscev_decision`) and its launcher | [`env.py`](env.py), [`jobs/train_env_grpo.py`](jobs/train_env_grpo.py) |
| Halo training configs (SFT stages, GRPO, smoke run) | [`jobs/*.yaml`](jobs/): `sft_v5_gemma4.yaml`, `sft_schema_gemma4.yaml`, `grpo_v3c_gemma4.yaml`, `smoke_sft_gemma4.yaml` |
| Dataset builders | [`generate_dataset.py`](generate_dataset.py), [`jobs/build_sft_v5.py`](jobs/build_sft_v5.py), [`jobs/build_sft_v5g.py`](jobs/build_sft_v5g.py), [`jobs/build_pool_v4c.py`](jobs/build_pool_v4c.py) |
| Zero-install evaluation (one command, any model) | [`jobs/submit_eval.py`](jobs/submit_eval.py), scorers in [`eval/`](eval/) |
| Train vs eval leak check | [`jobs/release_leak_check.py`](jobs/release_leak_check.py), log in [`docs/phase4/release_leak_check.json`](docs/phase4/release_leak_check.json) |
| Sealed results and reports | [`docs/phase4/`](docs/phase4/) |

Hugging Face: model [`mrsladoje/halo-sport-gemma4-ev-grpo`](https://huggingface.co/mrsladoje/halo-sport-gemma4-ev-grpo),
training data [`mrsladoje/halo-sport-training-data`](https://huggingface.co/datasets/mrsladoje/halo-sport-training-data),
eval data [`mrsladoje/halo-sport-eval`](https://huggingface.co/datasets/mrsladoje/halo-sport-eval).
The three training stages, as LoRA adapters: stage 1 Format-SFT [`mrsladoje/halo-sport-gemma4-stage1-format-sft`](https://huggingface.co/mrsladoje/halo-sport-gemma4-stage1-format-sft),
stage 2 Schema-SFT [`mrsladoje/halo-sport-gemma4-stage2-schema-sft`](https://huggingface.co/mrsladoje/halo-sport-gemma4-stage2-schema-sft),
stage 3 GRPO [`mrsladoje/halo-sport-gemma4-stage3-grpo-seed303`](https://huggingface.co/mrsladoje/halo-sport-gemma4-stage3-grpo-seed303).
Dated reports use their old IDs (`halo-final-gemma4-sft-v5-bb2bd150`, `halo-final-gemma4-sft-v5g-bb2bd150`, `halo-p4-rlv3-v4c-full303-bb2bd150`); Hugging Face redirects them.

## Reproduce

Inside the stock image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, from the root of a clean checkout. Nothing is
installed and no token is needed. Outputs go to `/tmp`.

1. A 10-step stock-Halo LoRA SFT on the training data (1 GPU, about 2 minutes on H200). It uses only scripts and
   config keys that exist on `base_commit`, so it runs there too:

```bash
hf download mrsladoje/halo-sport-training-data smoke_sft_gemma4.yaml --repo-type dataset --local-dir /tmp/halo_smoke_cfg && torchrun --nproc_per_node=1 scripts/training/sft.py /tmp/halo_smoke_cfg/smoke_sft_gemma4.yaml --report_to=none
```

2. Score the base model and EV-GRPO (seeds 42, 43, 44 at T = 0.8; M6 greedy). Each run writes `summary.json` and
   `headline.json` and prints one line per headline number. `--limit 16` gives a quick smoke run.

```bash
python -m halo_sport.jobs.submit_eval --model google/gemma-4-26B-A4B-it --out /tmp/halo_eval/base
python -m halo_sport.jobs.submit_eval --model mrsladoje/halo-sport-gemma4-ev-grpo --out /tmp/halo_eval/ev-grpo
```

The stock image has no `lm_eval`, so IFEval is reported as SKIPPED. SportD M3/M4 come from StatsBomb data, which may
not be redistributed, so they are SKIPPED unless you build them from your own SportD and StatsBomb open-data clones:

```bash
python -m halo_sport.eval.sportd build --repo <SportD clone> --statsbomb <StatsBomb open data> --out /tmp/sportd_items
python -m halo_sport.jobs.submit_eval --model mrsladoje/halo-sport-gemma4-ev-grpo --sportd-items /tmp/sportd_items --out /tmp/halo_eval/ev-grpo
```

## Results (sealed run, from `competition/submission.yaml`)

1,000 M1 decisions from 6 held-out matches; skill 1 = always the simulator's best option, 0 = a random option.

| Measure | Base Gemma 4 | EV-GRPO |
|---|---|---|
| M1 skill (headline) | -0.047 | 0.744 |
| M1 skill, Base GEPA prompt / 8-shot / step-by-step reasoning | 0.073 / 0.029 / 0.022 | 0.744 |
| M1 skill, 100-item slice: Claude Opus 5.5 reasoning / GEPA prompt | 0.468 / 0.453 | 0.741 |
| M1 skill, 54 answered items: Codex gpt-6.2-astra | 0.422 | 0.720 |
| M1 skill, GBDT specialist (no LLM) / Schema-SFT parent | 0.694 / 0.698 | 0.744 |
| M2 Brier of p on 2,008 real passes (lower is better) | 0.224 | 0.119 |
| M3 SportD skill, 1,421 World Cup decisions | 0.016 | 0.474 |
| M6 MMLU / IFEval / GSM8K | 0.806 / 0.885 / 0.956 | 0.794 / 0.883 / 0.956 |

Limits: the skill needs the trained layout (plain words: 0.090), it does not transfer to poker or to stakes on the
model's own knowledge, and p still tracks EV (M4). `competition/submission.yaml` holds every measured point.
