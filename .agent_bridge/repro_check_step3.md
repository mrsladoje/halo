# Clean-checkout check of the final_eval command (CPU, development matches only)

The scoring path works end to end on CPU, but a judge cannot run `eval_command` from a clean checkout.

## What works (clone of `work` at 660660b3, no files changed)
- `final_eval --help`, `run --help`, `plan --help` and `score --help` all work.
- I built a small inputs directory from development matches: M1 has 16 items, M2 has 1,404 items and P3 has 5 pairs. `plan` accepts it.
- `score` exits with code 0 in factored mode (base) and in decision mode (candidate). No scorer reports NOT_SCORED.
- Positive control: engine answers for M1 give skill 1.0, top-1 1.0 and valid 1.0 on all 3 seeds.
- `--name base`, `grpo_full` and `grpo_choice` pass the argument check.

## Blockers
1. `data/final_eval_inputs` is not in git (`.gitignore:10` ignores `/data/`). `submission.yaml:113` `eval_data` is empty.
2. The builder needs raw tracking data from outside the repo (`tracking_data.py:24`, `HALO_SPORT_DATA`). No script downloads it. Only `docs/PRD.md:459` names `SkillCorner/opendata`.
3. `launch_final_eval.sh:27-29,42,67-69` uses hard-coded `/Users/admin` virtual environments and data paths. M6 and the specialist need local caches.
4. `final_eval.py:65-74,421`: `--name` rejects `sft_v5g`, GRPO v3 names and `soup`.
5. `evaluate.py:258` runs plain `vllm serve <model>` with no LoRA flags, so it serves merged models only. `final_eval run` does no merge.
6. The merge step (`scripts/after_training/merge_peft_adapters.py`) appears only in job scripts (`launch_final_eval.sh:141-162`, `jobs/modal/grpo_eval.sh:23`). Joined and soup adapters have no documented path.
7. vLLM is not a repo dependency (`pyproject.toml:64`). The default `--serve-args` uses `--moe-backend triton` (`final_eval.py:426`).
8. The tokenizer default is a Hub model ID (`final_eval.py:420`). It loads outside the error handler (`final_eval.py:350`). I did not check whether the model is gated.
9. `run.command` and SUBMISSION.md "How to reproduce" are empty.

## Commands (run in the clone with `U = uv run -q --no-project --with numpy --with scipy --with pandas --with pyarrow python`)
```
U -m halo_sport.jobs.final_eval {,run,plan,score} --help
HALO_SPORT_DATA=$S/hsd U -m halo_sport.eval.m1m2 build --matches development --seed 7177 --moments 60 --workers 8 --out $S/fe_work/m1m2    # 2m50s
HALO_SPORT_DATA=$S/hsd U -m halo_sport.eval.faithfulness pairs --labelled $S/fe_work/m1m2/_m1_labelled --matches development --n 5 --max-bases 30 --workers 8 --out $S/fe_work/p3   # 8m33s
(copy files + inputs_manifest.json writer from launch_final_eval.sh:79-90) -> $S/fe_inputs
U -m halo_sport.jobs.final_eval plan --inputs $S/fe_inputs
HF_HUB_OFFLINE=1 U -m halo_sport.jobs.final_eval run --inputs $S/fe_inputs --model x --tokenizer x --name {sft_v5g,grpo_v3_full,soup,base} --out ...
python3 -I $S/synth_raw.py $S/fe_inputs $S/out/syn/raw
U -m halo_sport.jobs.final_eval score --inputs $S/fe_inputs --raw $S/out/syn/raw --mode {factored,decision} --out ...
```
`$S` is /private/tmp/claude-501/s/994430757409/scratchpad. `$S/hsd` symlinks the local `skillcorner`, `idsse` and `wyscout` folders read-only. Its `cache` folder is empty and lives in the scratchpad. The cache filled with the 3 development matches only.
