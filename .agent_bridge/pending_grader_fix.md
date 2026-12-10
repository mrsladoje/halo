# Pending grader fix: echoed OPTIONS cells in option lines (DRAFT, not applied)

Status: draft only. No repository file is changed. Needs user approval before any edit, and must land
BEFORE any sealed transfer scoring (a grader change after a sealed score is a post-hoc change).

## Verdict

An option line with one extra echoed column after the target breaks strict parsing in all 4 transfer sets.
The answer is rejected as invalid (R = -1, strict skill 0). It is never mis-parsed silently.
The lenient path keeps only the choice; all estimate metrics for that answer are lost.

## Evidence (code only; no sealed data was read)

- Contract regex, exactly 9 space-separated fields, anchored: `halo_sport/reward.py:34`
  `^(\d+) (\S+) (\S+) (\S+) (\S+) (N) (N) (N) (N)$`. 10 fields never match -> `InvalidAnswer` at `reward.py:353-355`.
  A 9-field line with a column echoed in place of a tag fails the tag grammar (`reward.py:366-371`) or the target
  check (`reward.py:361-364`). So no silent mis-parse path exists.
- Strict path: `final_eval.score_transfer` (`jobs/final_eval.py:182-210`) -> `transfer_eval.evaluate_predictions`
  (`transfer_eval.py:368`) -> `reward.score` (`transfer_eval.py:413`) -> `parse_answer` -> invalid -> `valid=False`,
  strict skill 0 (`transfer_eval.py:417-427`).
- Lenient path (both `allow_base_format=False` for decision mode and `True` for factored mode, `final_eval.py:196`):
  `parse_base_answer` (`transfer_eval.py:257-318`). `parse_answer` fails; `_BASE_OPT_RE` (`transfer_eval.py:55-58`)
  needs `p=`, `v=`, `c=` on the option line, which a decision-format line does not have; so the result is
  `choice_only` from `_CHOICE_ANY_RE` (`transfer_eval.py:59, 279-283`). lenient_skill and free_choice
  (`transfer_eval.py:232-240, 506`) still credit the choice. Brier, Spearman, rule-following and p_break get nothing,
  and the item is a p_break miss (`transfer_eval.py:498-504`).
- `allow_base_format` only gates use of estimates (`transfer_eval.py:440`); it does not change parsing.
- Synthetic check (own strings, M10a-like truth, run with uv):
  canonical -> strict valid; `1 S1 call clear ...` -> strict invalid "option line does not parse", lenient
  `choice_only`; `1 S1 20.0 clear ...` -> same. evaluate_predictions on the echo: valid_rate 0.0, strict_skill 0.0,
  lenient_skill 1.0, free_choice_skill 1.0, audit_sources {missing: 1}, for both allow_base_format values.
- The dice proxy already shows this failure: `jobs/dice_lenient.py:3-4` says the strict grader marks nearly every dice
  answer invalid because of echoed `event payout stake` columns.

## OPTIONS columns per transfer set (what a model can echo)

No transfer set has an `event` column. The literal dice habit cannot occur; the same habit on another column can.

| set | renderer | OPTIONS header | target words | echo candidates after target |
|---|---|---|---|---|
| m5 basketball | `basketball.py:950-957` | `id target aim_x aim_y type dist_m` | `T1`..`T4`, `hoop` (`basketball.py:510`) | aim_x, aim_y (number or `-` on a shot), type, dist_m |
| m8 RoboCup SSL | `robocup.py:1307-1314` | `id target aim_x aim_y type dist_m` | teammate IDs / goal word | same as m5, 2-decimal numbers |
| m10a poker | `nonsport.py:477-483` | `id target type pot_before_bet bet` | `S1`.. ; fold row target `-` | `call` / `fold`, pot_before_bet, bet (`-` on fold) |
| m10b drone | `nonsport.py:1745-1749` | `id target aim_x aim_y type dist_m delivery_val crash_loss` | drop-site target words | aim_x, aim_y, drop_kind, dist_m, delivery_val, crash_loss |

M10a is the closest analogue of the dice layout: `type` (`call`/`fold`) sits directly after `target`.
How often a given model echoes on these sets is unknown from code; it can only be measured on the sealed run.

## Proposed fix (model-agnostic)

Rule, identical for every model, baseline and prompt mode:
an option line with 9 + n fields (n >= 1) is accepted when fields 3 .. 2+n, in order, are each equal (exact string)
to a printed cell of the SAME option's OPTIONS row (any column except `id` and `target`), in the row's column order.
Those n fields are dropped and the remaining 9 fields are parsed by the unchanged contract.
Any other extra field keeps the line invalid. Lines with exactly 9 fields are unchanged.

Why it is safe: the drop happens only by field count, only at one fixed position, and only for strings the prompt
printed for that option. The tag grammars and the target check still run on the remaining 9 fields. A line copied
from another option still fails (its cells and target differ). The rule needs no model name and no data statistics.

### Functions to change

1. `halo_sport/reward.py`
   - New `option_cells(prompt: str) -> list[list[str]]`: per option, the printed cells after `id` and `target`, in
     column order. Same table reading as `option_targets` (`reward.py:387-411`); compact layout reads the header,
     summary layout reads `key=value` tokens (keep the full token as the cell).
   - New `_drop_echo(fields: list[str], cells: Sequence[str]) -> list[str] | None`: if `len(fields) > 9`, take
     `extra = fields[2 : len(fields) - 7]`; return `fields[:2] + fields[2 + len(extra):]` when `extra` is a
     subsequence (in order) of `cells`, else `None`.
   - `parse_answer(text, truth, listed_ids=frozenset(), *, echo_cells=None)`: when `_OPTION_LINE` does not match and
     `echo_cells` is given, read the option ID from field 1, apply `_drop_echo` with `echo_cells[id - 1]`, and match
     the joined result. Default `None` keeps training reward, SFT checks and every other caller byte-identical.
   - `score(..., *, echo_cells=None)`: pass through.
   - `ParsedAnswer`: add `echo_dropped: int = 0` (lines that needed the drop), for reporting.
2. `halo_sport/transfer_eval.py`
   - `parse_base_answer(text, truth, listed_ids=frozenset(), *, echo_cells=None)`: pass through to `parse_answer`.
   - `evaluate_predictions`: per row, `cells = option_cells(row["prompt"])` (on `ValueError` or a length mismatch with
     `truth`: `None`); pass to `score` and `parse_base_answer`. Add result keys `echo_stripped_answers` (count) and
     `valid_rate_no_echo_rule` (the old strict rate, from a second `score` call without `echo_cells`) so both numbers
     are reported.
   - `score_counterfactual_pairs`: same `echo_cells` per row a and b.
3. `halo_sport/jobs/final_eval.py`
   - `score_transfer`: add `valid_rate_no_echo_rule` and `echo_stripped_answers` to `heads` / `per_seed`.
4. Decide with the user whether the same rule applies to M1/M2 (`eval/m1m2.py:323, 431`), SportD
   (`eval/sportd.py:260`), P3 (`eval/faithfulness.py:223`) and `evaluate.grade` (`evaluate.py:138`). Recommended: yes,
   for one grader everywhere; the dice proxy (`eval/proxy_dice.py`) is the validation set.

### Tests (tests/cpu, synthetic strings only)

1. `test_echo_one_cell_after_target_is_parsed` per layout: m5/m8 (`type`, `aim_x`, `-`), m10a (`call`, `fold`,
   `pot_before_bet`), m10b (`drop_kind`, `delivery_val`); estimates and tags equal the canonical line.
2. `test_echo_two_cells_in_order_is_parsed` and `test_echo_cells_out_of_order_is_invalid`.
3. `test_extra_token_not_in_row_is_invalid` (a free word, and a cell from ANOTHER option's row).
4. `test_echo_replacing_a_tag_is_invalid` (9 fields, `call` in the obstacle slot).
5. `test_nine_field_lines_unchanged`: `parse_answer` with and without `echo_cells` gives equal results on canonical
   answers, including `engine_answer` for each renderer.
6. `test_default_no_echo_cells_still_rejects`: `parse_answer` without `echo_cells` keeps rejecting the echo (training
   reward unchanged).
7. `test_option_cells_reads_each_renderer`: synthetic prompts from `render_basketball_prompt`, `render_ssl_prompt`,
   `render_poker_prompt` (with and without fold, with and without dead cards), `render_drone_prompt`, and the dice
   proxy layout.
8. `test_evaluate_predictions_echo_counts`: `valid_rate`, `valid_rate_no_echo_rule` and `echo_stripped_answers` on a
   two-row synthetic set.
9. `test_score_transfer_reports_echo_keys` in `test_final_eval_transfer.py`.
10. `test_counterfactual_pairs_use_echo_cells`.

### Validation before approval

Re-score the existing unsealed dice proxy answers (223 of 600 echo the event column) with and without the rule.
Expect the echo answers to move from invalid to valid when their other 9 fields are well formed. Report both rates.
