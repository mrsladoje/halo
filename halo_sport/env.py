"""The one-turn ``kscev_decision`` environment of PRD §6.4 Stage 2, for Halo's environmental GRPO.

A dataset row is one decision: ``prompt`` is the rendered table and ``answer`` carries the answer key (``truth`` and
``listed_ids``) as a JSON string. ``grpo_record`` turns a ``rows.jsonl`` row of ``generate_dataset.render_row`` into
that shape, and ``python -m halo_sport.env --rows rows.jsonl --out grpo.jsonl`` converts a whole file.

The episode grade is ``(R + 1) / 2`` with ``R`` from ``reward.score``, so the objective is in [0, 1]. An invalid, empty
or cut answer has ``R = -1`` and grades 0. The class declares both nudges, so an engine cut or an empty turn ends the
episode truncated (one turn, never retried) instead of raising ``NotImplementedError``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_sport.reward import SYSTEM_PROMPT, OptionTruth, RewardBreakdown, RewardConfig, RewardWeights, score

ENV_TYPE = "kscev_decision"
TRUTH_KEY = "kscev_truth"
LISTED_KEY = "kscev_listed_ids"
BREAKDOWN_KEY = "kscev_breakdown"
PARTS = ("r_choice", "r_p", "r_vc", "r_why", "r_arith", "r_audit")


def grade_of(reward: float) -> float:
    """The episode objective in [0, 1] for one reward ``R`` in [-1, 1]."""
    return (reward + 1.0) / 2.0


def answer_key(answer: str | Mapping[str, Any]) -> tuple[list[OptionTruth], frozenset[str]]:
    """The answer key of one row's ``answer`` cell: a JSON string or a mapping with ``truth`` and ``listed_ids``.

    ``listed_ids`` is required: ``reward.score`` accepts only listed agent IDs, so a key without them would grade
    every agent obstacle invalid instead of failing here.
    """
    data = json.loads(answer) if isinstance(answer, str) else answer
    if "listed_ids" not in data:
        raise KeyError("answer key has no listed_ids")
    truth = [OptionTruth(**t) for t in data["truth"]]
    return truth, frozenset(data["listed_ids"])


def grade_completion(
    text: str,
    truth: Sequence[OptionTruth],
    listed_ids: frozenset[str],
    config: RewardConfig | None = None,
    *,
    truncated: bool = False,
) -> tuple[float, RewardBreakdown]:
    """The grade ``(R + 1) / 2`` of one completion and the reward breakdown it came from."""
    breakdown = score(text, truth, listed_ids, config, truncated=truncated)
    return grade_of(breakdown.reward), breakdown


def grpo_record(row: Mapping[str, Any]) -> dict[str, Any]:
    """One environmental-GRPO dataset row from one ``rows.jsonl`` row. The system prompt is the environment's own."""
    if row["system"] != SYSTEM_PROMPT:
        raise ValueError(f"row {row['id']} has another system prompt than reward.SYSTEM_PROMPT")
    answer = json.dumps({"truth": row["truth"], "listed_ids": row["listed_ids"]})
    return {"prompt": row["prompt"], "answer": answer, "id": row["id"], "layout": row["layout"], "band": row["band"]}


def convert(rows: Path, out: Path) -> int:
    """Write the GRPO records of every row in ``rows`` to ``out`` (JSON lines); returns the row count."""
    records = [grpo_record(json.loads(line)) for line in rows.read_text().splitlines() if line.strip()]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    return len(records)


try:
    from halo.environments.environment_base import EnvironmentBase
    from halo.environments.episodes.episode_keys import ANSWER_KEY
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import StepOutcome
    from halo.environments.registry import register_environment
    from halo.inference.response import ENGINE_CUT_FINISH_REASONS
except ImportError:  # the CPU engine venv has no Halo training stack; grpo_record and grade_completion still work
    EnvironmentBase = None

def reward_weights(weights: Mapping[str, float]) -> RewardWeights:
    """``RewardWeights`` from a part -> weight mapping (``environment_kwargs.weights``); a part not named keeps its
    default weight. Phase 4 arms: choice-only at 0.45 names all six parts; full-minus-audit names ``audit: 0``."""
    fields = set(RewardWeights.__dataclass_fields__)
    unknown = set(weights) - fields
    if unknown:
        raise ValueError(f"unknown reward parts {sorted(unknown)}; known: {sorted(fields)}")
    values = {}
    for name, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0 or value == float("inf"):
            raise ValueError(f"weight {name} must be a finite number >= 0, got {value!r}")
        values[name] = float(value)
    out = RewardWeights(**values)
    if sum(getattr(out, f) for f in fields) <= 0:
        raise ValueError("at least one reward weight must be positive")
    return out


if EnvironmentBase is not None:

    class KscevDecisionEnvironment(EnvironmentBase):
        """One turn, no tools: the model writes one ``<decision>`` block, graded ``(R + 1) / 2``."""

        DEFAULT_MAX_TURNS = 1
        requires_answer = True
        system_prompt = SYSTEM_PROMPT
        # With one turn these are never sent: the cut or empty turn ends the episode truncated, graded 0.
        LENGTH_CUTOFF_NUDGE = "Your answer was cut off. Write the complete decision block."
        EMPTY_TURN_NUDGE = "Your answer was empty. Write the decision block."

        def __init__(
            self,
            choice_only: bool = False,
            weights: Mapping[str, float] | None = None,
            system_prompt: str | None = None,
            **kwargs,
        ):
            if not isinstance(choice_only, bool):
                raise TypeError(f"choice_only must be a bool, got {choice_only!r}")
            if weights is not None and choice_only:
                raise ValueError("give choice_only or weights, not both")
            weights = reward_weights(weights) if weights is not None else (
                RewardWeights.choice_only() if choice_only else RewardWeights()
            )
            self.reward_config = RewardConfig(weights=weights)
            if system_prompt is not None:
                self.system_prompt = system_prompt
            super().__init__(**kwargs)

        def _reset_single(self, prompt, context=None):
            context = context or {}
            answer = context.get(ANSWER_KEY)
            extra = {}
            if answer is not None:
                truth, listed = answer_key(answer)
                extra = {TRUTH_KEY: truth, LISTED_KEY: listed}
            return self._init_trajectory(prompt, context, system_prompt=self.system_prompt, extra_info=extra)

        def _step_single(self, trajectory, action, context=None):
            context = context or {}
            if context.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
                return self._recover_length_cutoff(trajectory, last_turn=True)
            if not action.strip():
                return self._recover_empty_turn(trajectory, last_turn=True)
            trajectory.info["completed"] = True
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

        def _grade_episode(self, trajectory, context=None):
            if TRUTH_KEY not in trajectory.info:
                return self._null_answer_grade(trajectory)
            last = trajectory.messages[-1]
            text = last.content if last.role == "assistant" else ""
            grade, breakdown = grade_completion(
                text or "",
                trajectory.info[TRUTH_KEY],
                trajectory.info[LISTED_KEY],
                self.reward_config,
                truncated=bool(trajectory.truncated),
            )
            trajectory.info[BREAKDOWN_KEY] = breakdown
            return EpisodeGrade(grade)

        def rollout_metrics(self, trajectory):
            metrics = super().rollout_metrics(trajectory)
            breakdown = trajectory.info.get(BREAKDOWN_KEY)
            if breakdown is not None:
                metrics["outcome/valid"] = 1.0 if breakdown.valid else 0.0
                metrics["outcome/reward_R"] = breakdown.reward
                metrics.update({f"outcome/{name}": float(getattr(breakdown, name)) for name in PARTS})
            return metrics


def build(env_config: dict[str, Any]):
    """The registry factory: forwards the whole ``env_config``, as Halo's custom-environment page asks."""
    return KscevDecisionEnvironment(**env_config)


def register() -> None:
    """Register ``kscev_decision`` in this process (the training wrapper calls it before the stock script)."""
    register_environment(ENV_TYPE, build)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert generate_dataset rows.jsonl into environmental-GRPO rows")
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.stdout.write(f"{convert(args.rows, args.out)} rows -> {args.out}\n")


if __name__ == "__main__":
    main()
