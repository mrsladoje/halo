"""Final frozen evaluation harnesses (PRD §5.1, §6.5; halo_sport/docs/analysis_plan.md P1-P4).

Every module takes a match list. The 6 held-out matches are sealed (``sealed.py``): code may generate from them only
in the single final frozen evaluation run, with ``--final-sealed-run`` and ``HALO_FINAL_EVAL=1``.

One contract for every harness: ``build_*`` writes items, the driver (``halo_sport/jobs/final_eval.py``) samples them
through the core (``halo_sport/evaluate.py``), and ``score_*`` reads the items and the completions on the CPU.

- Item (one JSON line): ``id`` (unique in its set), ``set`` (the item set name), ``system`` (system prompt text, or
  ``None`` for no system prompt), ``prompt`` (user text), ``max_tokens``, optional ``prefill`` (assistant text that
  the completion continues, for trace edits), plus the fields its scorer needs (truth, labels).
- Completion (one JSON line): ``id``, ``seed``, ``text``, ``finish_reason``.
"""
