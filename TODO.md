# TODO — proposed changes

Candidates identified during the 2026-12-26 evaluation, after change 1
(Laya moved to the KITT router as `laya-bf16`, one key for both models) landed
on `fix/single-model-host`.

## Throughput & scale

- [ ] **Parallelize Laya classification** — lines are classified strictly
  serially, one HTTP round-trip each; real datasets mean hours. A small thread
  pool is the biggest throughput win. Note: the KITT router runs
  `--models-max 1` and `parallel = 1` for laya-bf16, so heavy concurrency just
  queues at the router — modest parallelism (2–4 workers) plus the existing
  retries is likely the sweet spot. Check the router's LLM `parallel = 2`
  setting for Laya throughput expectations before building.
- [ ] **Skip known-bad lines on resubmit** — lines over Laya's input limit get
  a 413 per line, per pass, forever. Flag them once (e.g., a `skip` marker in
  `2_results.jsonl`) and don't resend them.

## Output quality

- [ ] **Confidence gate calibration** — the live KITT router returns
  `confidence` but not `answer_confidence`, so the `--min-confidence` gate
  (default 0.8) runs on the entropy-based fallback, which understates clear
  answers on many-option questions. Options: retune the default, ask Laya
  differently, or handle a missing `answer_confidence` explicitly instead of
  via silent fallback in `classify.answer_confidence()`.
- [ ] **Prompt/iteration tuning for the resubmit loop** — in the sample run
  (`results/`), 115/150 lines stayed uncategorized after pass 1. The
  follow-up-question prompt could show the LLM the probabilities it got back
  and ask *why* lines missed, rather than just "these lines failed".

## Usability & programmatic output

- [ ] **Structured export** — CSV/JSONL output with chosen categories
  flattened per line, i.e. the "data that can be acted against
  programmatically" goal from CLAUDE.md, beyond reading raw JSONL.
- [ ] **Multi-pass analysis** — `pass_N` results are never compared. A
  cross-pass diff ("what became categorized since the last pass") would show
  whether the resubmit loop is converging.
- [ ] **Dashboard quality-of-life** — sort by status, show per-question
  confidence, and possibly manual category overrides that feed back into
  exports.

## Ops & hygiene

- [ ] **Config via env vars** — URLs and model names are still constants in
  `kitt.py`/`llm.py`. Env overrides would allow pointing at mock servers in
  tests and surviving future host moves (the Laya relocation was exactly such
  a move).
- [ ] **Logging** — all output is `print` to stderr; a real logger with levels
  would help distinguish slow model swaps from dead servers.
- [ ] **Repo hygiene** — decide whether the committed `results/` sample data
  stays as a fixture or moves out; remove the stray
  `tests/__pycache__/test_zz_debug.*.pyc` (no matching source file).

## Suggested order

1. Parallelize Laya classification (if files are big) **or** confidence gate
   calibration (if classification quality is the concern) — whichever matches
   the current pain.
2. Structured export + multi-pass analysis together, as the "act on results"
   change.
3. The rest as opportunities arise.