# TODO — proposed changes

Candidates identified during the 2026-12-26 evaluation, after change 1
(Laya moved to the KITT router as `laya-bf16`, one key for both models) landed
on `fix/single-model-host`.

## Throughput & scale

- [x] **Parallelize Laya classification** — done: `classify(..., workers=N)` with a
  `--workers` CLI flag (default 4), rows still yielded in line order. The router
  queues them, so modest concurrency is the point; more workers only pile up at
  the server.
- [x] **Skip known-bad lines on resubmit** — done: lines over Laya's input limit are
  marked `oversized` in `2_results.jsonl`, the dashboard disables their checkbox, and
  `resubmit` skips them (with a count on stderr). Findings while doing this: the
  systemone endpoint rejects oversized states with **400** "input ... is too large"
  (not 413 — the old code would have stopped the run on the first long line), and the
  binding limit is the preset's **batch-size**, not ctx-size; the `laya-bf16` preset in
  `local-ai-box` now runs `-c/-b/-ub 8192` like the old dedicated service.

## Output quality

- [x] **Confidence gate calibration** — done: the gate now reads Laya's calibrated max(p),
  computed from the answer's `probabilities` when the server omits `answer_confidence`
  (KITT's systemone does). Calibrated against the Dec 9 run's 150 answers: `answer_confidence`
  equals max(p) exactly, and at the 0.8 gate the entropy fallback classified only 4 lines
  where max(p) classifies 19 — clear answers (max(p) 0.80–0.88) that entropy normalization
  drags under the gate. Default `--min-confidence` stays 0.8; it was chosen for max(p).
- [ ] **Prompt/iteration tuning for the resubmit loop** — in the sample run
  (`results/`), 115/150 lines stayed uncategorized after pass 1. The
  follow-up-question prompt could show the LLM the probabilities it got back
  and ask *why* lines missed, rather than just "these lines failed".

## Usability & programmatic output

- [x] **Structured export** — done: `datadigger export --run DIR [--out FILE] [--pass N]`
  writes a flat CSV — one row per line, a label and calibrated-confidence column per
  question. Default merges all passes (latest non-error answer per line, first-seen order);
  `--pass N` exports a single pass.
- [x] **Multi-pass analysis** — done: `datadigger report --run DIR` prints per-pass counts
  (with oversized), the pass-to-pass transition diff marking newly categorized lines, and a
  final-state headline (unique lines, categorized %, remaining) — the convergence signal.
  Both live in the new `report.py`; text is the cross-pass join key (ids are per-pass).
- [ ] **Dashboard quality-of-life** — sort by status, show per-question
  confidence, and possibly manual category overrides that feed back into
  exports.

## Ops & hygiene

- [x] **Independent provider config**: `LLM_PROVIDER_URL`, `LLM_MODEL`,
  `LLM_API_KEY`, `SYSTEM_ONE_PROVIDER_URL`, `SYSTEM_ONE_MODEL`, and
  `SYSTEM_ONE_API_KEY` configure the two services independently. Settings use the
  env-then-`./env` lookup in `providers.setting`; preflight checks both provider
  health URLs. Tests cover environment and file configuration without local keys.
- [ ] **Logging** — all output is `print` to stderr; a real logger with levels
  would help distinguish slow model swaps from dead servers.
- [ ] **Repo hygiene** — decide whether the committed `results/` sample data
  stays as a fixture or moves out; remove the stray
  `tests/__pycache__/test_zz_debug.*.pyc` (no matching source file).

## Remaining (suggested order)

1. ~~Dashboard quality-of-life~~ — done: sortable Status/Text/Answers headers, calibrated
   confidence per answer (and average per category in the breakdown), and manual overrides:
   per-row category pickers download `overrides.json`, which `report`/`export` fold in — a
   human pick categorizes the line outright, bypassing the gate (including for oversized
   lines Laya can never answer). CSV gains an `override` column; human answers carry no
   confidence.
2. ~~Independent provider config~~: separate LLM and System One URLs, models,
   and API keys (see Ops & hygiene above); mock servers in tests no longer need
   local provider settings or code changes.
3. Logging — replace stderr prints with a logger once diagnosis matters.
4. Repo hygiene — `results/` fixture decision; stray `tests/__pycache__` entries.