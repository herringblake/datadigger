# datadigger

Classifies a newline-delimited text file. An LLM writes the evaluation questions,
[Laya](https://github.com/NandhaKishorM/laya) answers them for every line, and the LLM writes
more questions for the lines that were missed.

Both models run on the host KITT (`llama-server` router, port 8000), one key for both:

| Service | URL | Model | Key |
|---|---|---|---|
| LLM | `http://kitt:8000` | `qwen4-35b` | `KIPP_API_KEY` |
| Laya | `http://kitt:8000` | `laya-bf16` | `KIPP_API_KEY` |

## Setup

    uv sync
    cp env.example env   # then fill in the keys

The keys are read from the environment, then from `./env` in the directory you run from.
So are the endpoint settings, which carry defaults:

| Variable | Default | Meaning |
|---|---|---|
| `KITT_URL` | `http://kitt:8000` | router base URL; the `/v1` endpoints hang off it |
| `LLM_MODEL` | `qwen4-35b` | model id for the question-writing LLM |
| `LAYA_MODEL` | `laya-bf16` | model id sent on every Laya request |

Set them to point at a mock server in tests or to survive a host move. The served
model ids are the canonical strings: `qwen4-35b` and `laya-bf16` are the `[section]`
names in `../local-ai-box/config/models.ini`; if a server-side model is renamed,
set the matching variable rather than editing code.
The KITT router requires the model name on every Laya request; the datadigger sends it.

Every line is sent to Laya on KITT, and a sample (`--sample`, default 50) to the LLM, over
plain HTTP. Laya's input limit is the `batch-size` of its `laya-bf16` preset in
`../local-ai-box/config/models.ini` (8192 tokens, the model's max): the systemone endpoint
needs a whole state in one physical batch. Lines over the limit are marked as errors and
excluded from resubmission — the dashboard disables their checkbox and `resubmit` skips
them, since retrying can never succeed.

## Use

    uv run datadigger run data.txt [--out DIR] [--limit 10] [--sample 50] [--seed N] [--min-confidence 0.8] [--workers 4]

Open `DIR/dashboard.html`: click the Status/Text/Answers headers to sort, filter by status
or text, and select lines to click **Export selected** for the resubmit loop. Answer cells
show each answer's calibrated confidence (max p), and each question's breakdown shows the
average confidence per category.

To categorize a line by hand — including one Laya could never answer (oversized, failed) —
pick its categories in the Override column and click **Download overrides**, then save the
file as `DIR/overrides.json`. `report` and `export` fold those picks in: a human pick
replaces the model's answer and categorizes the line outright, bypassing the confidence
gate. The CSV marks overridden lines with an `override` column and leaves their confidence
cell empty (a human pick carries no probability).

To iterate on the remaining lines, select them, click **Export selected**, then:

    uv run datadigger resubmit export.json --run DIR

Each resubmit uses the previous pass's questions plus the new ones and writes to `DIR/pass_N/`.

Inspect a run without re-running anything:

    uv run datadigger report --run DIR                      # per-pass counts, pass-to-pass
                                                            # transitions, final state
    uv run datadigger export --run DIR [--out FILE] [--pass N]
                                                            # flat CSV: one row per line, a
                                                            # label and confidence column per
                                                            # question; merged latest-per-line
                                                            # across passes (or --pass N for one)

The report's transition diff and final-state line are the convergence signal: how many lines
became categorized per pass and what is left. The export is the programmatic output — text
joined across passes, categories flattened into columns, confidence as the calibrated max(p).

| File | Contents |
|---|---|
| `1_questions.json` | questions used in this pass |
| `2_results.jsonl` | status and answers per line |
| `3_new_questions.json` | questions suggested for missed lines |
| `dashboard.html` | breakdown per question |

A line is **categorized** when at least one `choice` question has an answer other than `other`
whose calibrated confidence — Laya's max(p), read from `answer_confidence` when reported and
otherwise computed from the answer's probabilities — reaches `--min-confidence`,
**error** when Laya rejects or fails on it, and otherwise **uncategorized**. Score and noul
answers deliberately do not count: scores rate an attribute rather than place the line in a
category, and noul checks are confident on nearly every line, so counting them would mark
every line categorized and starve the resubmit loop of its signal.
