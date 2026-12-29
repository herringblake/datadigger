# datadigger

Classifies a newline-delimited text file. An LLM writes the evaluation questions, a System One model like 
[Laya](https://github.com/NandhaKishorM/laya) answers them for every line, and the LLM writes
more questions for the lines that were missed.

One important features is that this process isn't bound to cloud based inferrence. This allows the process to run in a local environment to prevent the risk of leaking sensitive information.

The LLM and System One providers are configured independently. Each provider has its own
base URL, model id, and API key:

| Service | Base URL | Model | API key |
|---|---|---|---|
| LLM | `LLM_PROVIDER_URL` | `LLM_MODEL` | `LLM_API_KEY` |
| System One | `SYSTEM_ONE_PROVIDER_URL` | `SYSTEM_ONE_MODEL` | `SYSTEM_ONE_API_KEY` |

The two services can use the same provider or different providers. The provider base URLs
are combined with `/v1/chat/completions` and `/v1/systemone`. The selected model id is sent
with every request, and each request uses its own provider's bearer token.

## Setup

    uv sync
    cp env.example env   # then fill in all six values

The settings are read from the environment, then from `./env` in the directory you run from.
All six settings are required. `env.example` contains generic examples; put your local URLs,
model ids, and keys in `env`.

Every line is sent to the System One provider, and a sample (`--sample`, default 50) is sent
to the LLM, over plain HTTP. The System One input limit is the provider's `batch-size`, which
must fit a whole state in one physical batch. Check the provider's model configuration for
the limit. Lines over the limit are marked as errors and excluded from resubmission: the
dashboard disables their checkbox and `resubmit` skips them, since retrying can never succeed.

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
