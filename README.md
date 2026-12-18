# datadigger

Classifies a newline-delimited text file. An LLM writes the evaluation questions,
[Laya](https://github.com/NandhaKishorM/laya) answers them for every line, and the LLM writes
more questions for the lines that were missed.

The LLM runs on the host KITT (`llama-server`); Laya runs on its own host for performance.
Each service has its own key:

| Service | URL | Model | Key |
|---|---|---|---|
| LLM | `http://kitt:8000` | `qwen4-35b` | `KIPP_API_KEY` |
| Laya | `http://10.0.0.181:8001` | `ggml-org/Laya-GGUF:BF16` | `LAYA_API_KEY` |

## Setup

    uv sync
    cp env.example env   # then fill in the keys

The keys are read from the environment, then from `./env` in the directory you run from.
URLs and model are constants in `src/datadigger/kitt.py` and `llm.py`.
The served model id `qwen4-35b` is the canonical string: it is the `[qwen4-35b]`
section name in `../local-ai-box/config/models.ini` and is defined client-side in
`src/datadigger/llm.py` (`MODEL`) — update that one constant if the server-side
model is renamed.

Every line is sent to Laya at `10.0.0.181`, and a sample (`--sample`, default 50) to the LLM, over plain HTTP.
Lines over Laya's 8192-token input limit are marked as errors.

## Use

    uv run datadigger run data.txt [--out DIR] [--limit 10] [--sample 50] [--seed N] [--min-confidence 0.8]

Open `DIR/dashboard.html`, select lines, click **Export selected**, then:

    uv run datadigger resubmit export.json --run DIR

Each resubmit uses the previous pass's questions plus the new ones and writes to `DIR/pass_N/`.

| File | Contents |
|---|---|
| `1_questions.json` | questions used in this pass |
| `2_results.jsonl` | status and answers per line |
| `3_new_questions.json` | questions suggested for missed lines |
| `dashboard.html` | breakdown per question |

A line is **categorized** when at least one `choice` question has an answer other than `other`
whose calibrated confidence (`answer_confidence`, Laya's max(p)) reaches `--min-confidence`,
**error** when Laya rejects or fails on it, and otherwise **uncategorized**. Score and noul
answers deliberately do not count: scores rate an attribute rather than place the line in a
category, and noul checks are confident on nearly every line, so counting them would mark
every line categorized and starve the resubmit loop of its signal.
