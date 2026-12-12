# datadigger

Classifies a newline-delimited text file. Claude Haiku 5.5 writes the evaluation questions, a local
[Laya](https://github.com/NandhaKishorM/laya) model answers them for every line, and Claude writes
more questions for the lines that were missed.

## Setup

    uv sync

Claude runs through `claude-agent-sdk`, which drives the Claude Code CLI: install Claude Code and log in (`claude`),
no API key needed.

The first run downloads several GB of Laya model weights. On a 16-core CPU, expect a few seconds per line.

A sample of your lines (`--sample`, default 50) is sent to Claude. Classification runs locally.

## Use

    uv run datadigger run data.txt [--out DIR] [--limit 10] [--sample 50] [--seed N]

Open `DIR/dashboard.html`, select lines, click **Export selected**, then:

    uv run datadigger resubmit export.json --run DIR

Each resubmit uses the previous pass's questions plus the new ones and writes to `DIR/pass_N/`.

| File | Contents |
|---|---|
| `1_questions.json` | questions used in this pass |
| `2_results.jsonl` | status and answers per line |
| `3_new_questions.json` | questions suggested for missed lines |
| `dashboard.html` | breakdown per question |

A line is **categorized** when at least one `choice` question has a confident (`route: auto`) answer
other than `other`, **error** when Laya fails on it, and otherwise **uncategorized**.
