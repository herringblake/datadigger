# Project Overview
The primary purpose of this is to present a stream of unstructured data for analysis and classification. The process should work in two steps. The first step will utilize a traditional llm to generate a set of evaluation criteria. The evaluation criteria fed into the configured System One provider (Laya) for catagorization of the data. The result should be data that be acted against programatically.

# Project Rules
- Language: Python 3
- Run scripts and tests inside the project's virtual environment
- Keep functions small, readable, and typed where helpful
- Write unit tests with `pytest` and run them after changes

# Agentic Workflow Rules
- Before writing code for multi-file changes, inspect the codebase and present a brief plan.
- Implement changes in small, testable increments.
- After editing Python files, automatically run `pytest` via the virtual environment to verify your work.
- If a test or command fails, read the error output, diagnose the root cause, and fix it before finishing.

# Process Flow

1) First Step : Pass to LLM
   i) Test with random sampling of data
   ii) the configured LLM provider
   iii) Response should be a list of questions formatted for laya
2) Second Step: Pass to Laya (latest)
   i) Data and generated questions will be sent to Laya
   ii) Laya response will saved
3) Third Step: LLM evaluate response 
   i) the configured LLM provider
   ii) error will have the content reevalulated for additional questions
   iii) uncategorized strings will be reevaluated for additional questions
   iv) generate a html dashboard showing each question and breaking down the results.
   v) The results can be re-submitted by a human to Step 2-3 for further evaluation and catagorization.


* Input file is split by newline and loaded into an array of strings[] 
* CLI interface
* Output of each step is saved as separate file
* Generated Question Limit for each pass at the LLM is adjustable with a default value of 10

# Commands
- `uv sync` to set up, `uv run pytest` to test, `uv run pytest tests/test_datadigger.py::test_statuses` for one test
- `uv run datadigger run FILE` / `uv run datadigger resubmit export.json --run DIR` (see README.md)

# Architecture
`src/datadigger/`: `__init__.py` (CLI and pass orchestration), `llm.py` (LLM questions, converted to Laya's format), `providers.py` (HTTP and independent LLM/System One configuration),
`classify.py` (System One request per line, status rule), `dashboard.py` (static HTML; its Export button feeds `resubmit`, and the Override column's category picks download as `overrides.json` that `report`/`export` fold in), `report.py` (pass loading, per-line merge across passes, flat CSV, pass-to-pass transitions for `report` and `export`).
- Tests inject a fake `ask` function and Laya agent through `main(argv, client, agent)`; no network needed.
- When a System One endpoint returns no `route` or `answer_confidence`, a choice answer
  counts when its calibrated max(p) reaches `--min-confidence` (computed from the answer's
  probabilities). Provider URLs, model ids, and API keys are configured in `env`.
